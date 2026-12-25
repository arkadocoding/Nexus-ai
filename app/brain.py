"""
brain.py

Core orchestration layer for NEXUS supporting two execution modes:
1. Native tool-calling loop (`native`): single-turn multi-tool calling via
   `llm_client.generate_with_tools()` — lower latency & fewer tokens.
2. Planner/Executor/Evaluator/Recovery loop (`planner`): structured JSON
   planning with bounded replanning and no-progress guards for any LLM
   implementing `generate(prompt) -> str`.

`mode="auto"` (default) picks `native` when the LLM client supports it,
otherwise seamlessly uses `planner`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.evaluation import Evaluation, Evaluator
from app.executor import ExecutionRecord, Executor
from app.llm import TokenUsage
from app.memory import Memory
from app.planner import Planner, PlanStep
from app.recovery import RecoveryPolicy, build_failure_signature
from app.tools import ToolRegistry, create_default_registry

EventCallback = Callable[[dict[str, Any]], None]


@dataclass
class AgentState:
    """Stores the full observable state of one NEXUS execution."""

    user_message: str
    decision: dict[str, Any] = field(default_factory=dict)
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    plan: list[dict[str, Any]] = field(default_factory=list)
    observation: Any = None
    observations: list[Any] = field(default_factory=list)
    evaluation: str = ""
    execution_history: list[dict[str, Any]] = field(default_factory=list)
    final_response: str = ""
    retry_count: int = 0
    attempts: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "planner"
    usage: dict[str, int] = field(
        default_factory=lambda: {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    )


class Brain:
    """The orchestration layer of NEXUS."""

    def __init__(
        self,
        llm_client: Any,
        memory: Memory | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        mode: str = "auto",
        max_retries: int = 2,
        max_steps: int = 10,
        max_context_messages: int | None = 20,
        max_context_tokens: int | None = None,
        system_prompt: str | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.memory = memory if memory is not None else Memory()
        self.tools = (
            tool_registry
            if tool_registry is not None
            else create_default_registry(memory=self.memory)
        )
        self.mode = mode if mode in {"auto", "native", "planner"} else "auto"
        self.max_steps = max(1, max_steps)
        self.max_context_messages = max_context_messages
        self.max_context_tokens = max_context_tokens
        self.system_prompt = system_prompt
        self.on_event = on_event

        self.planner = Planner(llm_client, max_steps=self.max_steps)
        self.executor = Executor(self.tools, max_steps=self.max_steps)
        self.evaluator = Evaluator()
        self.recovery_policy = RecoveryPolicy(max_retries=max(0, max_retries))

        self.last_state: AgentState | None = None

    def _use_native_mode(self) -> bool:
        has_native = callable(getattr(self.llm_client, "generate_with_tools", None))
        if self.mode == "native":
            return has_native
        if self.mode == "planner":
            return False
        return has_native

    def _emit(self, event: dict[str, Any]) -> None:
        if self.last_state is not None:
            self.last_state.trace.append(event)
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                pass

    def handle_message(
        self,
        user_message: str,
        *,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        """Run one complete NEXUS agent cycle."""
        use_native = self._use_native_mode()
        state = AgentState(
            user_message=user_message,
            mode="native" if use_native else "planner",
        )
        self.last_state = state

        if use_native:
            response = self._handle_native(user_message, state, on_token=on_token)
        else:
            response = self._handle_planner(user_message, state)
            if callable(on_token) and response:
                on_token(response)

        state.final_response = response
        self._emit({"stage": "respond", "mode": state.mode, "length": len(response)})
        self.memory.add("assistant", response)
        return response

    # =====================================================
    # MODE 1: NATIVE TOOL-CALLING LOOP (LOW-TOKEN, FAST)
    # =====================================================

    def _handle_native(
        self,
        user_message: str,
        state: AgentState,
        *,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        recent_messages = self.memory.get_recent_messages(
            limit=self.max_context_messages,
            max_tokens=self.max_context_tokens,
        )
        relevant_notes = self.memory.search_notes(user_message, limit=5)
        self.memory.add("user", user_message)

        system = self.system_prompt or "You are NEXUS, a concise, reliable AI agent."
        if relevant_notes:
            notes_block = "\n".join(f"- {n['key']}: {n['content']}" for n in relevant_notes)
            system = f"{system}\n\nRelevant long-term notes:\n{notes_block}"

        messages: list[dict[str, Any]] = [
            {"role": m["role"], "content": m["content"]} for m in recent_messages
        ]
        messages.append({"role": "user", "content": user_message})

        tool_schemas = self.tools.to_schemas()
        usage = TokenUsage()
        history: list[ExecutionRecord] = []
        seen_failures: set[str] = set()
        step_counter = 0

        stream_fn = getattr(self.llm_client, "stream_with_tools", None)
        use_stream = callable(on_token) and callable(stream_fn)

        for turn in range(1, self.max_steps + 1):
            try:
                if use_stream:
                    llm_resp = stream_fn(
                        messages,
                        tool_schemas if tool_schemas else None,
                        system_prompt=system,
                        on_token=on_token,
                    )
                else:
                    llm_resp = self.llm_client.generate_with_tools(
                        messages,
                        tool_schemas if tool_schemas else None,
                        system_prompt=system,
                    )
            except Exception as error:
                state.evaluation = f"FAILED: LLM error: {error}"
                self._emit({"stage": "error", "turn": turn, "error": str(error)})
                return f"Something went wrong while talking to the LLM: {error}"

            usage.add(getattr(llm_resp, "usage", None))
            state.usage = usage.to_dict()

            tool_calls = list(getattr(llm_resp, "tool_calls", None) or [])
            content = getattr(llm_resp, "content", "") or ""

            if not tool_calls:
                if not history:
                    state.decision = self._empty_decision()
                    state.evaluation = "No tool required."
                else:
                    evaluation = self.evaluator.evaluate(history)
                    self._record_evaluation(evaluation)
                return content

            # Append assistant message with tool_calls per OpenAI Chat schema.
            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            stop_due_to_policy = False
            for tc in tool_calls:
                step_counter += 1
                if step_counter > self.max_steps:
                    stop_due_to_policy = True
                    break

                if state.tool_name is None:
                    state.decision = {"tool": tc.name, "arguments": tc.arguments}
                    state.tool_name = tc.name
                    state.arguments = tc.arguments

                step = PlanStep(
                    description=f"Call {tc.name}",
                    tool=tc.name,
                    arguments=tc.arguments,
                )
                record = self.executor._execute_step(step_counter, step, history)
                history.append(record)
                self._record_execution_history(history)

                self._emit(
                    {
                        "stage": "tool",
                        "step": record.step,
                        "tool": record.tool,
                        "success": record.success,
                        "duration_ms": record.duration_ms,
                        "error_type": record.error_type,
                    }
                )

                result_text = (
                    record.result
                    if isinstance(record.result, str)
                    else json.dumps(record.result, ensure_ascii=False, default=str)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_text,
                    }
                )

                if not record.success:
                    sig = build_failure_signature([record])
                    evaluation = self.evaluator.evaluate([record])
                    self._record_evaluation(evaluation)
                    allowed, reason = self.recovery_policy.should_retry(
                        retry_count=state.retry_count,
                        recoverable=evaluation.recoverable,
                        previous_signatures=seen_failures,
                        current_signature=sig,
                    )
                    self._emit(
                        {
                            "stage": "recovery_check",
                            "step": record.step,
                            "allowed": allowed,
                            "reason": reason,
                        }
                    )
                    if not allowed:
                        stop_due_to_policy = True
                        break
                    seen_failures.add(sig)
                    state.retry_count += 1

            state.attempts.append(
                {
                    "attempt": turn,
                    "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in tool_calls],
                    "success": all(r.success for r in history[-len(tool_calls):]) if history else True,
                }
            )
            if stop_due_to_policy:
                evaluation = self.evaluator.evaluate(history)
                self._record_evaluation(evaluation)
                last = history[-1] if history else None
                return (
                    f"Could not complete the request: {last.result}"
                    if last is not None
                    else "Could not complete the request within safety limits."
                )

        state.evaluation = f"FAILED: Reached maximum step limit ({self.max_steps})."
        return f"Reached maximum step limit ({self.max_steps}) before finishing."

    # =====================================================
    # MODE 2: PLANNER -> EXECUTOR -> EVALUATOR -> RECOVERY
    # =====================================================

    def _handle_planner(self, user_message: str, state: AgentState) -> str:
        prior_context = self.memory.format_context(
            limit=self.max_context_messages,
            max_tokens=self.max_context_tokens,
            include_assistant_prompt=False,
        )
        relevant_notes = self.memory.search_notes(user_message, limit=5)
        self.memory.add("user", user_message)

        available_tools = self.tools.list_tools()
        plan_steps = self.planner.create_plan(
            user_message,
            available_tools,
            context=prior_context,
            notes=relevant_notes,
            max_steps=self.max_steps,
        )
        state.plan = self._serialize_plan(plan_steps)
        self._emit({"stage": "plan", "attempt": 1, "steps": len(plan_steps), "plan": state.plan})

        first_tool_step = self._find_first_tool_step(plan_steps)
        if first_tool_step is None:
            state.decision = self._empty_decision()
            state.tool_name = None
            state.arguments = {}
            state.evaluation = "No tool required."
            return self._generate_response(notes=relevant_notes)

        state.decision = {"tool": first_tool_step.tool, "arguments": first_tool_step.arguments}
        state.tool_name = first_tool_step.tool
        state.arguments = first_tool_step.arguments

        final_history, final_evaluation = self._run_with_recovery(
            user_message=user_message,
            initial_plan=plan_steps,
            available_tools=available_tools,
            prior_context=prior_context,
            relevant_notes=relevant_notes,
        )
        return self._respond_after_execution(final_history, evaluation=final_evaluation)

    def _run_with_recovery(
        self,
        *,
        user_message: str,
        initial_plan: list[PlanStep],
        available_tools: list[Any],
        prior_context: str,
        relevant_notes: list[dict[str, Any]],
    ) -> tuple[list[ExecutionRecord], Evaluation]:
        assert self.last_state is not None
        state = self.last_state

        current_plan = initial_plan
        retry_count = 0
        seen_signatures: set[str] = set()
        last_history: list[ExecutionRecord] = []
        last_evaluation = Evaluation(
            success=False,
            reason="No execution occurred.",
            recoverable=False,
        )

        while True:
            attempt_number = retry_count + 1
            history = self.executor.execute_plan(current_plan)
            evaluation = self.evaluator.evaluate(history)
            serialized_history = self._serialize_history(history)

            last_history = history
            last_evaluation = evaluation
            self._record_execution_history(history)
            self._record_evaluation(evaluation)

            state.attempts.append(
                {
                    "attempt": attempt_number,
                    "plan": self._serialize_plan(current_plan),
                    "execution_history": serialized_history,
                    "evaluation": state.evaluation,
                    "success": evaluation.success,
                    "error_type": evaluation.error_type,
                }
            )
            self._emit(
                {
                    "stage": "execute",
                    "attempt": attempt_number,
                    "steps": len(history),
                    "success": evaluation.success,
                    "duration_ms": round(sum(r.duration_ms for r in history), 2),
                }
            )
            self._emit(
                {
                    "stage": "evaluate",
                    "attempt": attempt_number,
                    "success": evaluation.success,
                    "recoverable": evaluation.recoverable,
                    "error_type": evaluation.error_type,
                    "reason": evaluation.reason,
                }
            )

            if evaluation.success:
                break

            signature = build_failure_signature(history)
            should_retry, decision_reason = self.recovery_policy.should_retry(
                retry_count=retry_count,
                recoverable=evaluation.recoverable,
                previous_signatures=seen_signatures,
                current_signature=signature,
            )
            self._emit(
                {
                    "stage": "recovery_check",
                    "attempt": attempt_number,
                    "allowed": should_retry,
                    "reason": decision_reason,
                }
            )
            if not should_retry:
                break

            seen_signatures.add(signature)
            retry_count += 1
            state.retry_count = retry_count

            revised_plan = self.planner.replan(
                user_message,
                available_tools,
                previous_history=serialized_history,
                evaluation_feedback=evaluation.feedback or evaluation.reason,
                attempt=retry_count,
                context=prior_context,
                notes=relevant_notes,
                max_steps=self.max_steps,
            )
            state.plan = self._serialize_plan(revised_plan)
            self._emit(
                {
                    "stage": "replan",
                    "attempt": retry_count + 1,
                    "steps": len(revised_plan),
                    "plan": state.plan,
                }
            )

            if self._find_first_tool_step(revised_plan) is None:
                self._emit(
                    {
                        "stage": "recovery_check",
                        "attempt": retry_count + 1,
                        "allowed": False,
                        "reason": "Replanner returned a direct-answer fallback without tools.",
                    }
                )
                break

            current_plan = revised_plan

        return last_history, last_evaluation

    # =====================================================
    # STATE HELPERS
    # =====================================================

    @staticmethod
    def _find_first_tool_step(plan_steps: list[PlanStep]) -> PlanStep | None:
        return next((step for step in plan_steps if step.tool is not None), None)

    @staticmethod
    def _serialize_plan(plan_steps: list[PlanStep]) -> list[dict[str, Any]]:
        return [
            {"step": i, "description": s.description, "tool": s.tool, "arguments": s.arguments}
            for i, s in enumerate(plan_steps, start=1)
        ]

    @staticmethod
    def _serialize_history(history: list[ExecutionRecord]) -> list[dict[str, Any]]:
        return [
            {
                "step": r.step,
                "description": r.description,
                "tool": r.tool,
                "arguments": r.arguments,
                "result": r.result,
                "success": r.success,
                "duration_ms": r.duration_ms,
                "error_type": r.error_type,
            }
            for r in history
        ]

    def _record_execution_history(self, history: list[ExecutionRecord]) -> None:
        if self.last_state is None:
            return
        self.last_state.execution_history = self._serialize_history(history)
        self.last_state.observations = [r.result for r in history]
        if history:
            self.last_state.observation = history[-1].result

    def _record_evaluation(self, evaluation: Evaluation) -> None:
        if self.last_state is None:
            return
        self.last_state.evaluation = self._format_evaluation(evaluation)

    @staticmethod
    def _format_evaluation(evaluation: Evaluation) -> str:
        return f"SUCCESS: {evaluation.reason}" if evaluation.success else f"FAILED: {evaluation.reason}"

    def _check_recovery_permission(self, evaluation: Evaluation) -> bool:
        retry_count = self.last_state.retry_count if self.last_state is not None else 0
        return self.recovery_policy.can_retry(retry_count=retry_count, recoverable=evaluation.recoverable)

    def _respond_after_execution(
        self,
        history: list[ExecutionRecord],
        *,
        evaluation: Evaluation | None = None,
    ) -> str:
        if not history:
            return "NEXUS could not execute the plan."

        latest = history[-1]
        context = self._build_context()
        execution_history = [
            {"step": r.step, "tool": r.tool, "arguments": r.arguments, "result": r.result, "success": r.success}
            for r in history
        ]
        evaluation_text = (
            self._format_evaluation(evaluation)
            if evaluation is not None
            else (self.last_state.evaluation if self.last_state is not None else "")
        )
        system_block = f"{self.system_prompt}\n\n" if self.system_prompt else ""
        final_prompt = f"""
{system_block}You are NEXUS.

Conversation:
{context}

A plan was executed.

Execution history:
{json.dumps(execution_history, ensure_ascii=False, default=str)}

Latest result:
{latest.result}

Overall evaluation:
{evaluation_text}

Answer the user's original request naturally.
Use the execution results to produce the answer.
If execution failed, clearly explain what could not be completed.
Do not mention internal implementation details unless the user asks.
"""
        try:
            return self.llm_client.generate(final_prompt)
        except Exception as error:
            return f"NEXUS completed the execution, but could not generate the final response: {error}"

    def _generate_response(self, *, notes: list[dict[str, Any]] | None = None) -> str:
        context = self._build_context()
        if notes:
            notes_text = "\n".join(f"- {n['key']}: {n['content']}" for n in notes)
            prompt = f"Relevant long-term notes:\n{notes_text}\n\nConversation:\n{context}"
        else:
            prompt = context
        try:
            return self.llm_client.generate(prompt)
        except Exception as error:
            return f"Something went wrong while talking to the LLM: {error}"

    def _build_context(self) -> str:
        return self.memory.format_context(
            limit=self.max_context_messages,
            max_tokens=self.max_context_tokens,
            include_assistant_prompt=True,
        )

    # =====================================================
    # LEGACY COMPATIBILITY HELPERS
    # =====================================================

    def _decide(self, user_message: str) -> dict[str, Any]:
        tool_descriptions = [f"- {t.name}: {t.description}" for t in self.tools.list_tools()]
        prompt = f"""
You are the decision engine for NEXUS.

Available tools:
{chr(10).join(tool_descriptions)}

User message:
{user_message}

Decide whether NEXUS needs a tool. Return ONLY valid JSON:
{{"tool": "tool_name", "arguments": {{"argument_name": "value"}}}} or {{"tool": null, "arguments": {{}}}}.
For mathematical calculations, use the calculator tool.
"""
        try:
            return self._validate_decision(json.loads(self.llm_client.generate(prompt)))
        except (json.JSONDecodeError, TypeError):
            return self._empty_decision()

    def _validate_decision(self, decision: Any) -> dict[str, Any]:
        if not isinstance(decision, dict):
            return self._empty_decision()
        tool_name = decision.get("tool")
        arguments = decision.get("arguments", {})
        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            return self._empty_decision()
        tool = self.tools.get(tool_name)
        return {"tool": tool.name, "arguments": arguments} if tool is not None else self._empty_decision()

    @staticmethod
    def _empty_decision() -> dict[str, Any]:
        return {"tool": None, "arguments": {}}

    def _execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        tool = self.tools.get(tool_name)
        if tool is None:
            return f"NEXUS does not have a tool named '{tool_name}'."
        try:
            result = tool.execute(**arguments)
        except TypeError as error:
            result = f"The tool received invalid arguments: {error}"
        except Exception as error:
            result = f"Tool execution failed: {error}"
        return self._respond_after_tool(tool_name, result)

    def _record_observation(self, result: Any) -> None:
        if self.last_state is None:
            return
        self.last_state.observation = result
        self.last_state.observations.append(result)
        self.last_state.evaluation = self._evaluate_result(result)

    @staticmethod
    def _evaluate_result(result: Any) -> str:
        if result is None:
            return "FAILED: tool returned no result."
        if isinstance(result, str):
            if result.startswith("Error:"):
                return "FAILED: tool returned an error."
            if result.startswith("The tool received invalid arguments:"):
                return "FAILED: invalid tool arguments."
            if result.startswith("Tool execution failed:"):
                return "FAILED: tool execution failed."
        return "SUCCESS: usable tool result."

    def _respond_after_tool(self, tool_name: str, tool_result: Any) -> str:
        context = self._build_context()
        evaluation = self.last_state.evaluation if self.last_state is not None else ""
        final_prompt = f"""
You are NEXUS.

Conversation:
{context}

A tool was used.

Tool:
{tool_name}

Tool result:
{tool_result}

Evaluation:
{evaluation}

Answer the user's original question naturally.
"""
        try:
            return self.llm_client.generate(final_prompt)
        except Exception as error:
            return f"The tool worked, but NEXUS could not generate the final response: {error}"
