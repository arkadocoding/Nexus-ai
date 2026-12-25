FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY app ./app

RUN pip install --no-cache-dir -e .

ENV NEXUS_HOST=0.0.0.0 \
    NEXUS_PORT=8000 \
    NEXUS_DB_PATH=/data/memory.db \
    NEXUS_WORKSPACE=/workspace

VOLUME ["/data", "/workspace"]
EXPOSE 8000

CMD ["nexus", "--serve"]
