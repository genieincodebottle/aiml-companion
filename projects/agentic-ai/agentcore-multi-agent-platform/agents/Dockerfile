# Build context is the repo root (prompts/ lives there). One image, four agents. AGENT_ROLE (supervisor | knowledge | operations | analyst) picks which.
# AgentCore Runtime runs linux/arm64 and expects HTTP on 0.0.0.0:8080 (/invocations, /ping).
FROM --platform=linux/arm64 public.ecr.aws/docker/library/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY agents/requirements.txt .
RUN pip install -r requirements.txt

COPY agents/mas/ mas/
COPY prompts/ prompts/
COPY agents/main.py .

RUN useradd --create-home --uid 1000 agent
USER agent
EXPOSE 8080

# ADOT auto-instrumentation sends traces to AgentCore Observability (CloudWatch GenAI observability).
CMD ["opentelemetry-instrument", "python", "main.py"]
