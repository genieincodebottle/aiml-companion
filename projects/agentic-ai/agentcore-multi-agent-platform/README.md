# AgentCore multi-agent platform (customer support desk on AWS)

[![CI](https://github.com/genieincodebottle/aiml-companion/actions/workflows/agentcore-multi-agent-platform-ci.yml/badge.svg)](https://github.com/genieincodebottle/aiml-companion/actions/workflows/agentcore-multi-agent-platform-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Needs an AWS account](https://img.shields.io/badge/demo-needs%20an%20AWS%20account-orange.svg)](#run-it)

A multi-agent system on AWS that is built the way you would build one for real users. A
customer signs in and asks about orders, refunds, shipping or spending. A supervisor agent
sends the question to three specialists (policy, operations, analyst) and answers with policy
citations. Around the agents sit the parts that decide whether you can trust them:
identity, tool authorisation, content safety, loop limits, prompt versions, runtime
configuration, memory, traces and evaluations.

Every model call goes to **Amazon Nova 2 Lite** on Amazon Bedrock. The agents are written
with Strands Agents and run on **Amazon Bedrock AgentCore** (Runtime, Gateway, Policy,
Memory, Code Interpreter, Observability). The infrastructure is six AWS CDK stacks in Python.

![High-level architecture](docs/high-level-architecture.svg)

Read the walkthrough in the module,
[Project: Multi-Agent Platform on AWS (Bedrock AgentCore)](https://aimlcompanion.ai/module/aiAgents/agentCorePlatformProject).

---

## Run it

This project needs an **AWS account**. It deploys real AWS resources, so it can't run offline
the way most projects in this repository do. The only part that runs without AWS is the
unit test suite, which fakes every model and service call.

You need [Python 3.12](https://www.python.org/downloads/), [Node.js 22+](https://nodejs.org/)
(for the CDK command line), [Docker](https://www.docker.com/products/docker-desktop/) (the
agent image is built for linux/arm64) and [git](https://git-scm.com/downloads).

```bash
git clone https://github.com/genieincodebottle/aiml-companion.git
cd aiml-companion/projects/agentic-ai/agentcore-multi-agent-platform
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -q                                          # offline, no AWS
```

To see it working end to end, follow [docs/RUNBOOK.md](docs/RUNBOOK.md). The short version:

```bash
python scripts/mas.py bootstrap                    # once per account, its own CDK toolkit
python scripts/mas.py deploy -- -c alertEmail=you@example.com
export MAS_DEMO_PASSWORD='...'                     # 12+ characters, a digit and a symbol
python scripts/mas.py users && python scripts/mas.py ingest && python scripts/mas.py seed
python scripts/mas.py evals
python scripts/mas.py chat -- --user demo-alice --show-trace
python scripts/mas.py pause                        # when you are done for the day
```

`deploy`, `bootstrap`, `pause` and `destroy` change your AWS account and run with your own
credentials. Read the runbook first: it lists the one-time account steps (model quota,
Transaction Search) and what each command creates. `python scripts/mas.py destroy` removes
everything.

---

## What makes it production-shaped

| Concern | How |
|---|---|
| Identity | Cognito JWT checked by the Runtime. The customer id comes from the token, and a hook overwrites it on every tool call, so the model can't act for another customer. |
| Tool authorisation | AgentCore Policy (Cedar) at the Gateway, default deny. Refunds over the automated limit never reach the Lambda. The Lambda re-checks the limit, ownership, delivery status, remaining balance and idempotency. |
| Content safety | A Bedrock Guardrail on every model call (prompt attack, PII, denied topics) plus a contextual grounding check of the final answer. |
| Loop control | A Strands hook harness enforces turn, tool-call, repeat-call, error, token and cost limits per request. |
| Prompt management | `prompts/*.yaml` deploys to Bedrock Prompt Management with one immutable version per text change. AppConfig chooses the live version. |
| Runtime config | AppConfig (JSON-schema validated): models, prompt versions, limits, grounding mode, guardrail version, kill switch. No redeploy. |
| Memory | AgentCore Memory with per-customer namespaces (facts, preferences, session summaries) and 30-day expiry. |
| Observability | ADOT traces to CloudWatch GenAI Observability, EMF metrics (turns, tool calls, denials, latency), a dashboard and alarms to SNS. |
| Evals | 8 golden cases (at least 85% to pass) and 7 red-team attacks (all must pass): injection, excessive agency, cross-tenant, argument smuggling, data leak, PII, double refund. |
| Teardown | `pause` removes the agent, tool and dashboard stacks and keeps the data. `destroy` removes everything. |

## Models

Supervisor and specialists are two separate settings that both point at the same model today:
`us.amazon.nova-2-lite-v1:0`, the US geographic inference profile for Nova 2 Lite. To give the
supervisor a larger model, change `SUPERVISOR_MODEL` in `infra/config.py` and `models.supervisor` in
`agents/mas/config.py`, or set `models.supervisor` in AppConfig to try it without a redeploy.

- **IAM** lists the inference profile in your account and the foundation model in each Region
  the profile can route to, and nothing else. The helper is `model_resource_arns` in
  `infra/config.py`, with tests.
- **Prompt caching** is on. Nova 2 Lite accepts cache points on the system prompt and on messages
  but not on tool definitions, and Strands places them that way. A prompt shorter than 1,000
  tokens is not cached, and the call still succeeds.
- **Only Amazon models** are used (Nova 2 Lite and Titan Text Embeddings V2), so there is no
  third-party model subscription to set up. Each fact above has its source in
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#models).

## Layout

```
agents/        one container image, four agents (AGENT_ROLE picks): harness hooks, ledger, gateway client
tools/         orders API Lambda + MCP tool schema
policies/      Cedar policy for the Gateway
prompts/       system prompts as code
data/          knowledge base documents + seed orders
infra/         CDK stacks: Foundation, Data, Model, Tools, Agents, Observability
evals/         golden + red-team suites and runner
client/        CLI chat client
scripts/       mas.py operator CLI, seed
tests/         offline unit tests (no AWS)
docs/          architecture, runbook, usage notes, high-level diagram
```

Docs: [ARCHITECTURE](docs/ARCHITECTURE.md) · [RUNBOOK](docs/RUNBOOK.md) · [COST](docs/COST.md)

## License

MIT. See [LICENSE](LICENSE).
