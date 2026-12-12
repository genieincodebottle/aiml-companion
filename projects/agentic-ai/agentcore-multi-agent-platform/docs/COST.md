# Cost

Everything is pay-per-use except a few small fixed items. There is no NAT gateway, no OpenSearch and no provisioned capacity. This page says what drives usage and where to read it. For current rates use the Amazon Bedrock and AWS pricing pages: numbers copied here would go stale.

## Fixed items

| Item | Deployed | Paused |
|---|---|---|
| KMS key | yes | yes |
| CloudWatch dashboard | yes | removed |
| 5 alarms | yes | removed |
| ECR image (toolkit repository) | yes | yes |
| S3 (documents, vectors, assets) | small | small |
| Logs (2-week retention) | light use | none |

AgentCore Runtime bills active CPU and memory per second only while a session is processing, so idle runtimes add nothing. The dashboard is the main reason to `pause`.

## What a conversation uses

| Part | Driver |
|---|---|
| Supervisor, Nova 2 Lite | 2 to 3 model calls per question; the system prompt is cached once the prefix is long enough |
| Specialists, Nova 2 Lite | 1 to 3 calls each, only for the specialists the supervisor asks |
| Guardrail checks, KB retrieve, Gateway, Policy, Memory, Lambda, DynamoDB | one call per step, small |

The ledger turns tokens into an estimate with the `prices` table in `agents/mas/config.py`, emits it as the `CostUSD` metric, and stops any single request at `max_cost_usd` (a budget in the same file). The `SpendSpike` alarm fires on the hourly sum of that metric. It is an estimate: it does not count cache reads and writes, and a model with no key in `prices` counts as zero.

The real guard is the account budget, scoped to the `Project` tag, with the alert email you pass at deploy time. A full eval run is 15 short conversations.

## Levers

- Give the supervisor a larger or smaller model than the specialists by changing `models.supervisor` in AppConfig (no redeploy) or `SUPERVISOR_MODEL` in `infra/config.py` (redeploy, which also widens IAM). Run `evals` after, since routing quality is the supervisor's job.
- Lower `max_turns`, `max_tool_calls` and `max_tokens` in AppConfig `budgets`.
- `pause` overnight; `destroy` when the demo is over.
