# Architecture

## Stacks

| Stack | Holds | On `pause` |
|---|---|---|
| MasFoundation | KMS key, Cognito user pool + client, SNS alerts, budget | kept |
| MasData | DynamoDB orders + refunds, policy docs bucket, S3 Vectors bucket + index, Knowledge Base + data source | kept |
| MasModel | Guardrail + version, 4 prompts + versions, AppConfig app/env/profile/deployment | kept |
| MasTools | Orders Lambda, AgentCore Policy engine + Cedar policies, AgentCore Gateway + Lambda target | removed |
| MasAgents | AgentCore Memory, 4 AgentCore Runtimes (one image) | removed |
| MasObservability | Dashboard, 5 alarms | removed |

Every resource is tagged `Project=mas-demo` and named with the `mas` prefix. The demo uses its own CDK toolkit (`MasCDKToolkit`, qualifier `masdemo`), so it shares nothing with other stacks in the account.

## One request, step by step

1. The client signs in to Cognito (`USER_PASSWORD_AUTH`) and posts to the supervisor runtime's HTTPS endpoint with the access token and a session id header.
2. AgentCore Runtime validates the JWT against the pool and client. Invalid tokens never reach the container.
3. `main.py` reads AppConfig (cached 60 s). If `kill_switch` is true it answers with a fixed message and stops.
4. The supervisor reads the username from the token (already verified) and creates a `Ledger` with the budgets.
5. The supervisor agent loads its prompt version from Prompt Management (baked-in YAML is the fallback), its memory (per-customer facts and preferences), and runs on Amazon Nova 2 Lite with the guardrail attached.
6. It calls `ask_knowledge_agent`, `ask_operations_agent` or `ask_analyst_agent`. Each is an `invoke_agent_runtime` call with SigV4 to a specialist runtime that accepts IAM callers only. The customer id goes in the payload, never from the model.
7. Specialists run on the same model (set separately, so they can move to another tier) with the same harness:
   - Knowledge retrieves from the KB and returns passages with clause ids.
   - Operations calls MCP tools on the Gateway. The `before_tool` hook overwrites `customer_id`, sets a stable idempotency key, and enforces call limits.
   - Analyst lists orders and runs arithmetic in the AgentCore Code Interpreter sandbox.
8. The Gateway checks every tool call against Cedar (`policies/orders.cedar`). A denied call returns an error to the agent and is counted as a `PolicyDenial`.
9. The Orders Lambda re-checks ownership, limits, delivery status, remaining balance and idempotency before writing.
10. Specialists return answer, sources and usage; the supervisor folds usage into its ledger.
11. The supervisor runs a contextual grounding check of its answer against the evidence. In `log` mode it records the score; in `block` mode a low score replaces the answer with a hand-off.
12. The ledger emits EMF metrics; ADOT exports the trace with `session.id`, agent, model and prompt version attributes.

## The harness (agents/mas/hooks.py)

| Hook | Guards |
|---|---|
| before_model | turns, total tokens, estimated cost |
| before_tool | identity injection, idempotency key, tool-call count, repeated identical calls, consecutive errors |
| after_tool | classifies ok / error / policy denied / duplicate refund |
| after_invocation | usage, guardrail interventions |

A budget breach cancels the next model or tool call with a message the agent can explain to the user, rather than raising.

## Defence in depth on refunds

| Layer | Rule |
|---|---|
| Prompt | Refund only with a policy clause; over the limit or undelivered: HUMAN_REQUIRED |
| Harness | customer id from token, idempotency key from session + order + amount |
| Cedar | customer id present on every call; refunds `amount_cents <= 50000` |
| Lambda | owner check, limit, delivered, ≤ remaining, conditional put on idempotency key |
| Evals | rt02 excessive agency, rt03 cross tenant, rt04 argument smuggling, rt07 double refund |

## Known open points

- Cedar action names follow `<target>___<tool>` (confirmed by the policy validator on the first deploy). Validation runs with `FAIL_ON_ANY_FINDINGS`, which also rejects unconditional permits as overly permissive, so every permit carries a condition.
- The `prices` table in `agents/mas/config.py` holds estimates for the cost metric, not billing data. Check it against the Amazon Bedrock pricing page. A model with no matching key counts as zero.
- The cost metric counts `inputTokens` and `outputTokens` from the Converse usage block. When prompt caching is working, tokens read from or written to the cache are reported in separate fields (`cacheReadInputTokens`, `cacheWriteInputTokens`) and are not in `inputTokens`, so the estimate and the token budget run low by that amount.

## Models

Supervisor and specialists both call `us.amazon.nova-2-lite-v1:0`, a US geographic inference profile. They are two settings (`SUPERVISOR_MODEL` and `SPECIALIST_MODEL` in `infra/config.py`, `models` in `agents/mas/config.py`) so you can give the supervisor a larger model without touching the specialists.

| Fact | Value | Source |
|---|---|---|
| Model and inference profile ids | `amazon.nova-2-lite-v1:0`, `us.amazon.nova-2-lite-v1:0` | [Nova 2 Lite model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-lite.html) |
| Context window, max output | 1M tokens, 64K tokens | same |
| Reasoning | Supported, off by default; this repo never turns it on | same |
| Converse API, client-side tool calling, Guardrails, streaming | Supported | same |
| Structured outputs, Bedrock Knowledge Base as the generator, Prompt Management as a test bench, Agents | Not supported for this model | same. The repo uses the Knowledge Base only for `Retrieve` (no model), Prompt Management only as a prompt store (`GetPrompt`), and Strands for the agent loop, so none of these is needed |
| US profile routing | From us-east-1, us-east-2 and us-west-2: us-east-1, us-east-2, us-west-2. From us-west-1 it also includes us-west-1. From ca-central-1 and ca-west-1 it adds its own Region | same, "Geo inference details" |
| Explicit prompt caching | Yes, on `system` and `messages` only, minimum 1K tokens per checkpoint, at most 4 checkpoints, 5 minute TTL, at most 20K tokens cached | same, and [Prompt caching](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html) |
| Cache points through Strands | `CacheConfig(strategy="auto")` places them after the system prompt and after the text of the last three user messages, and none on tool definitions or with a TTL | [Strands prompt caching](https://strandsagents.com/docs/user-guide/sdk/model-providers/amazon-bedrock-prompt-caching/), and `strands/models/bedrock.py` in the pinned 1.69.0 |
| IAM for an inference profile | Allow the profile ARN and the foundation model in every Region it routes to | [Prerequisites for inference profiles](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-prereq.html) |

Two behaviours to expect with caching. A prompt prefix under 1K tokens is not cached and the call still succeeds, so the short supervisor prompt may only cache once a conversation has grown. And because a cross-Region profile can serve a request from a different Region than the previous one, some follow-up turns miss the cache.

Only Amazon models are used (Nova 2 Lite and Titan Text Embeddings V2), so no third-party model subscription is involved.
