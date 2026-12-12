# Runbook

All commands that change AWS are run by the account owner with their own credentials. Region: us-east-1.

## One-time account setup

1. **Model access.** Both models are Amazon models, so there is no third-party subscription or use-case form. Check Service Quotas > Amazon Bedrock: the cross-region tokens-per-minute quota for Nova 2 Lite must be above 0, or calls fail with "not available for this account". Knowledge base ingestion uses Amazon Titan Text Embeddings V2, which needs the same quota check. If the console still lists a model under Model access, enable it there too.
2. **Transaction Search.** CloudWatch console > Settings > Transaction search > Enable (sampling 1% is enough for a demo; 100% shows every trace). Without it, GenAI Observability shows no spans.
3. **Cost allocation tag.** After the first deploy, Billing > Cost allocation tags > activate `Project`. The budget filters on `Project=mas-demo`; it reads zero until the tag is active (up to 24 h).
4. **Docker** running locally (the agent image builds as linux/arm64; Docker Desktop emulates it).
5. **Bootstrap** the demo's own CDK toolkit: `python scripts/mas.py bootstrap`.

## Deploy

```bash
python scripts/mas.py deploy -- -c alertEmail=you@example.com
```

Confirm the SNS subscription email. Then:

```bash
export MAS_DEMO_PASSWORD='...'        # PowerShell: $env:MAS_DEMO_PASSWORD='...'
python scripts/mas.py users           # demo-alice, demo-bob
python scripts/mas.py ingest          # KB indexing, about a minute
python scripts/mas.py seed            # reset demo orders
python scripts/mas.py evals           # must pass before you demo
```

## Daily use

| Want | Run |
|---|---|
| Chat | `python scripts/mas.py chat -- --user demo-alice --show-trace` |
| Reset data after refund demos | `python scripts/mas.py seed` |
| Stop costs for the night | `python scripts/mas.py pause` |
| Start again | `python scripts/mas.py resume` (then `evals`) |
| See what is up | `python scripts/mas.py status` (read-only) |
| Remove everything | `python scripts/mas.py destroy` |

## Changing behaviour without a redeploy

AppConfig app `mas-demo`, profile `runtime`. Create a new hosted version and deploy it to env `demo`; agents pick it up within a minute.

- `kill_switch: true` stops all agents answering.
- `models.<role>` switches model (for example a larger Nova model for `supervisor` only). Two limits: IAM allows only the two models set in `infra/config.py`, so a third model needs a redeploy with `-c supervisorModel=...`; and `prices` in `agents/mas/config.py` needs a matching key or the cost metric reads zero.
- `prompt_versions.<role>` rolls a prompt forward or back.
- `budgets.*` tightens loop limits; `grounding_mode: "block"` enforces the grounding check.

A later `deploy` of MasModel overwrites console edits with the values in `infra/stacks/model.py`.

Prompt text changes: edit `prompts/<role>.yaml`, deploy MasModel. A new prompt version is created and AppConfig points to it. Old versions are retained for rollback.

## Troubleshooting

| Symptom | Check |
|---|---|
| Deploy fails on a `BedrockAgentCore::Policy` | Cedar validation found an unknown action. Redeploy with `-c policyValidation=IGNORE -c policyMode=LOG_ONLY`, run evals, read the gateway's policy decision logs for the real action names, fix `policies/orders.cedar`, then redeploy without the flags. |
| Every tool call denied | Same as above; `PolicyDenials` metric spikes. |
| `AccessDeniedException` on model call | The inference profile id is wrong in AppConfig, or the model is not one of the two in `infra/config.py` (IAM lists only those, plus the Regions the profile routes to). |
| `... not available for this account` | That model's tokens-per-minute quota is 0 (Service Quotas > Amazon Bedrock). Request an increase or pick a model with quota. |
| Benign questions blocked | Guardrail prompt-attack filter is HIGH on input. Lower to MEDIUM in `model.py`. |
| Chat returns 401 | Token expired (60 min) or the user has no permanent password: rerun `users`. |
| KB answers "NO_POLICY_FOUND" | Run `ingest`; check the data source sync status. |
| No traces | Transaction Search not enabled (step 2). |

## Removing the CDK toolkit

`destroy` leaves `MasCDKToolkit` (its bucket and image repo are retained by design). To remove it: empty the `cdk-masdemo-assets-*` bucket and the `cdk-masdemo-container-assets-*` repository, then delete the `MasCDKToolkit` stack in the CloudFormation console.
