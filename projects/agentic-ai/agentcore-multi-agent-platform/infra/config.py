"""Deployment settings. Override any of these with `-c key=value` on the cdk command line."""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass

import aws_cdk as cdk

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Two settings on purpose: the supervisor does routing and the specialists do narrow work, so you may
# want a different tier for each. Both are Amazon Nova 2 Lite today, so changing one later is one line here
# (or `-c supervisorModel=...` on the cdk command line).
SUPERVISOR_MODEL = "us.amazon.nova-2-lite-v1:0"
SPECIALIST_MODEL = "us.amazon.nova-2-lite-v1:0"

# Where the US geo profile may route a request, by the Region you call it from.
# Source: the Nova 2 Lite model card, "Geo inference details" (see docs/ARCHITECTURE.md for the URL).
# Copy the row for another model from its own card; the rows differ between models.
_US_PROFILE_ROUTES = {
    "us-east-1": ("us-east-1", "us-east-2", "us-west-2"),
    "us-east-2": ("us-east-1", "us-east-2", "us-west-2"),
    "us-west-1": ("us-east-1", "us-east-2", "us-west-1", "us-west-2"),
    "us-west-2": ("us-east-1", "us-east-2", "us-west-2"),
    "ca-central-1": ("ca-central-1", "us-east-1", "us-east-2", "us-west-2"),
    "ca-west-1": ("ca-west-1", "us-east-1", "us-east-2", "us-west-2"),
}
_OTHER_GEO_PREFIXES = ("eu.", "apac.", "jp.", "au.", "global.", "us-gov.")


def model_resource_arns(model_ids: list[str], region: str, account: str) -> list[str]:
    """IAM resources for calling these models: the inference profile in this account, plus the
    foundation model in every Region the profile can route to. The profile call is authorised against
    all of them, so listing only the profile ARN gives AccessDenied."""
    arns: list[str] = []
    for mid in dict.fromkeys(model_ids):  # unique, order kept
        if mid.startswith(_OTHER_GEO_PREFIXES):
            raise ValueError(f"{mid}: only 'us.' profiles or plain model ids are mapped; add this geography's routes first")
        if mid.startswith("us."):
            if region not in _US_PROFILE_ROUTES:
                raise ValueError(f"{mid} cannot be called from {region}; use one of {sorted(_US_PROFILE_ROUTES)}")
            arns.append(f"arn:aws:bedrock:{region}:{account}:inference-profile/{mid}")
            arns += [f"arn:aws:bedrock:{r}::foundation-model/{mid[3:]}" for r in _US_PROFILE_ROUTES[region]]
        else:
            arns.append(f"arn:aws:bedrock:{region}::foundation-model/{mid}")
    return arns


@dataclass(frozen=True)
class Settings:
    account: str
    region: str
    prefix: str
    alert_email: str | None
    monthly_budget_usd: int
    policy_mode: str  # ENFORCE or LOG_ONLY (use LOG_ONLY only to debug a policy that denies everything)
    supervisor_model: str
    specialist_model: str

    @property
    def tags(self) -> dict:
        return {"Project": "mas-demo", "Owner": "platform-demo", "CostCenter": "demo"}


def load(app: cdk.App) -> Settings:
    ctx = app.node.try_get_context
    return Settings(
        account=ctx("account") or os.environ.get("CDK_DEFAULT_ACCOUNT", ""),
        region=ctx("region") or os.environ.get("CDK_DEFAULT_REGION") or "us-east-1",
        prefix=ctx("prefix") or "mas",
        alert_email=ctx("alertEmail"),
        monthly_budget_usd=int(ctx("monthlyBudgetUsd") or 20),
        policy_mode=(ctx("policyMode") or "ENFORCE").upper(),
        supervisor_model=ctx("supervisorModel") or SUPERVISOR_MODEL,
        specialist_model=ctx("specialistModel") or SPECIALIST_MODEL,
    )
