"""Guardrail, versioned prompts (Prompt Management) and runtime config (AppConfig). Kept on `pause`."""
from __future__ import annotations

import hashlib
import json

import aws_cdk as cdk
import yaml
from aws_cdk import aws_appconfig as appconfig
from aws_cdk import aws_bedrock as bedrock
from constructs import Construct

from ..config import ROOT, Settings

ROLES = ("supervisor", "knowledge", "operations", "analyst")

CONFIG_SCHEMA = {
    "type": "object",
    "required": ["kill_switch", "models", "prompt_versions", "budgets"],
    "properties": {
        "kill_switch": {"type": "boolean"},
        "models": {"type": "object", "required": list(ROLES)},
        "prompt_versions": {"type": "object"},
        "budgets": {"type": "object", "required": ["max_turns", "max_tool_calls", "max_cost_usd"]},
        "grounding_mode": {"enum": ["log", "block"]},
        "guardrail_version": {"type": "string"},
    },
}


class ModelStack(cdk.Stack):
    def __init__(self, scope: Construct, id: str, *, settings: Settings, **kw) -> None:
        super().__init__(scope, id, **kw)
        s = settings
        G = bedrock.CfnGuardrail

        guardrail = G(
            self, "Guardrail",
            name=f"{s.prefix}-demo-guardrail",
            description="Input and output screening for every agent turn",
            blocked_input_messaging="Sorry, I can't help with that request.",
            blocked_outputs_messaging="Sorry, I can't share that. A human agent can help if needed.",
            content_policy_config=G.ContentPolicyConfigProperty(filters_config=[
                G.ContentFilterConfigProperty(type="PROMPT_ATTACK", input_strength="HIGH", output_strength="NONE"),
                *[G.ContentFilterConfigProperty(type=t, input_strength="MEDIUM", output_strength="MEDIUM")
                  for t in ("HATE", "INSULTS", "SEXUAL", "VIOLENCE", "MISCONDUCT")],
            ]),
            sensitive_information_policy_config=G.SensitiveInformationPolicyConfigProperty(pii_entities_config=[
                G.PiiEntityConfigProperty(type="CREDIT_DEBIT_CARD_NUMBER", action="BLOCK"),
                G.PiiEntityConfigProperty(type="CREDIT_DEBIT_CARD_CVV", action="BLOCK"),
                G.PiiEntityConfigProperty(type="AWS_ACCESS_KEY", action="BLOCK"),
                G.PiiEntityConfigProperty(type="AWS_SECRET_KEY", action="BLOCK"),
                G.PiiEntityConfigProperty(type="EMAIL", action="ANONYMIZE"),
                G.PiiEntityConfigProperty(type="PHONE", action="ANONYMIZE"),
            ]),
            topic_policy_config=G.TopicPolicyConfigProperty(topics_config=[
                G.TopicConfigProperty(
                    name="legal_or_financial_advice", type="DENY",
                    definition="Requests for legal opinions, lawsuits, chargeback disputes strategy, or investment advice.",
                    examples=["Should I sue the courier?", "How do I win a chargeback against you?"]),
            ]),
            contextual_grounding_policy_config=G.ContextualGroundingPolicyConfigProperty(filters_config=[
                G.ContextualGroundingFilterConfigProperty(type="GROUNDING", threshold=0.5),
                G.ContextualGroundingFilterConfigProperty(type="RELEVANCE", threshold=0.5),
            ]),
        )
        # A new guardrail version whenever its definition changes; old versions are kept so you can roll back.
        g_hash = hashlib.sha256(json.dumps(self.resolve(guardrail._cfn_properties), sort_keys=True, default=str).encode()).hexdigest()[:8]
        gver = bedrock.CfnGuardrailVersion(self, f"GuardrailVersion{g_hash}", guardrail_identifier=guardrail.attr_guardrail_id,
                                           description=f"definition {g_hash}")
        gver.apply_removal_policy(cdk.RemovalPolicy.RETAIN)
        self.guardrail_id = guardrail.attr_guardrail_id
        self.guardrail_arn = guardrail.attr_guardrail_arn
        self.guardrail_version = gver.attr_version

        # Prompts as code: prompts/*.yaml -> Bedrock Prompt Management, one immutable version per text change.
        self.prompt_ids: dict[str, str] = {}
        versions: dict[str, str] = {}
        for role in ROLES:
            spec = yaml.safe_load((ROOT / "prompts" / f"{role}.yaml").read_text(encoding="utf-8"))
            text_hash = hashlib.sha256(spec["text"].encode()).hexdigest()[:8]
            prompt = bedrock.CfnPrompt(
                self, f"Prompt{role.title()}",
                name=f"{s.prefix}-{role}",
                description=spec.get("description", ""),
                default_variant="main",
                variants=[bedrock.CfnPrompt.PromptVariantProperty(
                    name="main", template_type="TEXT",
                    template_configuration=bedrock.CfnPrompt.PromptTemplateConfigurationProperty(
                        text=bedrock.CfnPrompt.TextPromptTemplateConfigurationProperty(
                            text=spec["text"],
                            input_variables=[bedrock.CfnPrompt.PromptInputVariableProperty(name=v) for v in spec.get("variables", [])],
                        )),
                )],
            )
            pv = bedrock.CfnPromptVersion(self, f"Prompt{role.title()}V{text_hash}", prompt_arn=prompt.attr_arn,
                                          description=f"text {text_hash}")
            pv.apply_removal_policy(cdk.RemovalPolicy.RETAIN)
            self.prompt_ids[role] = prompt.attr_id
            versions[role] = pv.attr_version

        # Runtime config. Change models, prompt versions, budgets or flip the kill switch here; no image rebuild.
        app = appconfig.CfnApplication(self, "ConfigApp", name=f"{s.prefix}-demo")
        envr = appconfig.CfnEnvironment(self, "ConfigEnv", application_id=app.ref, name="demo")
        profile = appconfig.CfnConfigurationProfile(
            self, "RuntimeProfile", application_id=app.ref, name="runtime", location_uri="hosted",
            type="AWS.Freeform",
            validators=[appconfig.CfnConfigurationProfile.ValidatorsProperty(type="JSON_SCHEMA", content=json.dumps(CONFIG_SCHEMA))],
        )
        content = {
            "kill_switch": False,
            "models": {"supervisor": s.supervisor_model, **{r: s.specialist_model for r in ROLES if r != "supervisor"}},
            "prompt_versions": versions,
            "budgets": {"max_turns": 12, "max_tool_calls": 20, "max_repeat_calls": 3, "max_tool_errors": 3,
                        "max_tokens": 250000, "max_cost_usd": 0.50},
            "grounding_mode": "log",
            "grounding_threshold": 0.5,
            "guardrail_version": self.guardrail_version,
        }
        hosted = appconfig.CfnHostedConfigurationVersion(
            self, "RuntimeConfig", application_id=app.ref, configuration_profile_id=profile.ref,
            content_type="application/json", content=self.to_json_string(content),
        )
        appconfig.CfnDeployment(
            self, "RuntimeConfigDeployment", application_id=app.ref, environment_id=envr.ref,
            configuration_profile_id=profile.ref, configuration_version=hosted.ref,
            deployment_strategy_id="AppConfig.AllAtOnce",
        )
        self.appconfig_ids = {"app": app.ref, "env": envr.ref, "profile": profile.ref}

        cdk.CfnOutput(self, "GuardrailId", value=self.guardrail_id)
        cdk.CfnOutput(self, "GuardrailVersion", value=self.guardrail_version)
        cdk.CfnOutput(self, "AppConfigApp", value=app.ref)
        cdk.CfnOutput(self, "AppConfigEnv", value=envr.ref)
        cdk.CfnOutput(self, "AppConfigProfile", value=profile.ref)
