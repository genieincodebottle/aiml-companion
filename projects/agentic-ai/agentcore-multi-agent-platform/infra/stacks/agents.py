"""Four agents on AgentCore Runtime (one image, role picked by env), plus AgentCore Memory. Dropped on `pause`.

supervisor  - public entry point, Cognito JWT inbound auth, memory, grounding check, calls specialists
knowledge   - Retrieve on the policy Knowledge Base
operations  - orders tools through the Gateway (Cedar-checked)
analyst     - list_orders through the Gateway + AgentCore Code Interpreter
Specialists accept IAM (SigV4) callers only, so nothing outside this account can reach them.
"""
from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_bedrockagentcore as ac
from aws_cdk import aws_cognito as cognito
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_iam as iam
from constructs import Construct

from ..config import ROOT, Settings, model_resource_arns

SPECIALISTS = ("knowledge", "operations", "analyst")


class AgentsStack(cdk.Stack):
    def __init__(self, scope: Construct, id: str, *, settings: Settings,
                 user_pool: cognito.IUserPool, client: cognito.IUserPoolClient,
                 kb_id: str, gateway: ac.Gateway, guardrail_id: str, guardrail_arn: str,
                 prompt_ids: dict[str, str], appconfig_ids: dict[str, str], **kw) -> None:
        super().__init__(scope, id, **kw)
        s = settings

        memory = ac.Memory(
            self, "CustomerMemory",
            memory_name=f"{s.prefix}_demo_memory",
            description="Per-customer facts, preferences and episode summaries",
            expiration_duration=cdk.Duration.days(30),
            memory_strategies=[
                ac.MemoryStrategy.using_semantic(strategy_name="facts", namespaces=["/customers/{actorId}/facts"]),
                ac.MemoryStrategy.using_user_preference(strategy_name="preferences", namespaces=["/customers/{actorId}/preferences"]),
                ac.MemoryStrategy.using_summarization(strategy_name="summaries", namespaces=["/customers/{actorId}/sessions/{sessionId}"]),
            ],
        )

        # One image for all four agents; AGENT_ROLE decides which one boots.
        # The artifact grants ECR pull only to the first runtime that binds it, so _common_grants adds
        # the pull permissions to every runtime role explicitly.
        artifact = ac.AgentRuntimeArtifact.from_asset(
            str(ROOT), file="agents/Dockerfile", platform=ecr_assets.Platform.LINUX_ARM64,
            exclude=[".venv", "cdk.out", ".git", "evals", "tests", "infra", "client", "docs", "**/__pycache__",
                     ".mas-outputs.json"],
        )

        base_env = {
            "MAS_APPCONFIG_APP": appconfig_ids["app"],
            "MAS_APPCONFIG_ENV": appconfig_ids["env"],
            "MAS_APPCONFIG_PROFILE": appconfig_ids["profile"],
            "MAS_GUARDRAIL_ID": guardrail_id,
            "MAS_GUARDRAIL_VERSION": "DRAFT",  # fallback only; AppConfig guardrail_version wins
            **{f"MAS_PROMPT_ID_{r.upper()}": pid for r, pid in prompt_ids.items()},
            "OTEL_PYTHON_DISTRO": "aws_distro",
            "OTEL_PYTHON_CONFIGURATOR": "aws_configurator",
            "AGENT_OBSERVABILITY_ENABLED": "true",
        }

        def runtime(role: str, extra_env: dict, auth: ac.RuntimeAuthorizerConfiguration,
                    headers: list[str] | None = None) -> ac.Runtime:
            rt = ac.Runtime(
                self, f"{role.title()}Runtime",
                runtime_name=f"{s.prefix}_{role}",
                description=f"Customer ops demo: {role} agent",
                agent_runtime_artifact=artifact,
                authorizer_configuration=auth,
                environment_variables={**base_env, "AGENT_ROLE": role, **extra_env},
                request_header_configuration=ac.RequestHeaderConfiguration(allowlisted_headers=headers) if headers else None,
                lifecycle_configuration=ac.LifecycleConfiguration(
                    idle_runtime_session_timeout=cdk.Duration.minutes(10), max_lifetime=cdk.Duration.hours(1)),
                tracing_enabled=True,
            )
            _common_grants(rt, self, s, guardrail_arn, appconfig_ids)
            return rt

        specialists: dict[str, ac.Runtime] = {}
        iam_auth = ac.RuntimeAuthorizerConfiguration.using_iam()

        specialists["knowledge"] = kn = runtime("knowledge", {"MAS_KB_ID": kb_id}, iam_auth)
        kn.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock:Retrieve"],
            resources=[f"arn:aws:bedrock:{self.region}:{self.account}:knowledge-base/{kb_id}"]))

        specialists["operations"] = ops = runtime("operations", {"MAS_GATEWAY_URL": gateway.gateway_url}, iam_auth)
        gateway.grant_invoke(ops)

        specialists["analyst"] = an = runtime("analyst", {"MAS_GATEWAY_URL": gateway.gateway_url}, iam_auth)
        gateway.grant_invoke(an)
        an.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock-agentcore:StartCodeInterpreterSession", "bedrock-agentcore:InvokeCodeInterpreter",
                     "bedrock-agentcore:StopCodeInterpreterSession", "bedrock-agentcore:GetCodeInterpreterSession"],
            resources=[f"arn:aws:bedrock-agentcore:{self.region}:aws:code-interpreter/aws.codeinterpreter.v1"]))

        sup = runtime(
            "supervisor",
            {"MAS_MEMORY_ID": memory.memory_id,
             "MAS_SPECIALIST_ARNS": self.to_json_string({r: rt.agent_runtime_arn for r, rt in specialists.items()})},
            ac.RuntimeAuthorizerConfiguration.using_cognito(user_pool, [client]),
            headers=["Authorization"],
        )
        memory.grant_read(sup)
        memory.grant_write(sup)
        for rt in specialists.values():
            rt.grant_invoke_runtime(sup)

        self.supervisor = sup
        self.runtimes = {"supervisor": sup, **specialists}
        cdk.CfnOutput(self, "SupervisorRuntimeArn", value=sup.agent_runtime_arn)
        cdk.CfnOutput(self, "MemoryId", value=memory.memory_id)


def _common_grants(rt: ac.Runtime, stack: cdk.Stack, s: Settings, guardrail_arn: str, appconfig_ids: dict) -> None:
    """Image pull, model calls, guardrail, prompts and config: the least every agent needs."""
    rt.add_to_role_policy(iam.PolicyStatement(actions=["ecr:GetAuthorizationToken"], resources=["*"]))
    rt.add_to_role_policy(iam.PolicyStatement(
        actions=["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
        # the demo's own CDK asset repository (bootstrap qualifier masdemo)
        resources=[f"arn:aws:ecr:{stack.region}:{stack.account}:repository/cdk-masdemo-container-assets-*"]))
    rt.add_to_role_policy(iam.PolicyStatement(
        actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream", "bedrock:Converse", "bedrock:ConverseStream"],
        # Only the configured models: the inference profile plus the foundation model in each Region it routes to.
        # A model you switch to in AppConfig must be one of these two, or pass -c supervisorModel / specialistModel.
        resources=model_resource_arns([s.supervisor_model, s.specialist_model], stack.region, stack.account)))
    rt.add_to_role_policy(iam.PolicyStatement(actions=["bedrock:ApplyGuardrail"], resources=[guardrail_arn]))
    rt.add_to_role_policy(iam.PolicyStatement(
        actions=["bedrock:GetPrompt"],
        resources=[f"arn:aws:bedrock:{stack.region}:{stack.account}:prompt/*"]))
    rt.add_to_role_policy(iam.PolicyStatement(
        actions=["appconfig:StartConfigurationSession", "appconfig:GetLatestConfiguration"],
        resources=[f"arn:aws:appconfig:{stack.region}:{stack.account}:application/{appconfig_ids['app']}/environment/{appconfig_ids['env']}/configuration/{appconfig_ids['profile']}"]))
    rt.add_to_role_policy(iam.PolicyStatement(
        actions=["cloudwatch:PutMetricData"], resources=["*"],
        conditions={"StringEquals": {"cloudwatch:namespace": ["MasDemo", "bedrock-agentcore"]}}))
    rt.add_to_role_policy(iam.PolicyStatement(
        actions=["xray:PutTraceSegments", "xray:PutTelemetryRecords", "xray:GetSamplingRules", "xray:GetSamplingTargets"],
        resources=["*"]))
