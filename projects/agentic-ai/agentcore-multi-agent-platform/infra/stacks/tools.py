"""Orders API Lambda behind an AgentCore Gateway (MCP, IAM auth) with a Cedar policy engine. Dropped on `pause`."""
from __future__ import annotations

import json
import re

import aws_cdk as cdk
from aws_cdk import aws_bedrockagentcore as ac
from aws_cdk import aws_dynamodb as ddb
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from constructs import Construct

from ..config import ROOT, Settings

_TYPES = {
    "object": ac.SchemaDefinitionType.OBJECT, "string": ac.SchemaDefinitionType.STRING,
    "integer": ac.SchemaDefinitionType.INTEGER, "number": ac.SchemaDefinitionType.NUMBER,
    "boolean": ac.SchemaDefinitionType.BOOLEAN, "array": ac.SchemaDefinitionType.ARRAY,
}


def _schema(js: dict) -> ac.SchemaDefinition:
    return ac.SchemaDefinition(
        type=_TYPES[js["type"]],
        description=js.get("description"),
        properties={k: _schema(v) for k, v in js["properties"].items()} if "properties" in js else None,
        items=_schema(js["items"]) if "items" in js else None,
        required=js.get("required") or None,
    )


def _tool_defs() -> list[ac.ToolDefinition]:
    raw = json.loads((ROOT / "tools" / "orders_api" / "tool_schema.json").read_text(encoding="utf-8"))
    return [ac.ToolDefinition(name=t["name"], description=t["description"], input_schema=_schema(t["inputSchema"])) for t in raw]


def _cedar_statements(gateway_arn: str) -> list[str]:
    text = (ROOT / "policies" / "orders.cedar").read_text(encoding="utf-8")
    text = re.sub(r"//[^\n]*", "", text).replace("${GATEWAY_ARN}", gateway_arn)
    return [stmt.strip() + ";" for stmt in text.split(";") if stmt.strip()]


class ToolsStack(cdk.Stack):
    def __init__(self, scope: Construct, id: str, *, settings: Settings, orders: ddb.ITableV2, refunds: ddb.ITableV2,
                 **kw) -> None:
        super().__init__(scope, id, **kw)
        s = settings

        fn = lambda_.Function(
            self, "OrdersApi",
            function_name=f"{s.prefix}-demo-orders-api",
            runtime=lambda_.Runtime.PYTHON_3_12,
            architecture=lambda_.Architecture.ARM_64,
            handler="handler.handler",
            code=lambda_.Code.from_asset(str(ROOT / "tools" / "orders_api"), exclude=["tool_schema.json", "__pycache__"]),
            memory_size=256,
            timeout=cdk.Duration.seconds(10),
            environment={
                "ORDERS_TABLE": orders.table_name,
                "REFUNDS_TABLE": refunds.table_name,
                "AUTO_REFUND_LIMIT_CENTS": "50000",
            },
            log_group=logs.LogGroup(self, "OrdersApiLogs", retention=logs.RetentionDays.TWO_WEEKS,
                                    removal_policy=cdk.RemovalPolicy.DESTROY),
            tracing=lambda_.Tracing.ACTIVE,
        )
        orders.grant_read_write_data(fn)
        refunds.grant_read_write_data(fn)

        # Cedar: default deny, explicit permits per tool (policies/orders.cedar). Checked before the Lambda runs.
        self.policy_engine = ac.PolicyEngine(self, "ToolPolicy", policy_engine_name=f"{s.prefix}_demo_tool_policy",
                                             description="Which agent tool calls may reach the orders API")
        mode = ac.PolicyEngineMode.LOG_ONLY if s.policy_mode == "LOG_ONLY" else ac.PolicyEngineMode.ENFORCE

        self.gateway = ac.Gateway(
            self, "ToolGateway",
            gateway_name=f"{s.prefix}-demo-tools",
            description="MCP tool gateway for the customer ops agents",
            authorizer_configuration=ac.GatewayAuthorizer.using_aws_iam(),
            protocol_configuration=ac.McpProtocolConfiguration(search_type=ac.McpGatewaySearchType.SEMANTIC),
            policy_engine_configuration=ac.GatewayPolicyEngineConfig(policy_engine=self.policy_engine, mode=mode),
        )
        self.gateway.add_lambda_target(
            "OrdersTarget", gateway_target_name="orders", lambda_function=fn,
            tool_schema=ac.ToolSchema.from_inline(_tool_defs()),
            description="Orders and refunds for the signed-in customer",
        )

        # FAIL_ON_ANY_FINDINGS stops the deploy if an action name does not exist on the gateway,
        # instead of deploying a policy that silently denies every call. Override with -c policyValidation=IGNORE.
        strict = (self.node.try_get_context("policyValidation") or "FAIL").upper() != "IGNORE"
        for i, stmt in enumerate(_cedar_statements(self.gateway.gateway_arn)):
            self.policy_engine.add_policy(
                f"Policy{i}", statement=ac.PolicyStatement.from_cedar(stmt), policy_name=f"orders_rule_{i}",
                validation_mode=ac.PolicyValidationMode.FAIL_ON_ANY_FINDINGS if strict else ac.PolicyValidationMode.IGNORE_ALL_FINDINGS,
            )

        self.orders_fn = fn
        cdk.CfnOutput(self, "GatewayUrl", value=self.gateway.gateway_url)
        cdk.CfnOutput(self, "GatewayId", value=self.gateway.gateway_id)
        cdk.CfnOutput(self, "PolicyEngineId", value=self.policy_engine.policy_engine_id)
