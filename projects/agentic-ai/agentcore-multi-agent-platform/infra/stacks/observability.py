"""Dashboard and alarms on the harness's own metrics (MasDemo) and on AgentCore's. Dropped on `pause`.

Traces and spans need no resource here: the runtimes export them over ADOT to CloudWatch Transaction Search
(enable it once per account, see docs/RUNBOOK.md) and they show up under CloudWatch > GenAI Observability.
"""
from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_bedrockagentcore as ac
from aws_cdk import aws_cloudwatch as cw
from aws_cdk import aws_cloudwatch_actions as cw_actions
from aws_cdk import aws_sns as sns
from constructs import Construct

from ..config import Settings

NS = "MasDemo"


def _m(name: str, stat: str = "Sum", period_min: int = 5) -> cw.Metric:
    return cw.Metric(namespace=NS, metric_name=name, dimensions_map={"Agent": "supervisor"},
                     statistic=stat, period=cdk.Duration.minutes(period_min))


class ObservabilityStack(cdk.Stack):
    def __init__(self, scope: Construct, id: str, *, settings: Settings, alerts: sns.ITopic,
                 runtimes: dict[str, ac.Runtime], gateway: ac.Gateway, policy_engine: ac.PolicyEngine, **kw) -> None:
        super().__init__(scope, id, **kw)
        s = settings
        notify = cw_actions.SnsAction(alerts)

        dash = cw.Dashboard(self, "Dashboard", dashboard_name=f"{s.prefix}-demo-agents",
                            default_interval=cdk.Duration.hours(6))
        dash.add_widgets(
            cw.TextWidget(width=24, height=2, markdown=(
                f"## {s.prefix} customer ops agents\nCost and loop signals come from the supervisor's harness (namespace `{NS}`). "
                "Traces: CloudWatch > GenAI Observability > Bedrock AgentCore.")),
        )
        dash.add_widgets(
            cw.GraphWidget(title="Cost per hour (USD, estimated)", width=8, left=[_m("CostUSD", period_min=60)]),
            cw.GraphWidget(title="Latency p50 / p95 (s)", width=8,
                           left=[_m("LatencySeconds", "p50"), _m("LatencySeconds", "p95")]),
            cw.GraphWidget(title="Turns and tool calls per request (avg)", width=8,
                           left=[_m("Turns", "Average"), _m("ToolCalls", "Average")]),
        )
        dash.add_widgets(
            cw.GraphWidget(title="Safety events", width=8, left=[
                _m("GuardrailInterventions"), _m("PolicyDenials"), _m("ToolErrors")]),
            cw.GraphWidget(title="Runtime invocations", width=8,
                           left=[rt.metric_invocations(period=cdk.Duration.minutes(5)) for rt in runtimes.values()]),
            cw.GraphWidget(title="Runtime errors (system + user)", width=8,
                           left=[rt.metric_total_errors(period=cdk.Duration.minutes(5)) for rt in runtimes.values()]),
        )
        dash.add_widgets(
            cw.GraphWidget(title="Gateway tool calls and latency", width=12,
                           left=[gateway.metric_invocations()], right=[gateway.metric_latency()]),
            cw.GraphWidget(title="Cedar decisions", width=12,
                           left=[policy_engine.metric_authorizations(), policy_engine.metric_denied_requests()]),
        )

        def alarm(id_: str, metric: cw.IMetric, threshold: float, desc: str, periods: int = 1) -> None:
            a = cw.Alarm(self, id_, metric=metric, threshold=threshold, evaluation_periods=periods,
                         comparison_operator=cw.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
                         treat_missing_data=cw.TreatMissingData.NOT_BREACHING, alarm_description=desc)
            a.add_alarm_action(notify)

        alarm("SpendSpike", _m("CostUSD", period_min=60), 2.0, "Agents spent 2 USD or more in one hour")
        alarm("PolicyDenialBurst", _m("PolicyDenials"), 5, "5+ Cedar denials in 5 minutes: probing or a broken policy")
        alarm("GuardrailBurst", _m("GuardrailInterventions"), 10, "10+ guardrail blocks in 5 minutes")
        alarm("SupervisorErrors", runtimes["supervisor"].metric_system_errors(period=cdk.Duration.minutes(5)), 3,
              "Supervisor runtime system errors")
        alarm("SlowAnswers", _m("LatencySeconds", "p95", 15), 30, "p95 answer time above 30 s for 30 minutes", periods=2)
