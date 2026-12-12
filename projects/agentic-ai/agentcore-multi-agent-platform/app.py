#!/usr/bin/env python3
"""CDK app: six stacks so `make pause` can drop the paid-per-hour parts and keep data, prompts and identity."""
import aws_cdk as cdk

from infra.config import load
from infra.stacks.agents import AgentsStack
from infra.stacks.data import DataStack
from infra.stacks.foundation import FoundationStack
from infra.stacks.model import ModelStack
from infra.stacks.observability import ObservabilityStack
from infra.stacks.tools import ToolsStack

app = cdk.App()
s = load(app)
env = cdk.Environment(account=s.account or None, region=s.region)
P = s.prefix.capitalize()

# Kept on pause
foundation = FoundationStack(app, f"{P}Foundation", settings=s, env=env)
data = DataStack(app, f"{P}Data", settings=s, key=foundation.key, env=env)
model = ModelStack(app, f"{P}Model", settings=s, env=env)

# Dropped on pause, recreated on resume
tools = ToolsStack(app, f"{P}Tools", settings=s, orders=data.orders, refunds=data.refunds, env=env)
agents = AgentsStack(
    app, f"{P}Agents", settings=s, env=env,
    user_pool=foundation.user_pool, client=foundation.client,
    kb_id=data.kb.attr_knowledge_base_id, gateway=tools.gateway,
    guardrail_id=model.guardrail_id, guardrail_arn=model.guardrail_arn, 
    prompt_ids=model.prompt_ids, appconfig_ids=model.appconfig_ids,
)
ObservabilityStack(app, f"{P}Observability", settings=s, env=env, alerts=foundation.alerts,
                   runtimes=agents.runtimes, gateway=tools.gateway, policy_engine=tools.policy_engine)

for k, v in s.tags.items():
    cdk.Tags.of(app).add(k, v)

app.synth()
