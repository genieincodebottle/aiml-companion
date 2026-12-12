"""Offline tests for the model wiring: caching on Nova, and IAM that matches the inference profile's Regions."""
import pytest
from mas.agentkit import model_for
from mas.config import DEFAULTS

from infra.config import SPECIALIST_MODEL, SUPERVISOR_MODEL, model_resource_arns

PROFILE = "us.amazon.nova-2-lite-v1:0"


def test_infra_and_runtime_defaults_agree():
    """infra/config.py decides what IAM allows; the agent defaults decide what is called. They must match."""
    assert DEFAULTS["models"]["supervisor"] == SUPERVISOR_MODEL
    for role in ("knowledge", "operations", "analyst"):
        assert DEFAULTS["models"][role] == SPECIALIST_MODEL


def test_nova_gets_cache_points_on_system_and_messages_but_not_tools():
    model, model_id = model_for("supervisor", DEFAULTS)
    assert model_id == PROFILE
    tool = {"name": "t", "description": "d", "inputSchema": {"json": {"type": "object", "properties": {}}}}
    req = model.format_request([{"role": "user", "content": [{"text": "hello"}]}], [tool], [{"text": "You are a support agent."}])
    assert req["system"][-1] == {"cachePoint": {"type": "default"}}
    assert req["messages"][-1]["content"][-1] == {"cachePoint": {"type": "default"}}
    assert not any("cachePoint" in t for t in req["toolConfig"]["tools"]), "Nova rejects a cache point after tool definitions"
    assert "ttl" not in str(req), "Nova accepts no ttl on a cache point"


def test_us_profile_arns_cover_profile_and_every_routed_region():
    arns = model_resource_arns([PROFILE, PROFILE], "us-east-1", "111111111111")
    assert arns == [
        "arn:aws:bedrock:us-east-1:111111111111:inference-profile/us.amazon.nova-2-lite-v1:0",
        "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-2-lite-v1:0",
        "arn:aws:bedrock:us-east-2::foundation-model/amazon.nova-2-lite-v1:0",
        "arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-2-lite-v1:0",
    ]


def test_plain_model_id_is_in_region_only():
    assert model_resource_arns(["amazon.nova-2-lite-v1:0"], "us-east-1", "111111111111") == [
        "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-2-lite-v1:0"]


@pytest.mark.parametrize("bad", ["eu.amazon.nova-2-lite-v1:0", "global.amazon.nova-2-lite-v1:0"])
def test_unmapped_geographies_fail_loudly(bad):
    with pytest.raises(ValueError):
        model_resource_arns([bad], "us-east-1", "111111111111")


def test_us_profile_from_an_unmapped_region_fails_loudly():
    with pytest.raises(ValueError):
        model_resource_arns([PROFILE], "eu-west-1", "111111111111")
