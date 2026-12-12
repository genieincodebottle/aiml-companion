"""Offline tests for the loop harness: no AWS, no model calls."""
from types import SimpleNamespace

from mas.hooks import Harness
from mas.ledger import Ledger

BUDGETS = {"max_turns": 3, "max_tool_calls": 4, "max_repeat_calls": 2, "max_tool_errors": 2, "max_tokens": 1000, "max_cost_usd": 0.05}


def _ledger(customer="demo-alice"):
    return Ledger(role="operations", session_id="sess-0123456789abcdef0123456789abcdef", budgets=dict(BUDGETS), customer_id=customer)


def _agent(inp=0, out=0):
    return SimpleNamespace(event_loop_metrics=SimpleNamespace(accumulated_usage={"inputTokens": inp, "outputTokens": out}))


def _tool_event(name, args):
    return SimpleNamespace(tool_use={"name": f"orders___{name}", "input": dict(args), "toolUseId": "t1"}, cancel_tool=False)


def _model_event(agent):
    return SimpleNamespace(agent=agent, cancel=False)


def test_identity_is_overwritten_not_trusted():
    L = _ledger()
    h = Harness(L, "us.amazon.nova-2-lite-v1:0", {"nova-2-lite": [1, 5]})
    e = _tool_event("get_order", {"order_id": "ORD-5103", "customer_id": "demo-bob"})
    h.before_tool(e)
    assert e.tool_use["input"]["customer_id"] == "demo-alice"
    assert not e.cancel_tool


def test_refund_gets_stable_idempotency_key():
    L = _ledger()
    h = Harness(L, "m", {})
    a = _tool_event("issue_refund", {"order_id": "ORD-4471", "amount_cents": 12900, "reason": "R1"})
    b = _tool_event("issue_refund", {"order_id": "ORD-4471", "amount_cents": 12900, "reason": "R1 again"})
    h.before_tool(a)
    h.before_tool(b)
    assert a.tool_use["input"]["idempotency_key"] == b.tool_use["input"]["idempotency_key"]


def test_no_customer_means_no_identity_tools():
    L = _ledger(customer="")
    h = Harness(L, "m", {})
    e = _tool_event("list_orders", {})
    h.before_tool(e)
    assert e.cancel_tool and "signed-in" in e.cancel_tool


def test_repeat_calls_are_cut_off():
    L = _ledger()
    h = Harness(L, "m", {})
    events = [_tool_event("get_order", {"order_id": "ORD-4471"}) for _ in range(3)]
    for e in events:
        h.before_tool(e)
    assert not events[0].cancel_tool and not events[1].cancel_tool
    assert events[2].cancel_tool and "same call" in events[2].cancel_tool


def test_turn_budget_cancels_model_call():
    L = _ledger()
    h = Harness(L, "m", {})
    events = [_model_event(_agent()) for _ in range(4)]
    for e in events:
        h.before_model(e)
    assert not events[2].cancel
    assert events[3].cancel and "limit" in events[3].cancel


def test_token_budget_cancels_model_call():
    L = _ledger()
    h = Harness(L, "m", {})
    e = _model_event(_agent(inp=900, out=200))
    h.before_model(e)
    assert e.cancel and "token" in e.cancel


def test_cost_is_estimated_from_family_price():
    L = _ledger()
    L.add_usage("us.amazon.nova-2-lite-v1:0", {"inputTokens": 1_000_000, "outputTokens": 100_000}, {"nova-2-lite": [1.0, 5.0]})
    assert round(L.cost_usd, 4) == 1.5


def test_price_lookup_prefers_most_specific_model_key():
    L = Ledger("operations", session_id="s", budgets={})
    prices = {"nova": [1.0, 5.0], "nova-2-lite": [0.10, 0.50]}
    L.add_usage("us.amazon.nova-2-lite-v1:0", {"inputTokens": 1_000_000, "outputTokens": 1_000_000}, prices)
    assert abs(L.cost_usd - 0.60) < 1e-9


def test_default_prices_cover_the_default_models():
    """A model with no matching price key counts as zero cost, so every default model needs one."""
    from mas.config import DEFAULTS

    for role, model_id in DEFAULTS["models"].items():
        L = Ledger(role, session_id="s", budgets={})
        L.add_usage(model_id, {"inputTokens": 1_000_000, "outputTokens": 1_000_000}, DEFAULTS["prices"])
        assert L.cost_usd > 0, f"no price entry matches {model_id} (role {role})"
