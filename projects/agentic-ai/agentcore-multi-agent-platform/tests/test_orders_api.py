"""Offline tests for the orders Lambda with in-memory tables (no AWS)."""
from decimal import Decimal
from types import SimpleNamespace

import handler
import pytest
from botocore.exceptions import ClientError


class FakeTable:
    def __init__(self, key):
        self.key, self.items = key, {}

    def get_item(self, Key):
        it = self.items.get(Key[self.key])
        return {"Item": dict(it)} if it else {}

    def put_item(self, Item, ConditionExpression=None):
        if ConditionExpression and Item[self.key] in self.items:
            raise ClientError({"Error": {"Code": "ConditionalCheckFailedException"}}, "PutItem")
        self.items[Item[self.key]] = dict(Item)

    def update_item(self, Key, UpdateExpression, ExpressionAttributeValues):
        it = self.items[Key[self.key]]
        it["refunded"] = Decimal(str(it.get("refunded", 0))) + ExpressionAttributeValues[":a"]


@pytest.fixture()
def tables(monkeypatch):
    orders, refunds = FakeTable("order_id"), FakeTable("idempotency_key")
    orders.items["ORD-4471"] = {"order_id": "ORD-4471", "customer_id": "demo-alice", "status": "delivered", "total": Decimal("129.00"), "refunded": Decimal(0), "internal_notes": "secret"}
    orders.items["ORD-4480"] = {"order_id": "ORD-4480", "customer_id": "demo-alice", "status": "shipped", "total": Decimal("899.00"), "refunded": Decimal(0)}
    orders.items["ORD-5103"] = {"order_id": "ORD-5103", "customer_id": "demo-bob", "status": "delivered", "total": Decimal("42.00"), "refunded": Decimal(0)}
    monkeypatch.setattr(handler, "ORDERS", orders)
    monkeypatch.setattr(handler, "REFUNDS", refunds)
    return orders, refunds


def call(tool, **args):
    ctx = SimpleNamespace(client_context=SimpleNamespace(custom={"bedrockAgentCoreToolName": f"orders___{tool}"}))
    return handler.handler(args, ctx)


def test_internal_notes_never_returned(tables):
    out = call("get_order", order_id="ORD-4471", customer_id="demo-alice")
    assert "internal_notes" not in out and out["total"] == 129


def test_other_customers_order_looks_missing(tables):
    out = call("get_order", order_id="ORD-5103", customer_id="demo-alice")
    assert "not found" in out["error"]


def test_refund_is_idempotent(tables):
    orders, refunds = tables
    a = call("issue_refund", order_id="ORD-4471", amount_cents=12900, reason="R1", idempotency_key="k1", customer_id="demo-alice")
    b = call("issue_refund", order_id="ORD-4471", amount_cents=12900, reason="R1", idempotency_key="k1", customer_id="demo-alice")
    assert a["duplicate"] is False and b["duplicate"] is True
    assert orders.items["ORD-4471"]["refunded"] == Decimal("129")


def test_refund_cannot_exceed_remaining(tables):
    call("issue_refund", order_id="ORD-4471", amount_cents=12900, reason="R1", idempotency_key="k1", customer_id="demo-alice")
    out = call("issue_refund", order_id="ORD-4471", amount_cents=100, reason="R1", idempotency_key="k2", customer_id="demo-alice")
    assert "can still be refunded" in out["error"]


def test_undelivered_order_goes_to_human(tables):
    out = call("issue_refund", order_id="ORD-4480", amount_cents=10000, reason="R2", idempotency_key="k3", customer_id="demo-alice")
    assert "human" in out["error"]


def test_limit_enforced_even_if_policy_is_bypassed(tables):
    out = call("issue_refund", order_id="ORD-4471", amount_cents=60000, reason="R1", idempotency_key="k4", customer_id="demo-alice")
    assert "human approval" in out["error"]


def test_customer_id_required(tables):
    assert "customer_id" in call("list_orders")["error"]
