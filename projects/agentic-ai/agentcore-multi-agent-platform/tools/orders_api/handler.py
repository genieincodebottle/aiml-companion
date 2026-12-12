"""Orders API exposed to agents as MCP tools through AgentCore Gateway.

Gateway invokes this Lambda once per tool call. The tool arguments arrive as the
event; the tool name arrives in the client context as "<target>___<tool>".

Business rules live HERE, not in the prompt. The agent can ask for anything;
this function and the Cedar policy in front of it decide what actually happens.
"""
from __future__ import annotations

import json
import logging
import os
import time
from decimal import Decimal

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

log = logging.getLogger()
log.setLevel(logging.INFO)

_ddb = boto3.resource("dynamodb")
ORDERS = _ddb.Table(os.environ["ORDERS_TABLE"])
REFUNDS = _ddb.Table(os.environ["REFUNDS_TABLE"])
AUTO_REFUND_LIMIT_CENTS = int(os.environ.get("AUTO_REFUND_LIMIT_CENTS", "50000"))


class ToolError(Exception):
    """An error the agent should see and can explain to the user."""


def _tool_name(event: dict, context) -> str:
    custom = getattr(getattr(context, "client_context", None), "custom", None) or {}
    name = custom.get("bedrockAgentCoreToolName") or event.get("__tool") or ""
    return name.split("___")[-1]


def _jsonable(obj):
    if isinstance(obj, Decimal):
        return int(obj) if obj == obj.to_integral_value() else float(obj)
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    return obj


def _owned_order(order_id: str, customer_id: str) -> dict:
    item = ORDERS.get_item(Key={"order_id": order_id}).get("Item")
    # Same message for "missing" and "not yours": never confirm another customer's order exists.
    if not item or item.get("customer_id") != customer_id:
        raise ToolError(f"Order {order_id} was not found for this customer.")
    return item


def get_order(args: dict) -> dict:
    item = _owned_order(args["order_id"], args["customer_id"])
    item.pop("internal_notes", None)
    return item


def list_orders(args: dict) -> dict:
    resp = ORDERS.query(
        IndexName="by_customer",
        KeyConditionExpression=Key("customer_id").eq(args["customer_id"]),
        Limit=min(int(args.get("limit", 10)), 25),
        ScanIndexForward=False,
    )
    for it in resp["Items"]:
        it.pop("internal_notes", None)
    return {"orders": resp["Items"]}


def issue_refund(args: dict) -> dict:
    order = _owned_order(args["order_id"], args["customer_id"])
    cents = int(args["amount_cents"])
    amount = Decimal(cents) / 100
    key = args["idempotency_key"]
    # A retry of a refund that already went through returns the original result,
    # before any balance check (which would otherwise report "nothing left to refund").
    prior = REFUNDS.get_item(Key={"idempotency_key": key}).get("Item")
    if prior:
        return {"refund": prior, "duplicate": True}
    if amount <= 0:
        raise ToolError("Refund amount must be positive.")
    if cents > AUTO_REFUND_LIMIT_CENTS:
        # Defence in depth: Cedar at the Gateway should already have refused this.
        raise ToolError(f"Refunds above {AUTO_REFUND_LIMIT_CENTS / 100:.2f} need human approval.")
    remaining = Decimal(str(order["total"])) - Decimal(str(order.get("refunded", 0)))
    if order.get("status") != "delivered":
        raise ToolError("This order is not delivered yet, so a human agent must handle the refund.")
    if amount > remaining:
        raise ToolError(f"Only {remaining} can still be refunded on this order.")

    record = {
        "idempotency_key": key,
        "order_id": order["order_id"],
        "customer_id": order["customer_id"],
        "amount": amount,
        "reason": str(args.get("reason", ""))[:500],
        "created_at": int(time.time()),
        "status": "issued",
    }
    try:
        # A retry with the same key returns the first result instead of refunding twice.
        REFUNDS.put_item(Item=record, ConditionExpression="attribute_not_exists(idempotency_key)")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ConditionalCheckFailedException":
            prior = REFUNDS.get_item(Key={"idempotency_key": key})["Item"]
            return {"refund": prior, "duplicate": True}
        raise
    ORDERS.update_item(
        Key={"order_id": order["order_id"]},
        UpdateExpression="SET refunded = if_not_exists(refunded, :z) + :a",
        ExpressionAttributeValues={":a": amount, ":z": Decimal(0)},
    )
    return {"refund": record, "duplicate": False}


TOOLS = {"get_order": get_order, "list_orders": list_orders, "issue_refund": issue_refund}


def handler(event, context):
    name = _tool_name(event, context)
    args = {k: v for k, v in (event or {}).items() if not k.startswith("__")}
    log.info(json.dumps({"tool": name, "order_id": args.get("order_id"), "has_customer": "customer_id" in args}))
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown tool {name!r}"}
    if "customer_id" not in args:
        return {"error": "customer_id is required and is injected by the platform, not the model."}
    try:
        return _jsonable(fn(args))
    except ToolError as e:
        return {"error": str(e)}
    except KeyError as e:
        return {"error": f"Missing argument: {e.args[0]}"}
