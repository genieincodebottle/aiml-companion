"""Skill 5, tools. The functions the model can ask to use, and the code that runs them."""

import json

from .config import ROOT
from .guards import check_refund, find_order
from .payments import pay_with_retry


def tool(name, description, **inputs):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": inputs, "required": list(inputs)}}


TEXT, NUMBER = {"type": "string"}, {"type": "number"}

TOOLS = [
    tool("get_order", "Look up one of the customer's orders. Shows its status, items, prices and returns.",
         order_id=TEXT),
    tool("search_policy", "Search the shop's help pages, such as returns, delivery, payment and opening hours.",
         question=TEXT),
    tool("request_refund", "Ask for a refund for one returned item. Call get_order first to get the item id and price.",
         order_id=TEXT, item_id=TEXT, amount={**NUMBER, "description": "dollars"}),
    tool("open_skill", "Open the instructions for one kind of task, by name.", skill=TEXT),
]


def skills():
    """Agent Skills. The model first sees only each name and description, and opens the full text when it needs it."""
    found = {}
    for file in sorted((ROOT / "skills").glob("*/SKILL.md")):
        _, header, body = file.read_text(encoding="utf-8").split("---", 2)
        info = dict(line.split(": ", 1) for line in header.strip().splitlines())
        found[info["name"]] = {"description": info["description"], "text": body.strip()}
    return found


class Tools:
    """The tools for one signed-in customer. The customer's name comes from the sign-in, never from the model."""

    send_keys = True  # step 8 turns this off once, to show what goes wrong

    def __init__(self, customer, orders, payments, pages, trace):
        self.customer, self.orders, self.payments = customer, orders, payments
        self.pages, self.trace = pages, trace
        self.reported_paid = set()  # refunds that the payment system says it made
        self.waiting_for_approval = []

    def run(self, name, args):
        with self.trace.step(name, args=args) as entry:
            known = {t["name"]: t["parameters"] for t in TOOLS}
            if name not in known:
                result = {"error": f"there is no tool called {name}"}
            elif set(args) != set(known[name]["required"]):
                result = {"error": f"this tool needs {', '.join(known[name]['required'])}"}
            else:
                result = getattr(self, name)(**args)
            found = ", ".join(p["page"] for p in result.get("pages", []))
            entry["result"] = result.get("error") or result.get("status") or found or "ok"
            return json.dumps(result)

    def get_order(self, order_id):
        order = find_order(self.orders, self.customer, order_id)
        if not order:
            return {"error": "this customer has no such order"}
        items = {}
        for item_id, item in order["items"].items():
            refunded = item.get("refunded", 0) + self.payments.paid(str(order_id), item_id)
            items[item_id] = {**item, "refunded": refunded}
        return {**{k: v for k, v in order.items() if k != "customer"}, "items": items}

    def search_policy(self, question):
        return {"pages": self.pages.search(question)}

    def request_refund(self, order_id, item_id, amount):
        order_id = str(order_id)
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return {"error": "amount must be a number"}
        decision, reason = check_refund(self.orders, self.payments, self.customer, order_id, item_id, amount)
        if decision == "block":
            return {"status": "blocked", "reason": reason}
        if decision == "approve":
            request = {"order": order_id, "item": item_id, "amount": amount}
            if request not in self.waiting_for_approval:
                self.waiting_for_approval.append(request)
            return {"status": "waiting for approval", "reason": reason}
        # What was paid before is part of the key, so a retry matches and a later, separate refund doesn't.
        key = f"{order_id}-{item_id}-{self.payments.paid(order_id, item_id)}"
        try:
            pay_with_retry(self.payments, order_id, item_id, amount, self.trace, key if self.send_keys else None)
        except TimeoutError:
            return {"error": "the payment system isn't answering, so we don't know if the refund was paid"}
        self.reported_paid.add((order_id, item_id, amount))
        return {"status": "paid", "amount": amount}

    def open_skill(self, skill):
        found = skills().get(skill)
        return {"instructions": found["text"]} if found else {"error": f"there is no skill called {skill}"}
