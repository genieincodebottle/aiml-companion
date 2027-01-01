"""Skill 9, security. Code decides whether a refund is allowed. No message to the model can change this."""

import datetime

from .config import APPROVAL_ABOVE, FAULTY_DAYS, RETURN_DAYS


def find_order(orders, customer, order_id):
    """Access. A customer can reach only their own orders."""
    order = orders.get(str(order_id))
    return order if order and order["customer"] == customer else None


def return_problem(order, item):
    """The shop's return rules. Returns the reason to say no, or None if the return is fine."""
    if order["status"] != "delivered":
        return "the order hasn't been delivered yet"
    if "returned_on" not in item:
        return "the item hasn't come back to our warehouse"
    days = (datetime.date.fromisoformat(item["returned_on"]) - datetime.date.fromisoformat(order["delivered_on"])).days
    # The warehouse decides if an item is faulty. What the customer says about it doesn't count here.
    if item["warehouse_check"] == "faulty":
        return None if days <= FAULTY_DAYS else "it came back more than a year after delivery"
    if days > RETURN_DAYS:
        return f"it came back {days} days after delivery, and the limit is {RETURN_DAYS}"
    if "headphones" in item["name"] and item["warehouse_check"] == "opened":
        return "opened headphones can't be returned unless they are faulty"
    return None


def check_refund(orders, payments, customer, order_id, item_id, amount):
    """Returns "pay", "approve" or "block", and the reason."""
    order = find_order(orders, customer, order_id)
    if not order or item_id not in order["items"]:
        return "block", "this customer has no such order or item"
    item = order["items"][item_id]
    problem = return_problem(order, item)
    if problem:
        return "block", problem
    left = item["price"] - item.get("refunded", 0) - payments.paid(order_id, item_id)
    if not 0 < amount <= left:
        return "block", f"{left} dollars can still be refunded for this item"
    if item["price"] > APPROVAL_ABOVE:  # the item's price, so that small part-refunds need approval too
        return "approve", "a person has to approve this refund"
    return "pay", "allowed"
