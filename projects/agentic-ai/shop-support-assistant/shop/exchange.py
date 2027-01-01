"""Skill 10, coding agents. Code decides whether an exchange is allowed. It moves no money and changes nothing."""

from .config import APPROVAL_ABOVE
from .guards import find_order, return_problem


def answer(reason, allowed=False, customer_pays=0, refund=0, needs_approval=False):
    return {"allowed": allowed, "reason": reason, "customer_pays": customer_pays, "refund": refund,
            "needs_approval": needs_approval}


def check_exchange(orders, payments, stock, customer, order_id, item_id, new_item_id):
    order_id = str(order_id)
    order = find_order(orders, customer, order_id)
    if not order or item_id not in order["items"]:
        return answer("this customer has no such order or item")
    item = order["items"][item_id]
    problem = return_problem(order, item)
    if problem:
        return answer(problem)
    if item.get("refunded", 0) + payments.paid(order_id, item_id) > 0:
        return answer("this item has already been refunded, at least in part")
    new_item = stock.get(new_item_id)
    if not new_item or new_item["in_stock"] < 1:
        return answer("the new item isn't in stock")
    # Item prices only, so the delivery fee is never part of the amount.
    difference = new_item["price"] - item["price"]
    needs_approval = difference < 0 and item["price"] > APPROVAL_ABOVE
    return answer("the exchange is allowed", True, max(difference, 0), max(-difference, 0), needs_approval)
