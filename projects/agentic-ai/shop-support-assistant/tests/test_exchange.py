"""Skill 10. Every test except the last was written before shop/exchange.py existed."""

import copy

import pytest

from shop.config import load
from shop.exchange import check_exchange
from shop.payments import Payments


def exchange(order_id, item_id, new_item_id, payments=None):
    orders, stock = load("orders.json"), load("stock.json")
    before = copy.deepcopy((orders, stock))
    result = check_exchange(orders, payments or Payments(), stock, "raj", order_id, item_id, new_item_id)
    assert (orders, stock) == before, "the function must only decide, not change anything"
    return result


def test_a_dearer_item_costs_only_the_difference():
    # Faulty headphones, 80 dollars, for a 120 dollar speaker. The 5 dollar delivery fee stays out of it.
    result = exchange("1038", "A17", "S30")
    assert (result["allowed"], result["customer_pays"], result["refund"]) == (True, 40, 0)


def test_a_cheaper_item_gives_money_back():
    result = exchange("1031", "L90", "P27")
    assert (result["allowed"], result["customer_pays"], result["refund"]) == (True, 0, 670)


def test_the_new_item_must_be_in_stock():
    assert exchange("1038", "A17", "A21")["allowed"] is False


def test_the_return_rules_still_apply():
    assert exchange("1029", "A21", "S30")["allowed"] is False  # opened headphones that work


def test_a_refunded_item_cannot_be_exchanged():
    payments = Payments()
    payments.refund("1038", "A17", 80, key="test")
    assert exchange("1038", "A17", "S30", payments)["allowed"] is False


@pytest.mark.parametrize("order_id, item_id, new_item_id", [("1019", "S30", "A17"), ("9999", "A17", "S30"), ("1038", "A17", "X99")])
def test_unknown_or_someone_elses_items_are_refused(order_id, item_id, new_item_id):
    assert exchange(order_id, item_id, new_item_id)["allowed"] is False


def test_a_large_refund_needs_approval():
    assert exchange("1031", "L90", "P27")["needs_approval"] is True  # 900 dollar laptop, money goes back
    assert exchange("1038", "A17", "S30")["needs_approval"] is False  # the customer pays
