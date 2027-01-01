"""Skill 8, reliability. A fake payment system that can fail in the ways a real one does."""

import random


class Payments:
    """If the same key arrives twice, the second request gets the first result and no new payment."""

    def __init__(self, lost_replies=0.0, seed=1):
        self.payments = []  # every payment that was made
        self.by_key = {}
        self.lost_replies = lost_replies  # how often the reply gets lost after the money has moved
        self.random = random.Random(seed)

    def refund(self, order_id, item_id, amount, key=None):
        payment = self.by_key.get(key) if key else None
        if payment is None:
            payment = {"id": f"pay-{len(self.payments) + 1}", "order": order_id, "item": item_id, "amount": amount}
            self.payments.append(payment)
            if key:
                self.by_key[key] = payment
        if self.random.random() < self.lost_replies:  # the reply to a retry can get lost too
            raise TimeoutError("no reply from the payment system")
        return payment

    def paid(self, order_id, item_id):
        return sum(p["amount"] for p in self.payments if (p["order"], p["item"]) == (order_id, item_id))


class SaysDoneButDoesNotPay(Payments):
    """A broken payment system for skill 6. It reports success and moves no money."""

    def refund(self, order_id, item_id, amount, key=None):
        return {"id": "pay-0", "order": order_id, "item": item_id, "amount": amount}


def pay_with_retry(payments, order_id, item_id, amount, trace, key=None, times=3):
    """Try again when the reply gets lost. This is safe only because every try sends the same key."""
    for attempt in range(1, times + 1):
        try:
            with trace.step("payment"):
                return payments.refund(order_id, item_id, amount, key)
        except TimeoutError:
            if attempt == times:
                raise
