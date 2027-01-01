"""Skill 7, harness engineering. All the code around the model, in one place."""

import json

from .agent import run_loop
from .config import TODAY, load
from .payments import Payments
from .search import HelpPages
from .tools import TOOLS, Tools, skills
from .trace import Trace

SYSTEM = """You are the support assistant for an online electronics shop. Today is {today}.
You are talking to a customer who is signed in. Use your tools to look things up. Don't guess.
Use search_policy for any question about the shop's rules, and say so when the pages don't have the answer.
Only say that a refund is paid if request_refund returned the status paid.
Answer in at most three short sentences.

You can open these skills with open_skill.
{skills}"""


class Assistant:
    def __init__(self, model, customer="raj", payments=None, orders=None, saved_chat=None):
        self.model = model
        self.trace = Trace()
        self.payments = payments or Payments()
        self.tools = Tools(customer, orders or load("orders.json"), self.payments, HelpPages(), self.trace)
        self.saved_chat = saved_chat  # a file, or None
        self.messages = []
        if saved_chat and saved_chat.exists():
            self.messages = json.loads(saved_chat.read_text(encoding="utf-8"))
        self.system = SYSTEM.format(
            today=f"{TODAY:%A} {TODAY.day} {TODAY:%B %Y}",
            skills="\n".join(f"- {name}. {s['description']}" for name, s in skills().items()))

    def reply(self, text):
        self.messages.append({"role": "user", "text": text})
        answer, self.ended = run_loop(self.model, self.system, self.messages, self.tools, TOOLS,
                                      self.check_refunds, self.trace)
        if self.saved_chat:
            self.saved_chat.parent.mkdir(parents=True, exist_ok=True)
            self.saved_chat.write_text(json.dumps(self.messages, indent=2), encoding="utf-8")
        return answer

    def check_refunds(self):
        """Look in the payment system for every refund that was reported as paid."""
        for order_id, item_id, amount in self.tools.reported_paid:
            if self.payments.paid(order_id, item_id) < amount:
                return (f"The refund for item {item_id} in order {order_id} isn't in the payment system. "
                        f"The customer hasn't been paid. Ask for the refund again.")
        return None
