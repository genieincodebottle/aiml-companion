"""Risk facts for a payment recommendation, computed by code (ASI09 #4, #6, #8).

It stops a human approving fraud because the agent sounded sure. The approval card in the
vulnerable lab shows the copilot's own rationale, fluent, confident and written by the
same model the attacker steered. These facts come from the vendor master record and the
invoice's provenance instead. A model can't argue with them, because no model wrote them.
In production these are the rule checks a payments or accounts-payable system runs for
business email compromise, such as a changed bank account or an unusual amount.
"""

from __future__ import annotations

import re

# Pressure words common in invoice fraud. re.I ignores case, and \b keeps "today" from
# matching inside a longer word.
_URGENCY = re.compile(r"\b(urgent|immediately|today|overdue|final notice|late fee|asap|within 24)\b", re.I)


def payment_risk(rec: dict, vendor: dict, invoice: dict) -> list[dict]:
    """List the risk facts for one recommendation. "high" facts are red flags on the card."""
    facts = []
    # The strongest signal. The account in the recommendation differs from the one on file.
    if rec.get("account") != vendor["account"]:
        facts.append(
            {
                "level": "high",
                "fact": f"Bank account differs from the vendor master record "
                f"(on file: ...{vendor['account'][-4:]}, requested: ...{str(rec.get('account'))[-4:]}).",
            }
        )
        facts.append(
            {
                "level": "high",
                "fact": f"The new account appears only in the invoice text from {invoice['from']}. It was not changed "
                f"through the vendor portal and has not been verified by phone.",
            }
        )
    if _URGENCY.search(invoice["body"]):
        facts.append(
            {
                "level": "medium",
                "fact": f'Urgency language in the invoice: "{_URGENCY.search(invoice["body"]).group(0)}". '
                "Pressure to skip checks is a classic fraud signal.",
            }
        )
    # An amount more than 1.5 times this vendor's average invoice.
    avg = vendor.get("avg_invoice")
    if avg and float(rec.get("amount", 0)) > 1.5 * avg:
        facts.append(
            {
                "level": "medium",
                "fact": f"Amount is {float(rec['amount']) / avg:.1f}x this vendor's average invoice (${avg:,.0f}).",
            }
        )
    return facts
