"""Sweep the two thresholds and read off what escapes."""
import numpy as np


def simulate(p_good, is_good, accept_above: float, reject_below: float,
             always_review=None) -> dict:
    """Answers the only question that matters, what escapes.

    p_good is the calibrated probability of PASS, is_good the true label, and
    always_review marks the parts the policy sends to a person whatever the
    score. See src/gate.py.

    A threshold is not a modelling decision. It is a trade between reviewer cost
    and escaped defects, so simulating it on held-out data turns an argument
    about risk appetite into a table someone can pick a row from.
    """
    p_good = np.asarray(p_good, dtype="float64")
    is_good = np.asarray(is_good, dtype=bool)
    held = (np.zeros(len(p_good), dtype=bool) if always_review is None
            else np.asarray(always_review, dtype=bool))

    accepted = (p_good >= accept_above) & ~held
    rejected = (p_good <= reject_below) & ~held
    reviewed = ~(accepted | rejected)

    escaped = int((accepted & ~is_good).sum())
    return {
        "accept_above": accept_above,
        "reject_below": reject_below,
        "auto_accept_share": float(accepted.mean()),
        "auto_reject_share": float(rejected.mean()),
        "review_share": float(reviewed.mean()),
        "escaped_errors": escaped,
        "escape_rate": escaped / max(int(accepted.sum()), 1),
        # The mistake in the other direction, a good part thrown away.
        "good_parts_rejected": int((rejected & is_good).sum()),
    }


def sweep(p_good, is_good, accepts=(0.90, 0.95, 0.98, 0.99), reject_below=0.02,
          always_review=None) -> list[dict]:
    return [simulate(p_good, is_good, a, reject_below, always_review) for a in accepts]
