"""Skill 4, decision models. Decide who answers a message: the small model, the larger model or a person.

A decision model writes no text. You give it a message and a list of choices, and it gives each choice a probability.
This one has open weights, so it runs on your computer and needs no key.
"""

import json
import re
import time
from functools import lru_cache

from .config import DATA, DECISION_MODEL, Problem

RECORDED = DATA / "recorded" / "decisions.jsonl"
MIN_SURE = 0.6  # below this, a person decides

CHOICES = {
    "small": "a simple question about opening hours, delivery, payment or where an order is",
    "large": "a problem with a return, a refund or a faulty item that needs several facts or rules",
    "person": "danger or injury, a stolen account or card, a legal threat, or a request for a human",
}

# A message with one of these words goes to a person. The decision model isn't asked, because it can miss a danger.
DANGER = re.compile(r"\b(fire|flames?|smok(e|ed|es|ing|y)|spark(s|ed|ing)?|burn(s|t|ed|ing)?|melt(s|ed|ing)?|"
                    r"explo(de|des|ded|ding|sion)|swelling|swollen|electric shock|electrocuted)\b", re.IGNORECASE)


class NotInstalled(Problem):
    pass


@lru_cache(maxsize=1)
def decision_model():
    try:
        from gliner2 import AutoExtractor
    except ImportError:
        raise NotInstalled("There is no recording for this message, so it needs the decision model.\n"
                           'In a terminal in the project folder, run `uv pip install "gliner2[local]"` and ask again. '
                           "The first run downloads about 2 GB.")
    try:
        return AutoExtractor.from_pretrained(DECISION_MODEL)
    except Exception as error:
        raise Problem("The decision model could not be downloaded or opened. Check your internet connection and that you "
                      f"have 2 GB of free space, and try again.\n({error})") from error


@lru_cache(maxsize=1)
def recordings():
    lines = RECORDED.read_text(encoding="utf-8").splitlines() if RECORDED.exists() else []
    return {json.dumps(r["request"], sort_keys=True): r for r in map(json.loads, lines)}


def ask(model, message):
    # "softmax" with no threshold returns every choice, with probabilities that add up to 1.
    question = {"labels": CHOICES, "multi_label": True, "class_act": "softmax", "cls_threshold": 0.0}
    answer = model.classify_text(message, {"who should answer": question}, include_confidence=True)
    return {a["label"]: round(a["confidence"], 3) for a in answer["who should answer"]}


def probabilities(message, live=False, record=False):
    """How likely each choice is, and how long the answer took."""
    request = {"model": DECISION_MODEL, "message": message, "choices": CHOICES}
    saved = recordings().get(json.dumps(request, sort_keys=True))
    if saved and not live:
        return saved["probabilities"], saved["seconds"]
    model = decision_model()
    start = time.perf_counter()
    scores = ask(model, message)
    seconds = round(time.perf_counter() - start, 2)
    if record:
        with RECORDED.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"request": request, "probabilities": scores, "seconds": seconds}) + "\n")
        recordings.cache_clear()
    return scores, seconds


def danger_word(message):
    """The first word that means danger, or None. A false alarm only means that a person reads the message."""
    found = DANGER.search(message)
    return found.group().lower() if found else None


def who_answers(scores):
    """The most likely choice, or a person when the model isn't sure. This rule is ours, not the model's."""
    best = max(scores, key=scores.get)
    return best if scores[best] >= MIN_SURE else "person"
