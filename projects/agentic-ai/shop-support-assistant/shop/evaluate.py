"""Skill 2, evaluation. Ask every question, compare with the right answer, print the score."""

from concurrent.futures import ThreadPoolExecutor

from .config import load
from .search import answer


def is_right(result, expected):
    if result["verdict"] != expected["verdict"]:
        return False
    # For questions such as "how long does it take", the reply must contain the right number.
    return expected.get("must_say", "") in result["reply"]


def evaluate(model, pages):
    questions = load("questions.json")
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda q: answer(q["q"], model, pages), questions))
    rows = [{"question": q["q"], "expected": q["verdict"], "right": is_right(r, q), **r}
            for q, r in zip(questions, results)]
    return {"right": sum(r["right"] for r in rows), "total": len(rows),
            "seconds": sum(r["seconds"] for r in rows) / len(rows), "rows": rows}


def compare(before, after):
    """The questions that changed. A total alone hides an answer that got worse."""
    pairs = list(zip(before["rows"], after["rows"]))
    return {"fixed": [b["question"] for b, a in pairs if a["right"] and not b["right"]],
            "broken": [b["question"] for b, a in pairs if b["right"] and not a["right"]]}
