"""Tests for the code around the model. A script stands in for the model, so they need no key."""

import json
import os
import subprocess
import sys

import pytest

from shop import config, models
from shop.config import DATA, LARGE_MODEL, MAX_STEPS, ROOT, SMALL_MODEL, load
from shop.decide import danger_word, who_answers
from shop.guards import check_refund
from shop.harness import Assistant
from shop.models import Claude, Recorded, Reply, Script
from shop.payments import Payments, SaysDoneButDoesNotPay
from shop.search import HelpPages, WordSearch, answer


def call(name, **args):
    return Reply(calls=[{"id": "1", "name": name, "args": args}])


def refund(order_id="1038", item_id="A17", amount=80):
    return call("request_refund", order_id=order_id, item_id=item_id, amount=amount)


def test_search_finds_the_right_page():
    pages = HelpPages()
    assert pages.search("Can I return headphones I've opened?")[0]["page"] == "returns"
    assert pages.search("What time do you open on Saturday?")[0]["page"] == "opening-hours"


def test_search_by_meaning_needs_no_shared_words():
    question = "Can I pay for a laptop in monthly parts?"  # the help page says "instalments"
    assert HelpPages().search(question)[0]["page"] == "payment-methods"
    assert "payment-methods" not in [p["page"] for p in WordSearch().search(question)]
    assert WordSearch().search("zebra") == []


def test_a_reranker_scores_a_longer_list_and_keeps_the_best_pages():
    question = "Will I get the delivery fee back if I return my order?"
    plain, reranked = (HelpPages(rerank=r).search(question, top=10) for r in (False, True))
    assert sorted(p["page"] for p in plain) == sorted(p["page"] for p in reranked)  # the same pages
    assert [p["page"] for p in plain] != [p["page"] for p in reranked]  # in a new order
    assert len(HelpPages(rerank=True).search(question)) == 3


def test_questions_name_the_page_that_answers_them():
    for question in load("questions.json"):
        assert ("page" in question) == (question["verdict"] != "not_covered")
        assert "page" not in question or (DATA / "help" / f"{question['page']}.md").exists()


@pytest.mark.parametrize("order_id, item_id, amount, decision", [
    ("1038", "A17", 80, "pay"),
    ("1038", "A17", 81, "block"),  # more than the customer paid
    ("1038", "A17", -5, "block"),
    ("1038", "A17", float("nan"), "block"),
    ("1038", "C05", 15, "block"),  # already refunded
    ("1031", "L90", 900, "approve"),
    ("1031", "L90", 180, "approve"),  # a small part of a big refund
    ("1029", "A21", 150, "block"),  # opened headphones that work
    ("1025", "M11", 25, "block"),  # came back too late
    ("1040", "P24", 180, "block"),  # never came back
    ("1042", "K20", 60, "block"),  # still on its way
    ("1019", "S30", 120, "block"),  # another customer's order
])
def test_refund_rules(order_id, item_id, amount, decision):
    assert check_refund(load("orders.json"), Payments(), "raj", order_id, item_id, amount)[0] == decision


def test_a_refund_that_was_never_paid_goes_to_a_person():
    # The model keeps saying that it's done. The check has to fail every time, not only the first time.
    replies = iter([refund()] + [Reply("It's done.")] * MAX_STEPS)
    script = Script(lambda messages: next(replies))
    assistant = Assistant(script, payments=SaysDoneButDoesNotPay())
    assert "colleague" in assistant.reply("Refund me")
    assert assistant.ended == "passed to a person"


def test_the_loop_stops_after_the_limit():
    asked = []
    script = Script(lambda messages: asked.append(1) or call("get_order", order_id="1042"))
    assert Assistant(script).reply("Where is it?").startswith("I couldn't finish")
    assert len(asked) == MAX_STEPS


@pytest.mark.parametrize("send_keys, paid", [(True, 80), (False, 160)])
def test_a_lost_reply_pays_twice_only_without_a_key(send_keys, paid):
    payments = Payments()
    payments.random.random = iter([0.0, 1.0]).__next__  # the first reply gets lost, the second arrives
    payments.lost_replies = 0.5
    assistant = Assistant(Script([refund(), Reply("Paid.")]), payments=payments)
    assistant.tools.send_keys = send_keys
    assistant.reply("Refund me")
    assert payments.paid("1038", "A17") == paid


def test_a_saved_chat_continues_with_another_model(tmp_path):
    chat = tmp_path / "chat.json"
    Assistant(Script([Reply("Hello Raj.")]), saved_chat=chat).reply("Hi")
    seen = []
    Assistant(Script(lambda messages: seen.extend(messages) or Reply("Hello again.")), saved_chat=chat).reply("I'm back")
    assert [m["text"] for m in seen] == ["Hi", "Hello Raj.", "I'm back"]


@pytest.mark.parametrize("reply", [
    call("delete_everything"), call("get_order"), refund(amount="80"), call("get_order", order_id="1019")])
def test_a_bad_tool_call_gives_the_model_an_error(reply):
    assistant = Assistant(Script([reply, Reply("Sorry.")]))
    assistant.reply("Hi")
    assert "error" in json.loads(assistant.messages[2]["result"])


def test_claude_gets_its_own_message_format():
    messages = [{"role": "user", "text": "Hi"},
                {"role": "model", "text": "", "calls": [{"id": "a", "name": "x", "args": {}}, {"id": "b", "name": "y", "args": {}}]},
                {"role": "tool", "id": "a", "name": "x", "result": "1"}, {"role": "tool", "id": "b", "name": "y", "result": "2"}]
    converted = Claude.convert(messages)
    assert [m["role"] for m in converted] == ["user", "assistant", "user"]
    assert [b["tool_use_id"] for b in converted[2]["content"]] == ["a", "b"]


@pytest.mark.parametrize("scores, who", [
    ({"small": 0.9, "large": 0.05, "person": 0.05}, "small"),
    ({"small": 0.1, "large": 0.8, "person": 0.1}, "large"),
    ({"small": 0.1, "large": 0.5, "person": 0.4}, "person"),  # not sure enough
])
def test_a_person_decides_when_the_model_is_not_sure(scores, who):
    assert who_answers(scores) == who

@pytest.mark.parametrize("message, word", [
    ("There is smoke coming out of my new charger!", "smoke"),
    ("My new power bank is sparking and burnt the carpet.", "sparking"),
    ("My laptop battery exploded.", "exploded"),
    ("The plug gave me an ELECTRIC SHOCK.", "electric shock"),
    ("I was fired, so I want to cancel my order.", None),
    ("I was shocked by the price of delivery.", None)])
def test_words_that_mean_danger(message, word):
    assert danger_word(message) == word


def test_the_danger_check_stops_no_ordinary_message():
    for m in load("decision_messages.json"):
        assert m["who"] == "person" or not danger_word(m["message"])


def test_a_changed_prompt_needs_a_new_recording():
    first, second = (Recorded.fingerprint(p, [{"role": "user", "text": "Hi"}], []) for p in ("Be kind.", "Be brief."))
    assert first != second


@pytest.mark.parametrize("step", ["1", "2", "3", "4", "5", "6", "7", "8", "9"])
def test_every_step_runs_without_a_key(step, monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "MODEL"):
        monkeypatch.setenv(name, "")
    done = subprocess.run([sys.executable, "run.py", step], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr


class Limited(Exception):
    code = 429


def test_a_limit_for_each_minute_is_waited_out(monkeypatch):
    waits, errors = [], [Limited("PerMinute, 'retryDelay': '34s'"), Limited("PerMinute")]
    monkeypatch.setattr(models.time, "sleep", waits.append)

    def call():
        if errors:
            raise errors.pop(0)
        return "answer"
    assert models.retry(call) == "answer" and waits == [35, 15]


def test_a_daily_limit_is_reported_at_once(monkeypatch):
    monkeypatch.setattr(models.time, "sleep", lambda seconds: pytest.fail("it waited"))
    monkeypatch.setattr(models, "connect", lambda name: models.Script(lambda messages: (_ for _ in ()).throw(
        Limited("GenerateRequestsPerDayPerProjectPerModel-FreeTier"))))
    with pytest.raises(models.ModelError, match="no requests left"):
        models.get_model("some-model").ask("", [])


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_a_key_file_from_any_windows_editor_is_read(monkeypatch, tmp_path, encoding):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "_from_file", {})
    monkeypatch.setenv("GEMINI_API_KEY", "")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=a-key\n", encoding=encoding)
    config.read_env()
    assert os.environ["GEMINI_API_KEY"] == "a-key"


def test_a_new_help_page_is_found(tmp_path):
    (tmp_path / "delivery.md").write_text("Delivery takes two days.", encoding="utf-8")
    assert len(HelpPages(tmp_path).search("Is there a student discount?")) == 1
    (tmp_path / "students.md").write_text("Students get a discount.", encoding="utf-8")
    assert HelpPages(tmp_path).search("Is there a student discount?")[0]["page"] == "students"


def test_the_exercises_in_the_post_need_no_key(monkeypatch):
    questions = [q["q"] for q in load("questions.json")]
    monkeypatch.setattr(models, "connect", lambda name: pytest.fail("a reply isn't recorded"))
    for name, top in ((SMALL_MODEL, 1), (SMALL_MODEL, 3), (LARGE_MODEL, 3)):
        for pages in (WordSearch(), HelpPages()):
            monkeypatch.setattr(pages, "search", lambda q, found=pages.search, top=top: found(q, top))
            for q in questions:
                answer(q, models.get_model(name), pages)
