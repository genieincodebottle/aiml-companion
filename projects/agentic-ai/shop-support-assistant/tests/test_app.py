"""The web page, run without a browser. It replays recorded answers, so it needs no key."""

import os

from streamlit.testing.v1 import AppTest

import run
from shop import config, decide


def app():
    page = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60)
    return page.run()


def click(page, label):
    return next(b for b in page.button if b.label == label).click().run()


def test_refund_then_next_day():
    page = click(app(), run.MISSING_REFUND)
    assert not page.exception and not page.warning
    assert [s["name"] for s in page.session_state.turns[0]["steps"]].count("request_refund") == 1
    page = click(page, "Come back the next day, on the larger model")
    assert not page.warning and len(page.session_state.turns) == 2
    assert page.session_state.payments.paid("1038", "A17") == 80


def test_a_step_runs():
    page = app()
    page.sidebar.radio[0].set_value("Ten steps").run()
    page = click(page, "Run step")
    assert "Can I return headphones" in page.code[0].value


def test_an_unanswered_question_is_not_lost(monkeypatch):
    monkeypatch.setattr(config, "read_env", lambda: None)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    page = app()
    page.chat_input[0].set_value("Do you deliver on Saturdays?").run()
    assert "Do you deliver on Saturdays?" in page.warning[0].value


def test_a_key_added_later_is_read(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "_from_file", {})
    monkeypatch.setenv("GEMINI_API_KEY", "")
    for text, expected in (("", ""), ("typo", "typo"), ("fixed", "fixed")):
        (tmp_path / ".env").write_text(f"GEMINI_API_KEY={text}\n", encoding="utf-8")
        config.read_env()
        assert os.environ["GEMINI_API_KEY"] == expected


def test_a_failed_reply_still_says_what_was_decided(monkeypatch):
    monkeypatch.setattr(config, "read_env", lambda: None)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    page = app()
    page.sidebar.selectbox[0].set_value("Let the decision model choose").run()
    page.chat_input[0].set_value("How long does standard delivery take?").run()
    assert "chose the small model" in page.warning[0].value


def test_the_decision_model_sends_a_legal_threat_to_a_person():
    page = app()
    page.sidebar.selectbox[0].set_value("Let the decision model choose").run()
    page.chat_input[0].set_value("My lawyer will contact you about this tomorrow.").run()
    turn = page.session_state.turns[0]
    assert turn["steps"][0]["name"] == "decision" and "colleague" in turn["reply"]


def test_a_danger_goes_to_a_person_without_asking_the_model(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("the decision model was asked")
    monkeypatch.setattr(decide, "probabilities", never)
    page = app()
    page.sidebar.selectbox[0].set_value("Let the decision model choose").run()
    page.chat_input[0].set_value("There is smoke coming out of my new charger!").run()
    turn = page.session_state.turns[0]
    assert not page.warning and "colleague" in turn["reply"]
    assert [s["name"] for s in turn["steps"]] == ["danger check"]


def test_every_example_question_works_without_a_key(monkeypatch):
    monkeypatch.setattr(config, "read_env", lambda: None)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    examples = [b.label for b in app().main.button]
    assert "Do you offer a student discount?" in examples
    for question in examples:
        page = click(app(), question)
        assert not page.warning and len(page.session_state.turns) == 1, question
