"""The assistant as a web page. Start it with  uv run streamlit run app.py"""

import argparse
import contextlib
import io
import os
import subprocess
import sys

import streamlit as st

import run
from shop.config import LARGE_MODEL, MODEL, ROOT, SMALL_MODEL, load, read_env
from shop.decide import danger_word, probabilities, who_answers
from shop.harness import Assistant
from shop.models import get_model
from shop.payments import Payments

# These replay without a key, as the first message of a new chat on the small model.
EXAMPLES = ["Where is my order 1042?",
            "How long do refunds take?",
            "Do you offer a student discount?",
            "My parcel came today with a big hole in the box and the screen is cracked.",
            run.MISSING_REFUND]
AUTO = "Let the decision model choose"
PASSED_ON = "I've passed this to a colleague. They'll contact you."
NEXT_DAY = "Hi again. Any news on my refund?"

STEP_NAMES = {"1": "Context engineering", "2": "Evaluation", "3": "Model choice", "4": "Decision models",
              "5": "Tools and MCP", "6": "Loop engineering", "7": "Harness engineering",
              "8": "Tracing and reliability", "9": "AI security", "10": "Coding agents"}


def plain(text):
    """Streamlit reads two dollar signs as a formula, so escape them."""
    return text.replace("$", "\\$")


def has_key():
    return any(os.environ.get(k) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"))


def new_chat():
    st.session_state.update(messages=[], turns=[], payments=Payments(), error=None)


def send(text, model_name):
    """One message from the customer, through the harness, to a reply."""
    decided = []
    try:
        with st.spinner("Working. The first time, this also downloads the models that run on your computer."):
            if model_name == AUTO:
                if word := danger_word(text):  # a danger never waits for a model
                    who, chosen_by = "person", "a check in the code"
                    decided = [{"name": "danger check", "result": who, "args": {"word": word}}]
                else:
                    scores, _ = probabilities(text)
                    who, chosen_by = who_answers(scores), "the decision model"
                    decided = [{"name": "decision", "result": who, "args": scores}]
                if who == "person":
                    st.session_state.turns.append({"text": text, "reply": PASSED_ON, "model": chosen_by,
                                                   "steps": decided, "waiting": []})
                    return
                model_name = SMALL_MODEL if who == "small" else LARGE_MODEL
            assistant = Assistant(get_model(model_name), payments=st.session_state.payments)
            assistant.messages = list(st.session_state.messages)  # kept only if the reply arrives
            reply = assistant.reply(text)
    except Exception as error:  # there is no key, or the model service failed
        message = str(error)
        if decided:
            message = f"The decision model chose the {who} model. {message}"
        st.session_state.error = f"No answer to \"{text}\"\n\n{message}"
        return
    st.session_state.messages = assistant.messages
    st.session_state.turns.append({"text": text, "reply": reply, "model": model_name, "steps": decided + assistant.trace.steps,
                                   "waiting": assistant.tools.waiting_for_approval})


def show_steps(steps):
    """What the harness did for one reply: model calls, tools, payments and checks."""
    st.table([{"Step": s["name"], "Result": str(s["result"]),
               "Inputs": ", ".join(f"{k} = {v}" for k, v in s.get("args", {}).items())} for s in steps])


def chat_page(model_name):
    st.title("Shop support assistant")
    st.write("You are Raj, a customer of an online electronics shop.")
    with st.expander("Raj's orders"):
        st.table([{"Order": order_id, "Status": order["status"],
                   "Items": ", ".join(f"{i['name']} ({i['price']} dollars)" for i in order["items"].values())}
                  for order_id, order in load("orders.json").items() if order["customer"] == "raj"])

    turns = st.session_state.turns
    if not turns:
        st.write("Try one of these. They work without a key, on the small model.")
        for question in EXAMPLES:
            if st.button(question):
                send(question, SMALL_MODEL)
                st.rerun()

    for turn in turns:
        st.chat_message("user").write(plain(turn["text"]))
        with st.chat_message("assistant"):
            st.write(plain(turn["reply"]))
            with st.expander(f"What happened inside, with {turn['model']}"):
                show_steps(turn["steps"])
            if turn["waiting"]:
                st.info("A refund is waiting for a person to approve it.")

    if len(turns) == 1 and turns[0]["text"] == run.MISSING_REFUND:
        if st.button("Come back the next day, on the larger model"):
            send(NEXT_DAY, LARGE_MODEL)
            st.rerun()

    if st.session_state.error:
        st.warning(plain(st.session_state.error))
    elif turns:
        st.caption("To try another example, press New chat on the left.")
    if text := st.chat_input("Ask about an order, a return or a refund"):
        st.session_state.error = None
        send(text, model_name)
        st.rerun()


def run_step(number, model_name):
    """Runs the same code as run.py, and returns what it prints."""
    if number == "10":  # this step is a test run, in its own process
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_exchange.py"], cwd=ROOT,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        return done.stdout + done.stderr
    output = io.StringIO()
    args = argparse.Namespace(model=model_name, live=False, record=False, text=None)
    try:
        with contextlib.redirect_stdout(output):
            run.STEPS[number](args)
    except Exception as error:
        output.write(f"\n{error}")
    return output.getvalue()


def steps_page(model_name):
    st.title("The ten steps")
    number = st.selectbox("Step", list(STEP_NAMES), format_func=lambda n: f"{n}. {STEP_NAMES[n]}")
    st.write(run.STEPS[number].__doc__)
    if st.button("Run step", type="primary"):
        with st.spinner("Running. With a free key, a step that asks a real model can take a few minutes."):
            st.code(run_step(number, model_name), language="text", wrap_lines=True)


st.set_page_config(page_title="Shop support assistant")
read_env()
if "turns" not in st.session_state:
    new_chat()

with st.sidebar:
    page = st.radio("Page", ["Chat", "Ten steps"])
    model_name = st.selectbox("Model", list(dict.fromkeys([MODEL, SMALL_MODEL, LARGE_MODEL, AUTO])), accept_new_options=True)
    if has_key():
        st.caption("A key is set, so you can ask your own questions.")
    else:
        st.caption("No key is set. The examples and the ten steps still work.")
    st.button("New chat", on_click=new_chat)
    for payment in st.session_state.payments.payments:
        st.success(f"Paid {payment['amount']} dollars for item {payment['item']} in order {payment['order']}")

if page == "Chat":
    chat_page(model_name)
else:
    steps_page(SMALL_MODEL if model_name == AUTO else model_name)
