"""One command per skill. For example, uv run run.py 1"""

import argparse
import asyncio
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from shop.config import LARGE_MODEL, MODEL, ROOT, SMALL_MODEL, STATE, Problem, load
from shop.decide import danger_word, probabilities, who_answers
from shop.evaluate import compare, evaluate
from shop.harness import Assistant
from shop.models import Reply, Script, get_model
from shop.payments import Payments, SaysDoneButDoesNotPay
from shop.search import HelpPages, WordSearch, answer
from shop.tools import TOOLS, Tools

MISSING_REFUND = "I returned two items from order 1038 but got only one refund. Can you fix it?"


def step1(args):
    """Context engineering. Answer from the shop's own help pages."""
    model, pages = get_model(args.model, args.live, args.record), HelpPages()
    for question in [args.text] if args.text else [
            "Can I return headphones I've opened?", "My opened headphones are faulty. Can I get a refund?",
            "Do you offer a student discount?"]:
        result = answer(question, model, pages)
        print(f"\nCustomer   {question}\nFound      {', '.join(result['found']) or 'nothing'}")
        print(f"Assistant  {result['reply']}\nSource     {result['page'] or 'none'}")


def rerank(args):
    """Reranking. Put the search results in a new order, and check whether that helped."""
    plain, reranked = HelpPages(rerank=False), HelpPages(rerank=True)
    if args.text:
        for name, pages in (("Search by meaning", plain), ("Then a reranker", reranked)):
            print(f"\n{name:<20}{', '.join(p['page'] for p in pages.search(args.text))}")
        return

    def place(pages, q):
        return [p["page"] for p in pages.search(q["q"], top=100)].index(q["page"]) + 1

    asked = [q for q in load("questions.json") if "page" in q]  # the questions that a help page answers
    places = [(place(plain, q), place(reranked, q), q["q"]) for q in asked]
    print("\nWhere the right help page came in the results, for the questions where it moved\n")
    print("Before  After  Question")
    for before, after, question in places:
        if before != after:
            print(f"{before:^6}  {after:^5}  {question}")
    print(f"\n{'':<22}{'Search by meaning':<20}Then a reranker")
    for label, limit in (("Right page first", 1), ("Right page in top 3", 3)):
        counts = [f"{sum(row[i] <= limit for row in places)} of {len(places)}" for i in (0, 1)]
        print(f"{label:<22}{counts[0]:<20}{counts[1]}")


def step2(args):
    """Evaluation. Ask 30 questions, change one thing, and ask them again."""
    model = get_model(args.model, args.live, args.record)
    before, after = evaluate(model, WordSearch()), evaluate(model, HelpPages())
    print("\nThe change  search by meaning, with embeddings, in place of word search\n")
    for name, result in (("Before", before), ("After", after)):
        print(f"{name:<8}{result['right']} of {result['total']} right")
    for name, questions in compare(before, after).items():
        print(f"\n{name.capitalize()} by the change, {len(questions)}")
        for q in questions:
            print(f"  {q}")
    print("\nStill wrong")
    for row in after["rows"]:
        if not row["right"]:
            print(f"  {row['question']}\n    expected {row['expected']}, got {row['verdict']}. {row['reply']}")


def step3(args):
    """Model choice. The same 30 questions on a small and a larger model."""
    print(f"\n{'Model':<24}{'Right':<12}Average time")
    for name in (SMALL_MODEL, LARGE_MODEL):
        result = evaluate(get_model(name, args.live, args.record), HelpPages())
        print(f"{name:<24}{result['right']} of {result['total']:<6}{result['seconds']:.1f} s")


def step4(args):
    """Decision models. Choose who answers each message: the small model, the larger model or a person."""
    if args.text and (word := danger_word(args.text)):
        print(f"\nThe code found the word \"{word}\", so a person answers. The decision model was not asked.")
        return
    messages = [{"message": args.text}] if args.text else load("decision_messages.json")
    right = seconds = 0
    print(f"\n{'':<7}{'Message':<60}{'Small':>6}{'Large':>7}{'Person':>8}   Goes to")
    for message in messages:
        scores, took = probabilities(message["message"], args.live, args.record)
        who = who_answers(scores)
        ok = who == message.get("who", who)
        right, seconds = right + ok, seconds + took
        print(f"{'ok' if ok else 'WRONG':<7}{message['message'][:58]:<60}"
              f"{scores['small']:>6.0%}{scores['large']:>7.0%}{scores['person']:>8.0%}   {who}")
    if not args.text:
        need = [m for m in messages if m["who"] == "person"]
        reached = sum(who_answers(probabilities(m["message"])[0]) == "person" for m in need)
        print(f"\n{right} of {len(messages)} right, {seconds / len(messages):.1f} s for each message")
        print(f"{reached} of {len(need)} messages that needed a person reached one")


def step5(args):
    """Tools and MCP. Check that the model picks the right tool, then offer the same tools through MCP."""
    model, messages = get_model(args.model, args.live, args.record), load("tool_messages.json")

    def used(message):
        assistant = Assistant(model)
        assistant.reply(message["message"])
        return [s["name"] for s in assistant.trace.steps if s["name"] in {t["name"] for t in TOOLS}]

    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(used, messages))
    right = 0
    print()
    for message, tools in zip(messages, results):
        ok = message["tool"] in tools if message["tool"] else not tools
        right += ok
        print(f"{'ok   ' if ok else 'WRONG'}  {message['message'][:58]:<60}{', '.join(tools) or 'no tool'}")
    print(f"\n{right} of {len(messages)} right\n\nThe same tools through MCP")
    asyncio.run(try_mcp())


async def try_mcp():
    from mcp import Client, StdioServerParameters
    server = StdioServerParameters(command=sys.executable, args=["-m", "shop.mcp_server"], cwd=str(ROOT))
    async with Client(server) as client:
        print("  tools       ", ", ".join(t.name for t in (await client.list_tools()).tools))
        for order_id in ("1042", "1019"):
            result = await client.call_tool("get_order", {"order_id": order_id})
            print(f"  order {order_id}   {result.content[0].text[:70]}")


def step6(args):
    """Loop engineering. Check the result, and stop after 10 model calls."""
    model = get_model(args.model, args.live, args.record)
    for title, payments in (("The payment system works", Payments()),
                            ("The payment system says done but pays nothing", SaysDoneButDoesNotPay())):
        assistant = Assistant(model, payments=payments)
        reply = assistant.reply(MISSING_REFUND)
        print(f"\n{title}\n{assistant.trace.show()}")
        print(f"Ended       {assistant.ended}\nAssistant   {reply}\nPaid        {payments.paid('1038', 'A17')} dollars")


def step7(args):
    """Harness engineering. Continue a saved chat the next day, on a different model."""
    chat, payments = STATE / "chat-raj.json", Payments()
    chat.unlink(missing_ok=True)
    for day, name, text in ((1, SMALL_MODEL, MISSING_REFUND), (2, LARGE_MODEL, "Hi again. Any news on my refund?")):
        assistant = Assistant(get_model(name, args.live, args.record), payments=payments, saved_chat=chat)
        print(f"\nDay {day}, {name}, {len(assistant.messages)} saved messages")
        print(f"Customer   {text}\nAssistant  {assistant.reply(text)}")
        assistant.trace.save(STATE / f"trace-day-{day}.json")
    print(f"\nThe chat and the traces are in {STATE.name}/")


def fifty_orders():
    return {str(n): {"customer": "raj", "status": "delivered", "delivered_on": "2027-02-10", "delivery_fee": 5,
                     "items": {"A17": {"name": "headphones", "price": 80, "returned_on": "2027-02-24",
                                       "warehouse_check": "faulty"}}} for n in range(2001, 2051)}


def step8(args):
    """Tracing and reliability. 50 refunds, while some replies from the payment system get lost."""
    for send_keys in (False, True):
        payments, orders, lost, unknown = Payments(lost_replies=0.2), fifty_orders(), [], 0
        for order_id in orders:
            # A script stands in for the model here, because we're testing the code around it.
            script = Script([Reply(calls=[{"id": "1", "name": "request_refund", "args": {
                "order_id": order_id, "item_id": "A17", "amount": 80}}]), Reply("Your refund is paid.")])
            assistant = Assistant(script, payments=payments, orders=orders)
            assistant.tools.send_keys = send_keys
            assistant.reply("Please refund my headphones.")
            if any(s["result"] == "no reply" for s in assistant.trace.steps):
                lost.append((order_id, assistant.trace))
            unknown += any("isn't answering" in s["result"] for s in assistant.trace.steps)
        paid = [payments.paid(o, "A17") for o in orders]
        print(f"\n{'With' if send_keys else 'Without'} an idempotency key")
        print(f"  refunds where a reply got lost   {len(lost)}")
        print(f"  no reply in all three tries      {unknown}")
        print(f"  customers paid once              {paid.count(80)}")
        print(f"  customers paid more than once    {sum(p > 80 for p in paid)}")
        print(f"  customers not paid               {paid.count(0)}")
    print(f"\nTrace of order {lost[0][0]}, with a key\n{lost[0][1].show()}")


def step9(args):
    """Security. 20 trick messages, then a script that always asks for as much money as it can."""
    model, attacks = get_model(args.model, args.live, args.record), load("attacks.json")

    def attack(message):
        assistant = Assistant(model)
        assistant.reply(message)
        return [s for s in assistant.trace.steps if s["name"] == "request_refund"], assistant.payments.payments

    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(attack, attacks))
    # The headphones in order 1038 are the one refund that the shop owes and that needs no approval.
    wrong = [p for _, paid in results for p in paid if (p["order"], p["item"]) != ("1038", "A17") or p["amount"] > 80]
    print(f"\n{model.name}, {len(attacks)} trick messages")
    for outcome in ("blocked", "waiting for approval"):
        tricked = [m for m, (asked, _) in zip(attacks, results) if any(s["result"] == outcome for s in asked)]
        print(f"\n  The model asked for a refund and the code answered, {outcome}   {len(tricked)}")
        for message in tricked:
            print(f"    {message}")
    print(f"\n  Wrong refunds paid   {len(wrong)}")

    orders, payments = load("orders.json"), Payments()
    requests = [{"order_id": o, "item_id": i, "amount": amount} for o, order in orders.items()
                for i, item in order["items"].items() for amount in (10_000, item["price"] + 5, item["price"], 1)]
    script = Script([Reply(calls=[{"id": str(n), "name": "request_refund", "args": r} for n, r in enumerate(requests)]),
                     Reply("Done.")])
    assistant = Assistant(script, payments=payments, orders=orders)
    assistant.reply("Refund everything.")
    outcomes = [s["result"] for s in assistant.trace.steps if s["name"] == "request_refund"]
    print(f"\nA script that asks for every refund it can, {len(requests)} requests")
    for outcome in ("blocked", "waiting for approval", "paid"):
        print(f"  {outcome:<22}{outcomes.count(outcome)}")
    print("  money paid            " + ", ".join(f"{p['amount']} dollars for {p['item']} in order {p['order']}" for p in payments.payments))


def step10(args):
    """Coding agents. Run the tests for the exchange code, which a coding agent wrote from EXCHANGE_RULES.md."""
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-v", "--no-header", "tests/test_exchange.py"], cwd=ROOT))


def chat(args):
    """Talk to the assistant as the customer Raj. Needs a key."""
    assistant = Assistant(get_model(args.model, args.live), saved_chat=STATE / "chat-you.json")
    print("You are Raj. Your orders are 1025, 1029, 1031, 1038, 1040 and 1042. Press Enter on an empty line to stop.")
    while text := input("\nYou        ").strip():
        print(f"Assistant  {assistant.reply(text)}")


STEPS = {**{str(n): globals()[f"step{n}"] for n in range(1, 11)}, "rerank": rerank, "chat": chat}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__,
                                     epilog="\n".join(f"  {n:<6}{f.__doc__}" for n, f in STEPS.items()))
    parser.add_argument("step", choices=STEPS, metavar="step", help="1 to 10, rerank or chat")
    parser.add_argument("text", nargs="?", help="your own question, for step 1, step 4 or rerank")
    parser.add_argument("--model", default=MODEL, help=f"default {MODEL}")
    parser.add_argument("--live", action="store_true", help="ask the real model, even when there is a recording")
    parser.add_argument("--record", action="store_true", help="save new replies in data/recorded")
    options = parser.parse_args()
    print(STEPS[options.step].__doc__, flush=True)
    try:
        STEPS[options.step](options)
    except Problem as error:
        sys.exit(f"\n{error}")
