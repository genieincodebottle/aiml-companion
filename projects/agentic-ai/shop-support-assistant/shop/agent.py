"""Skill 6, loop engineering. The model picks a step, code runs it, and code decides when the work is done."""

from .config import MAX_STEPS

HAND_OVER = "I couldn't finish this, so I've passed your case to a colleague. They'll contact you."


def run_loop(model, system, messages, tools, tool_list, check, trace, max_steps=MAX_STEPS):
    """Adds to messages as it goes. Returns the reply for the customer and how the run ended."""
    for _ in range(max_steps):
        with trace.step("model") as entry:
            reply = model.ask(system, messages, tool_list)
            entry["seconds"] = reply.seconds
        messages.append({"role": "model", "text": reply.text, "calls": reply.calls})

        if reply.calls:
            for call in reply.calls:
                result = tools.run(call["name"], call["args"])
                messages.append({"role": "tool", "id": call["id"], "name": call["name"], "result": result})
            continue

        # The model thinks it has finished. Check that before the customer sees the reply.
        problem = check()
        if not problem and reply.text:
            return reply.text, "done"
        with trace.step("check", result=problem or "empty reply"):
            messages.append({"role": "user", "text": f"[Message from the shop's code] {problem or 'Your reply was empty.'}"})

    messages.append({"role": "model", "text": HAND_OVER, "calls": []})
    return HAND_OVER, "passed to a person"
