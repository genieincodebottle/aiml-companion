"""Skill 3, model choice. Every model is used through the same ask() method, so you can swap them.

Messages are plain dictionaries, in one of three forms.
  {"role": "user", "text": ...}
  {"role": "model", "text": ..., "calls": [{"id": ..., "name": ..., "args": {...}}]}
  {"role": "tool", "id": ..., "name": ..., "result": ...}
"""

import base64
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field

from .config import DATA, MODEL, Problem


@dataclass
class Reply:
    text: str = ""
    calls: list = field(default_factory=list)  # the tools the model asks to use
    seconds: float = 0.0


class Gemini:
    def __init__(self, name):
        from google import genai
        self.name = name
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=key, http_options={"api_version": "v1beta", "timeout": 60_000})

    def ask(self, system, messages, tools=()):
        from google.genai import types
        contents = []
        for m in messages:
            if m["role"] == "tool":
                part = types.Part(function_response=types.FunctionResponse(
                    id=m["id"], name=m["name"], response={"result": m["result"]}))
                # Results of tools that were asked for together go back together.
                if contents and contents[-1].parts[-1].function_response:
                    contents[-1].parts.append(part)
                    continue
                contents.append(types.Content(role="user", parts=[part]))
                continue
            parts = [types.Part(text=m["text"])] if m["text"] else []
            for c in m.get("calls", []):
                # Gemini wants its own signature back with each tool call it made.
                signature = base64.b64decode(c["signature"]) if c.get("signature") else None
                parts.append(types.Part(thought_signature=signature or b"skip_thought_signature_validator",
                                        function_call=types.FunctionCall(id=c["id"], name=c["name"], args=c["args"])))
            contents.append(types.Content(role=m["role"], parts=parts))
        config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=4096)
        if tools:
            config.tools = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"]) for t in tools])]
        out = self.client.models.generate_content(model=self.name, contents=contents, config=config)
        reply = Reply()
        for i, part in enumerate(out.candidates[0].content.parts or []):
            if part.function_call:
                call = {"id": part.function_call.id or f"call-{len(messages)}-{i}",
                        "name": part.function_call.name, "args": dict(part.function_call.args or {})}
                if part.thought_signature:
                    call["signature"] = base64.b64encode(part.thought_signature).decode()
                reply.calls.append(call)
            elif part.text and not part.thought:
                reply.text += part.text
        return reply


class Claude:
    def __init__(self, name):
        import anthropic
        self.name = name
        self.client = anthropic.Anthropic(timeout=60)

    def ask(self, system, messages, tools=()):
        out = self.client.messages.create(
            model=self.name, max_tokens=4096, system=system, messages=self.convert(messages),
            tools=[{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools])
        return Reply(text="".join(b.text for b in out.content if b.type == "text"),
                     calls=[{"id": b.id, "name": b.name, "args": b.input} for b in out.content if b.type == "tool_use"])

    @staticmethod
    def convert(messages):
        converted = []
        for m in messages:
            if m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["id"], "content": m["result"]}
                if converted[-1]["role"] == "user":
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
            else:
                blocks = [{"type": "text", "text": m["text"]}] if m["text"] else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]}
                           for c in m.get("calls", [])]
                converted.append({"role": "assistant" if m["role"] == "model" else "user", "content": blocks})
        return converted


class Script:
    """Not a model. It returns replies you write yourself, which is useful in tests."""

    def __init__(self, replies):
        self.name = "script"
        self.replies = replies  # a list, or a function that gets the messages

    def ask(self, system, messages, tools=()):
        return self.replies(messages) if callable(self.replies) else self.replies.pop(0)


class ModelError(Problem):
    pass


class NoKey(ModelError):
    pass


def explain(error, name):
    """A plain message for the problems that people run into most, or None."""
    text, code = str(error), getattr(error, "code", None) or getattr(error, "status_code", None)
    if "API_KEY_INVALID" in text or code in (401, 403):
        return "The model service did not accept your key. Check the key in your .env file."
    if code == 404:
        return f"The model service has no model called {name}. Check the name."
    if code == 429:
        return (f"Your key has no requests left for {name}. A free key allows only a few each minute, and a fixed number "
                "each day.\nWait a while, or try another model. Google AI Studio shows your limits.")
    if code in (500, 503, 529):
        return "The model service is busy. Try again in a few minutes."
    if type(error).__name__ in ("ConnectError", "ConnectTimeout", "ReadTimeout", "APIConnectionError", "APITimeoutError"):
        return "The model service can't be reached. Check your internet connection."
    return None


class Recorded:
    """Answers from a recording when it has one, and asks the real model when it doesn't.

    The recordings hold real replies and how long each one took. They let you run every step without a key.
    """

    def __init__(self, name, live=False, record=False):
        self.name, self.live, self.record = name, live, record
        self.file = DATA / "recorded" / f"{name}.jsonl"
        self.replies, self.model, self.lock = {}, None, threading.Lock()
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                saved = json.loads(line)
                self.replies[saved["request"]] = saved

    @staticmethod
    def fingerprint(system, messages, tools):
        """The same request always gets the same fingerprint. Change one word in a prompt and it changes."""
        clean = [{**m, "calls": [{k: v for k, v in c.items() if k != "signature"} for c in m["calls"]]}
                 if m.get("calls") else m for m in messages]
        text = json.dumps([system, clean, list(tools)], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:20]

    def ask(self, system, messages, tools=()):
        request = self.fingerprint(system, messages, tools)
        saved = self.replies.get(request)
        if saved and not self.live:
            return Reply(saved["text"], saved["calls"], saved["seconds"])
        with self.lock:
            self.model = self.model or connect(self.name)
        start = time.perf_counter()
        try:
            reply = retry(lambda: self.model.ask(system, messages, tools))
        except Exception as error:
            if message := explain(error, self.name):
                raise ModelError(message) from error
            raise
        reply.seconds = round(time.perf_counter() - start, 2)
        if self.record:
            saved = {"request": request, "text": reply.text, "calls": reply.calls, "seconds": reply.seconds}
            with self.lock, self.file.open("a", encoding="utf-8", newline="\n") as f:
                self.replies[request] = saved
                f.write(json.dumps(saved) + "\n")
        return reply


def retry(call, times=3, times_at_limit=8):
    """Try again when the service is busy, or when a free key has used up its requests for this minute."""
    for attempt in range(1, times_at_limit + 1):
        try:
            return call()
        except Exception as error:
            code = getattr(error, "code", None) or getattr(error, "status_code", None)
            at_limit = code == 429 and "PerDay" not in str(error)  # waiting doesn't help with a daily limit
            if not (at_limit or code in (500, 503, 529) and attempt < times) or attempt == times_at_limit:
                raise
            wait = 4 * attempt
            if at_limit:
                asked = re.search(r"retryDelay\W+(\d+)", str(error))  # Gemini says how long to wait
                wait = min(int(asked.group(1)) + 1, 60) if asked else 15
                print(f"Your key's limit for this minute is used up. Trying again in {wait} seconds.", file=sys.stderr)
            time.sleep(wait)


def connect(name):
    keys = ["ANTHROPIC_API_KEY"] if name.startswith("claude-") else ["GEMINI_API_KEY", "GOOGLE_API_KEY"]
    if not any(os.environ.get(k) for k in keys):
        raise NoKey(f"There is no recording for this request, so it needs a real model.\n"
                    f"Copy .env.example to .env, put your key after {keys[0]}= and save the file.")
    return Claude(name) if name.startswith("claude-") else Gemini(name)


def get_model(name=None, live=False, record=False):
    return Recorded(name or MODEL, live, record)
