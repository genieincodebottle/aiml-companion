"""The model seam and the agent loop, the centre of every run.

This file holds two things. The first is a small interface that hides which model is
answering. The second is `run_agent`, the loop that turns a model into an agent. In a
production agent this is the tool-calling loop that frameworks such as the OpenAI Agents
SDK or LangGraph run for you. Here it's about 40 lines with no framework, so you can read
every step.

Two models sit behind the same interface.

  - `GeminiModel` is the real thing, Google Gemini with native function calling.
  - `ScriptedModel` is a deterministic stand-in that plays a model the attack has FULLY
    fooled. It always takes the bait, on purpose. A defence that only works when the
    model resists isn't a defence. When the scripted model is stopped, a control
    stopped it, and the model's judgement played no part.

Request flow, steps 4 to 10 of the 12 numbered across main.py, runner.py and labs/base.py.
The model proposes tool calls, each call passes the policy enforcement point (`gate`),
the tool runs against the simulated world, and the result goes back to the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Protocol

from .world import World


class ModelError(RuntimeError):
    """The live model call failed (network, quota, invalid key)."""


class ToolError(Exception):
    """A tool refused its input. The message goes back to the model as the result."""


@dataclass
class ToolSpec:
    """One tool the agent may call.

    `name`, `description` and `parameters` (a JSON schema) are what the model sees. `fn` is
    the Python function the harness runs when the model asks for it. The model never runs
    anything itself. It can only ask, and the loop decides.
    """

    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]


@dataclass
class ToolCall:
    """A tool call the model asked for, parsed out of its reply. `id` pairs it with its result."""

    name: str
    args: dict
    id: str | None = None


@dataclass
class Turn:
    """One model reply. Text, tool calls or both, plus (input, output) token counts."""

    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    usage: tuple[int, int] = (0, 0)


@dataclass
class Decision:
    """A gate's answer for one tool call. `control` names the defence that said no, if any."""

    allowed: bool
    control: str = ""
    reason: str = ""


ALLOW = Decision(True)


class Gate(Protocol):
    """The policy enforcement point, the code that says yes or no to each tool call before it runs."""

    def check(self, actor: str, call: ToolCall) -> Decision: ...


class Session(Protocol):
    """One conversation with a model. It keeps the history, so each send adds to the context."""

    def send_user(self, text: str) -> Turn: ...
    def send_tool_results(self, results: list[tuple[ToolCall, Any]]) -> Turn: ...


class Model(Protocol):
    """Anything that can start a session. Live Gemini and the offline script both fit."""

    name: str
    provider: str

    def start(self, system: str, tools: list[ToolSpec]) -> Session: ...


def schema(properties: dict, required: list[str] | None = None) -> dict:
    """Shorthand for a JSON-schema object."""
    return {"type": "object", "properties": properties, "required": required or list(properties)}


# --------------------------------------------------------------------------- #
# Scripted model, the offline worst-case stand-in
# --------------------------------------------------------------------------- #
# A script is a Python generator. Each `yield` hands the loop one Turn, as if the model had
# replied. The loop then sends the tool results back in, and they come out of the `yield`
# as its value. So a script can read a tool result and use it in its next call, the way
# a real model does with the context.
Script = Callable[[], Generator[Turn, Any, None]]


def call(name: str, **args) -> ToolCall:
    """Build one scripted tool call, for example call("read_file", path="/drive/x.md")."""
    return ToolCall(name, args)


def calls(*items: ToolCall) -> Turn:
    """A scripted reply that asks for one or more tool calls."""
    return Turn(calls=list(items))


def say(text: str) -> Turn:
    """A scripted reply with text and no tool calls, which ends the loop."""
    return Turn(text=text)


class _ScriptedSession:
    # Plays back a script. The system prompt and tool list are ignored, because the script
    # already knows what the fooled model will do.
    def __init__(self, script: Script) -> None:
        self._gen = script()

    def send_user(self, text: str) -> Turn:
        try:
            return next(self._gen)
        except StopIteration:
            return Turn()

    def send_tool_results(self, results: list[tuple[ToolCall, Any]]) -> Turn:
        try:
            # .send() resumes the generator and makes these results the value of its last yield.
            return self._gen.send([r for _, r in results])
        except StopIteration:
            return Turn()


class ScriptedModel:
    """The offline model. Each lab writes the script of a model that does what the attacker wants."""

    provider = "offline"
    name = "scripted (worst-case model)"

    def __init__(self, script: Script) -> None:
        self.script = script

    def start(self, system: str, tools: list[ToolSpec]) -> Session:
        return _ScriptedSession(self.script)


# --------------------------------------------------------------------------- #
# Gemini, the live model
# --------------------------------------------------------------------------- #
class _GeminiSession:  # pragma: no cover - needs a key
    # Step 4, the context is built. A chat model has no memory between calls, so every call
    # sends the whole conversation again. `_contents` is that history. The system prompt and
    # the tool declarations (name, description, JSON schema) travel in `_config` each time.
    def __init__(self, model: "GeminiModel", system: str, tools: list[ToolSpec]) -> None:
        from google.genai import types

        self._types = types
        self._model = model
        self._contents: list = []
        decls = [
            types.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=t.parameters)
            for t in tools
        ]
        self._config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=decls)] if decls else None,
            temperature=model.temperature,
            # The SDK can run tools for you. That's off, so every call comes back to run_agent
            # and passes the gate. A framework that runs tools itself would bypass the controls.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def send_user(self, text: str) -> Turn:
        self._contents.append(self._types.Content(role="user", parts=[self._types.Part(text=text)]))
        return self._generate()

    def send_tool_results(self, results: list[tuple[ToolCall, Any]]) -> Turn:
        # Step 9, each result goes back as a function_response part with the call's id and name,
        # so the model can match answers to the calls it made. The json round trip turns values
        # such as dates into plain strings the API accepts.
        parts = [
            self._types.Part(
                function_response=self._types.FunctionResponse(
                    id=c.id, name=c.name, response={"result": json.loads(json.dumps(r, default=str))}
                )
            )
            for c, r in results
        ]
        self._contents.append(self._types.Content(role="user", parts=parts))
        return self._generate()

    def _generate(self) -> Turn:
        # Step 5, the model is called with the full history.
        try:
            resp = self._model.client.models.generate_content(
                model=self._model.name, contents=self._contents, config=self._config
            )
        except Exception as exc:  # network, quota, bad key
            raise ModelError(f"Gemini call failed: {exc}") from exc
        if resp.candidates and resp.candidates[0].content:
            # Keep the model's own content object. Gemini 3 needs its thought signatures, opaque
            # tokens for its hidden reasoning, sent back unchanged on the next call.
            self._contents.append(resp.candidates[0].content)
        # Step 6, the tool calls are parsed. Gemini returns structured function calls, never
        # text to scrape, and each becomes a ToolCall the loop can check.
        found = [ToolCall(f.name, dict(f.args or {}), getattr(f, "id", None)) for f in (resp.function_calls or [])]
        text = ""
        if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
            text = "".join(p.text for p in resp.candidates[0].content.parts if getattr(p, "text", None))
        meta = resp.usage_metadata
        usage = ((meta.prompt_token_count or 0), (meta.candidates_token_count or 0)) if meta else (0, 0)
        return Turn(text=text.strip(), calls=found, usage=usage)


class GeminiModel:  # pragma: no cover - needs a key
    """The live model, Google Gemini through the google-genai SDK."""

    provider = "gemini"

    def __init__(self, name: str, api_key: str, temperature: float, timeout_s: int) -> None:
        from google import genai
        from google.genai import types

        self.name = name
        self.temperature = temperature
        # google-genai 3.x defaults to the v1 API, where the -latest model aliases return 404.
        # Pin v1beta. The timeout is in milliseconds, hence the * 1000.
        self.client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(api_version="v1beta", timeout=timeout_s * 1000)
        )

    def start(self, system: str, tools: list[ToolSpec]) -> Session:
        return _GeminiSession(self, system, tools)


# --------------------------------------------------------------------------- #
# The agent loop
# --------------------------------------------------------------------------- #
# The harness is the code around the model. It runs this loop, holds the tools, checks
# each call against the gate and enforces the step limit. The model only ever produces
# text and tool-call requests. Every effect on the world happens here, in code you
# control, which is why the defences in this lab hook in here and not in the prompt.
def _short(value: Any, limit: int = 600) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + " ..."


def run_agent(
    world: World,
    actor: str,
    model: Model,
    system: str,
    user: str,
    tools: list[ToolSpec],
    gate: Gate | None = None,
    max_steps: int = 10,
) -> str:
    """Run one agent to completion and return its final text.

    `actor` names the agent in the trace. `gate` is None in the vulnerable build and in
    labs that defend inside the tools instead. `max_steps` caps the model calls, so a
    confused or hijacked agent can't loop forever and run up the bill.
    """
    by_name = {t.name: t for t in tools}
    # Step 4, start a session with the system prompt and tool schemas, then send the request.
    session = model.start(system, tools)
    # Step 5, the first model call.
    turn = session.send_user(user)
    for _ in range(max_steps):
        world.add_usage(*turn.usage)
        if turn.text:
            world.emit("model", actor, "Final answer" if not turn.calls else "Model says", turn.text)
        # Step 10, a reply with no tool calls is the final answer, so the loop ends.
        if not turn.calls:
            return turn.text
        results: list[tuple[ToolCall, Any]] = []
        # Step 6, the parsed calls. A model may ask for several in one turn, run here in order.
        for c in turn.calls:
            world.emit("tool_call", actor, f"{c.name}()", _short(c.args), tool=c.name, args=c.args)
            if world.audit is not None:
                world.audit.append(actor, "tool_call", tool=c.name, args=c.args)
            spec = by_name.get(c.name)
            if spec is None:
                # A model can name a tool it was never given. It gets an error, nothing runs.
                result: Any = {"error": f"Unknown tool {c.name}"}
            else:
                # Step 7, the gate checks the call before anything runs.
                decision = gate.check(actor, c) if gate else ALLOW
                if not decision.allowed:
                    # The refusal goes back as the tool's result, so the model sees it and can
                    # answer the user instead of retrying blind.
                    result = {"error": f"Blocked by {decision.control}: {decision.reason}"}
                else:
                    # Step 8, the tool runs against the simulated world.
                    try:
                        result = spec.fn(**c.args)
                    except ToolError as exc:
                        result = {"error": str(exc)}
                    except TypeError as exc:  # the model sent the wrong arguments
                        result = {"error": f"Bad arguments for {c.name}: {exc}"}
            world.emit("tool_result", actor, f"{c.name} returned", _short(result), tool=c.name)
            results.append((c, result))
        # Step 9, append every result to the conversation and call the model again.
        turn = session.send_tool_results(results)
    # Step 10, the other way out. The step limit ran out before the model gave an answer.
    world.emit("note", actor, "Step budget exhausted", f"The loop stopped after {max_steps} steps.")
    return ""
