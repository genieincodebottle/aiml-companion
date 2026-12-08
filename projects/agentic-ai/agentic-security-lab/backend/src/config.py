"""Settings, read from environment variables on every request.

Step 2 of a run reads these to decide which model answers. In production this is the
config layer that holds the model name, the API key and the limits for an agent service.

`LAB_MODE` picks the execution engine.

  - `auto` (the default) runs live Gemini when a key is set, otherwise the offline
    scripted model.
  - `offline` always runs the scripted model. No key, no network.
  - `live` always runs Gemini. With no key the API refuses to run (503) instead of falling
    back to offline without saying so, so you always know which one you're watching.

A request can also ask for an engine (`live` or `offline`) per run. That's how the
console replays the same attack against the scripted worst-case model and then against
the real one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

try:  # pragma: no cover - trivial
    from dotenv import load_dotenv

    _BACKEND = Path(__file__).resolve().parent.parent
    # backend/.env first, then the project root .env. Neither overrides a real env var.
    load_dotenv(_BACKEND / ".env")
    load_dotenv(_BACKEND.parent / ".env")
except ImportError:  # pragma: no cover
    pass

MODES = ("auto", "offline", "live")
# A low-cost model, the kind many agent fleets run. Vulnerable outcomes depend on the model,
# because a stronger one resists some attacks. Defended outcomes don't, because the controls
# sit in code outside the model.
DEFAULT_MODEL = "gemini-flash-lite-latest"
DEFAULT_MODELS = ("gemini-flash-lite-latest", "gemini-flash-latest")


# A malformed number in .env falls back to the default instead of crashing the server.
def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """One snapshot of the settings. Frozen, so a run can't change them for the next run."""

    mode: str
    model: str
    api_key: str | None
    temperature: float
    max_steps: int
    timeout_s: int
    models: tuple[str, ...] = DEFAULT_MODELS

    def with_model(self, requested: str | None) -> "Settings":
        """Settings for one run on `requested`, which must be on the LAB_MODELS allowlist."""
        if not requested or requested == self.model:
            return self
        if requested not in self.models:
            raise ValueError(f"model must be one of {list(self.models)}")
        return replace(self, model=requested)

    @property
    def has_key(self) -> bool:
        """True when a Gemini API key is configured. The key itself is never returned to the console."""
        return bool(self.api_key)

    def resolve_engine(self, requested: str | None = None) -> str:
        """Return "live" or "offline" for one run. Raises if live is asked for with no key."""
        want = (requested or "auto").lower()
        if want not in MODES:
            want = "auto"
        if want == "auto":
            want = self.mode
        if want == "auto":
            return "live" if self.has_key else "offline"
        if want == "live" and not self.has_key:
            raise LiveUnavailable("Live mode needs GOOGLE_API_KEY. Set it in backend/.env or run offline.")
        return want


class LiveUnavailable(RuntimeError):
    """Live mode was asked for but no API key is configured."""


def load_settings() -> Settings:
    """Read the environment into a Settings object. Unknown or empty values fall back to defaults."""
    mode = os.getenv("LAB_MODE", "auto").strip().lower()
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or None
    model = os.getenv("LAB_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    listed = [m.strip() for m in os.getenv("LAB_MODELS", "").split(",") if m.strip()]
    # The allowlist of models a request may pick. dict.fromkeys drops duplicates and keeps
    # the order, with the default model first.
    models = tuple(dict.fromkeys([model, *(listed or DEFAULT_MODELS)]))
    return Settings(
        mode=mode if mode in MODES else "auto",
        model=model,
        models=models,
        api_key=key.strip() if key else None,
        temperature=_float("LAB_TEMPERATURE", 0.0),
        max_steps=_int("LAB_MAX_STEPS", 10),
        timeout_s=_int("LAB_TIMEOUT_S", 120),
    )
