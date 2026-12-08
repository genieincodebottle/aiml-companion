"""Every test runs offline, with no key, no network and the scripted worst-case model.

The autouse fixture blanks the key and model variables and forces LAB_MODE=offline, so a
key in your own .env can't turn the test suite into paid live calls.
"""

import pytest


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "LAB_MODEL", "LAB_MODELS"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("LAB_MODE", "offline")
