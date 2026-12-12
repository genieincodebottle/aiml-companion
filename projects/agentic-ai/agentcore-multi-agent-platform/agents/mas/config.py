"""Runtime configuration.

Static wiring (ARNs, ids) comes from environment variables set by CDK.
Everything you might change without a redeploy (model per agent, prompt version,
budgets, kill switch) comes from AWS AppConfig and is re-read at most once a minute.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time

import boto3

log = logging.getLogger("mas.config")

REGION = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"

# Used only if AppConfig is unreachable. Logged loudly when used, never silently.
DEFAULTS: dict = {
    "kill_switch": False,
    # Supervisor and specialists are separate settings so a tier change is one edit. Keep them in step with
    # SUPERVISOR_MODEL / SPECIALIST_MODEL in infra/config.py, which also sets what IAM allows each role to call.
    "models": {
        "supervisor": "us.amazon.nova-2-lite-v1:0",
        "knowledge": "us.amazon.nova-2-lite-v1:0",
        "operations": "us.amazon.nova-2-lite-v1:0",
        "analyst": "us.amazon.nova-2-lite-v1:0",
    },
    "prompt_versions": {},
    "budgets": {
        "max_turns": 12,
        "max_tool_calls": 20,
        "max_repeat_calls": 3,
        "max_tool_errors": 3,
        "max_tokens": 250000,
        "max_cost_usd": 0.50,
    },
    "grounding_mode": "log",  # "log" records the score, "block" replaces ungrounded answers
    "grounding_threshold": 0.5,
    # USD per 1M tokens [input, output], longest matching key wins (see Ledger.add_usage). These are estimates for
    # the cost metric, not billing data. Check the Amazon Bedrock pricing page before you rely on them, and add
    # a key for any model you switch to: a model with no matching key is counted as zero cost.
    "prices": {"nova-2-lite": [0.33, 2.75]},
}

_lock = threading.Lock()
_state = {"cfg": None, "token": None, "fetched": 0.0, "client": None}
_REFRESH_SECONDS = 60


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _fetch() -> dict | None:
    app, env, prof = (os.environ.get(k) for k in ("MAS_APPCONFIG_APP", "MAS_APPCONFIG_ENV", "MAS_APPCONFIG_PROFILE"))
    if not (app and env and prof):
        log.warning("AppConfig ids not set; using built-in defaults")
        return None
    if _state["client"] is None:
        _state["client"] = boto3.client("appconfigdata", region_name=REGION)
    c = _state["client"]
    if _state["token"] is None:
        _state["token"] = c.start_configuration_session(
            ApplicationIdentifier=app, EnvironmentIdentifier=env,
            ConfigurationProfileIdentifier=prof, RequiredMinimumPollIntervalInSeconds=15,
        )["InitialConfigurationToken"]
    resp = c.get_latest_configuration(ConfigurationToken=_state["token"])
    _state["token"] = resp["NextPollConfigurationToken"]
    body = resp["Configuration"].read()
    return json.loads(body) if body else _state["cfg"]  # empty body = unchanged since last poll


def settings() -> dict:
    """Current config: AppConfig merged over DEFAULTS, cached for a minute."""
    with _lock:
        now = time.time()
        if _state["cfg"] is None or now - _state["fetched"] > _REFRESH_SECONDS:
            try:
                remote = _fetch()
                _state["cfg"] = _merge(DEFAULTS, remote or {})
            except Exception:
                log.exception("AppConfig fetch failed; keeping last known config")
                _state["token"] = None
                if _state["cfg"] is None:
                    _state["cfg"] = copy.deepcopy(DEFAULTS)
            _state["fetched"] = now
        return _state["cfg"]


def env(name: str) -> str:
    """Required wiring value. Fails fast with the variable name instead of a KeyError deep in a request."""
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"Environment variable {name} is not set on this runtime")
    return v
