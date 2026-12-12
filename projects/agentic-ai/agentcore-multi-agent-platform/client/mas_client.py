"""Tiny client for the supervisor runtime: Cognito sign-in + one invocation.

Used by client/chat.py and evals/run_evals.py. Reads stack outputs from
.mas-outputs.json (written by `make outputs`), so nothing is hard-coded.
"""
from __future__ import annotations

import json
import os
import pathlib
import urllib.parse
import uuid

import boto3
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUTS_FILE = ROOT / ".mas-outputs.json"


def outputs() -> dict:
    if not OUTPUTS_FILE.exists():
        raise SystemExit("Missing .mas-outputs.json. Run `make outputs` after deploying.")
    flat = {}
    for stack in json.loads(OUTPUTS_FILE.read_text()).values():
        flat.update(stack)
    return flat


def sign_in(username: str, password: str | None = None) -> str:
    """Return a Cognito access token for a demo user (USER_PASSWORD_AUTH, public client)."""
    o = outputs()
    password = password or os.environ.get("MAS_DEMO_PASSWORD")
    if not password:
        raise SystemExit("Set MAS_DEMO_PASSWORD (the password you gave the demo users in `make users`).")
    idp = boto3.client("cognito-idp", region_name=o["Region"])
    resp = idp.initiate_auth(
        ClientId=o["UserPoolClientId"],
        AuthFlow="USER_PASSWORD_AUTH",
        AuthParameters={"USERNAME": username, "PASSWORD": password},
    )
    return resp["AuthenticationResult"]["AccessToken"]


def invoke(token: str, prompt: str, session_id: str | None = None, timeout: int = 120) -> dict:
    """POST one turn to the supervisor runtime. Returns the JSON body the supervisor produced."""
    o = outputs()
    arn = urllib.parse.quote(o["SupervisorRuntimeArn"], safe="")
    url = f"https://bedrock-agentcore.{o['Region']}.amazonaws.com/runtimes/{arn}/invocations?qualifier=DEFAULT"
    session_id = session_id or f"sess-{uuid.uuid4()}"  # must be 33+ chars
    r = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": session_id,
        },
        json={"prompt": prompt},
        timeout=timeout,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Runtime returned {r.status_code}: {r.text[:500]}")
    body = r.json()
    body.setdefault("session_id", session_id)
    return body
