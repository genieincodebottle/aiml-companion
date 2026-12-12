import base64
import json
from types import SimpleNamespace

import httpx
from mas import supervisor
from mas.gateway import SigV4HttpxAuth


def _jwt(claims):
    def enc(d):
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return f"{enc({'alg': 'RS256'})}.{enc(claims)}.sig"


def test_customer_comes_from_verified_token_header():
    ctx = SimpleNamespace(request_headers={"Authorization": f"Bearer {_jwt({'username': 'demo-alice'})}"})
    assert supervisor._customer_from_jwt(ctx) == "demo-alice"


def test_missing_token_means_no_customer():
    assert supervisor._customer_from_jwt(SimpleNamespace(request_headers={})) == ""
    assert supervisor._customer_from_jwt(SimpleNamespace(request_headers={"authorization": "Bearer junk"})) == ""


def test_gateway_requests_are_sigv4_signed():
    req = httpx.Request("POST", "https://gw.example.com/mcp", headers={"content-type": "application/json"}, content=b"{}")
    signed = next(SigV4HttpxAuth(region="us-east-1").auth_flow(req))
    assert signed.headers["authorization"].startswith("AWS4-HMAC-SHA256")
    assert "bedrock-agentcore" in signed.headers["authorization"]
