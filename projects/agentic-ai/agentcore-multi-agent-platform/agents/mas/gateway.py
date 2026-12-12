"""MCP client to AgentCore Gateway, signed with the runtime's own IAM role (SigV4).

The gateway uses AWS_IAM inbound auth, so there is no shared secret or long-lived key anywhere.
"""
from __future__ import annotations

import boto3
import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from mcp.client.streamable_http import streamablehttp_client
from strands.tools.mcp.mcp_client import MCPClient

from .config import REGION, env

_SIGNED_HEADERS = ("content-type", "accept", "mcp-session-id", "mcp-protocol-version")


class SigV4HttpxAuth(httpx.Auth):
    """Signs every MCP HTTP request with fresh credentials from the runtime role."""

    requires_request_body = True

    def __init__(self, service: str = "bedrock-agentcore", region: str = REGION):
        self.service, self.region = service, region
        self.session = boto3.Session()

    def auth_flow(self, request: httpx.Request):
        creds = self.session.get_credentials().get_frozen_credentials()
        headers = {k: v for k, v in request.headers.items() if k.lower() in _SIGNED_HEADERS}
        aws_req = AWSRequest(method=request.method, url=str(request.url), data=request.content, headers=headers)
        SigV4Auth(creds, self.service, self.region).add_auth(aws_req)
        for k, v in aws_req.headers.items():
            request.headers[k] = v
        yield request


def client() -> MCPClient:
    url = env("MAS_GATEWAY_URL")
    return MCPClient(lambda: streamablehttp_client(url, auth=SigV4HttpxAuth()))


def tools(mcp: MCPClient, allowed: set[str]) -> list:
    """Only the gateway tools this agent should see (least privilege at the tool list too)."""
    return [t for t in mcp.list_tools_sync() if t.tool_name.split("___")[-1] in allowed]
