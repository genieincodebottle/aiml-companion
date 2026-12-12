"""Prompts are fetched from Bedrock Prompt Management by pinned version.

The version comes from AppConfig, so a prompt rollback is a config change, not a deploy.
The YAML copy baked into the image is a fallback, logged when used.
"""
from __future__ import annotations

import functools
import logging
import os
import pathlib
import re

import boto3
import yaml

from .config import REGION

log = logging.getLogger("mas.prompts")
_LOCAL = pathlib.Path(__file__).resolve().parents[1] / "prompts"


@functools.lru_cache(maxsize=32)
def _remote(prompt_id: str, version: str) -> str:
    resp = boto3.client("bedrock-agent", region_name=REGION).get_prompt(promptIdentifier=prompt_id, promptVersion=version)
    return resp["variants"][0]["templateConfiguration"]["text"]["text"]


def _local(role: str) -> str:
    return yaml.safe_load((_LOCAL / f"{role}.yaml").read_text(encoding="utf-8"))["text"]


def load(role: str, cfg: dict, **variables: str) -> tuple[str, str]:
    """Return (rendered prompt, version label for tracing)."""
    prompt_id = os.environ.get(f"MAS_PROMPT_ID_{role.upper()}")
    version = str(cfg.get("prompt_versions", {}).get(role, ""))
    text, label = None, "local"
    if prompt_id and version:
        try:
            text, label = _remote(prompt_id, version), f"v{version}"
        except Exception:
            log.exception("GetPrompt failed for %s v%s, using the copy baked into the image", role, version)
    if text is None:
        text = _local(role)
    for k, v in variables.items():
        text = text.replace("{{" + k + "}}", v)
    leftover = re.findall(r"\{\{(\w+)\}\}", text)
    if leftover:
        log.warning("prompt %s has unfilled variables %s", role, leftover)
    return text, label
