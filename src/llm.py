"""Minimal Anthropic-compatible chat client.

Talks to ``{base_url}/v1/messages`` using the Anthropic Messages API.  The API
key is read from the environment variable named by the config and is never
printed or logged.  Retries use exponential backoff with jitter on transient
errors (429 / 5xx / network).
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from .config import Config


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg: Config):
        m = cfg["model"]
        self.base_url = m["base_url"].rstrip("/")
        self.model = m["model_name"]
        self.api_key = cfg.api_key()
        self.max_tokens = m["max_tokens"]
        self.temperature = m["temperature"]
        self.timeout = m["timeout_seconds"]
        self.max_retries = m["max_retries"]
        self.backoff = m["retry_backoff_seconds"]

    def complete(self, system: str, user: str) -> tuple[str, dict[str, int]]:
        """Return (text, usage) with usage = {input_tokens, output_tokens}."""
        url = f"{self.base_url}/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    text = _extract_text(data)
                    usage = data.get("usage", {}) or {}
                    return text, {
                        "input_tokens": int(usage.get("input_tokens", 0)),
                        "output_tokens": int(usage.get("output_tokens", 0)),
                    }
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    last_err = LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    time.sleep(self.backoff * (2 ** attempt) + (time.time() % 1))
                    continue
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.backoff * (2 ** attempt) + (time.time() % 1))
                    continue
                raise LLMError(f"network error: {exc}") from exc
        raise LLMError(f"retries exhausted: {last_err}")


def _extract_text(data: dict[str, Any]) -> str:
    content = data.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    # Fallback for OpenAI-compatible backends.
    for key in ("message", "choices"):
        if isinstance(data.get(key), dict):
            msg = data[key]
            inner = msg.get("content") or msg.get("message")
            if isinstance(inner, str):
                return inner
            if isinstance(inner, list) and inner and isinstance(inner[0], dict):
                return inner[0].get("text", "")
    return ""
