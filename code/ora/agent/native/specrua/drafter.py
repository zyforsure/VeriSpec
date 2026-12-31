"""Drafter client: OpenAI-compatible chat completions against the local vLLM server."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import httpx

REQUEST_TIMEOUT_S = 30.0
TEMPERATURE = 0.2
MAX_TOKENS = 1024


class DrafterError(RuntimeError):
    """A drafter request failed or returned an unusable reply."""


@dataclass
class DrafterReply:
    text: str | None
    tool_calls: list[dict[str, Any]]
    usage: Mapping[str, Any]
    elapsed_s: float


def _image_block(png: bytes) -> dict[str, Any]:
    encoded = base64.b64encode(png).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}"},
    }


class DrafterClient:
    """One request per drafter decision; no tool loop (tools never execute here)."""

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=REQUEST_TIMEOUT_S)

    def complete(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]],
        images: Sequence[bytes] | None = None,
    ) -> DrafterReply:
        """Attach PNG frames to the trailing user message (paper C.1: the
        drafter receives the current observation). The local vLLM instance
        allows one image per prompt, so callers pass a single frame."""
        body_messages = [dict(item) for item in messages]
        if images:
            if not body_messages or body_messages[-1].get("role") != "user":
                raise DrafterError("images require a trailing user message")
            last = body_messages[-1]
            content = last.get("content")
            blocks: list[dict[str, Any]] = [_image_block(png) for png in images]
            if isinstance(content, str):
                blocks.append({"type": "text", "text": content})
            elif isinstance(content, list):
                blocks.extend(list(content))
            last["content"] = blocks
        body = {
            "model": self.model,
            "messages": body_messages,
            "tools": list(tools),
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "stream": False,
            # Qwen3.6 chat template reads enable_thinking from chat_template_kwargs;
            # the top-level "enable_thinking" field is ignored by this vLLM build.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.monotonic()
        try:
            response = self._client.post(f"{self.base_url}/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise DrafterError(f"transport error: {exc}") from exc
        elapsed = time.monotonic() - started
        if response.status_code != 200:
            raise DrafterError(f"HTTP {response.status_code}: {response.text[:300]}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise DrafterError("invalid JSON reply") from exc
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return DrafterReply(
            text=message.get("content"),
            tool_calls=list(message.get("tool_calls") or []),
            usage=payload.get("usage") or {},
            elapsed_s=elapsed,
        )
