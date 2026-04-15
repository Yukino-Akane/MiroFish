"""
OpenAI-compatible client helpers.

Some third-party OpenAI-compatible gateways reject the default OpenAI Python
SDK user agent. We send a more generic header so these gateways still accept
Chat Completions requests.
"""

import json
import os
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

import requests

from openai import OpenAI


@dataclass
class ChatCompletionResult:
    """Normalized chat completion result for OpenAI-compatible gateways."""

    content: str
    finish_reason: Optional[str] = None


def create_openai_client(api_key: str, base_url: Optional[str] = None) -> OpenAI:
    """Create an OpenAI client with compatibility-friendly default headers."""
    user_agent = os.environ.get("OPENAI_COMPAT_USER_AGENT", "python-requests/compat")
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers={"User-Agent": user_agent},
    )


def build_camel_model_factory_kwargs(
    api_key: str,
    base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Build compatibility-friendly kwargs for CAMEL/OpenAI model backends."""
    return {
        "api_key": api_key,
        "url": _normalize_base_url(base_url),
        "default_headers": {
            "User-Agent": os.environ.get(
                "OPENAI_COMPAT_USER_AGENT", "python-requests/compat"
            )
        },
    }


def _normalize_base_url(base_url: Optional[str]) -> str:
    """Ensure compatible gateways receive the expected /v1 API prefix."""
    normalized = (base_url or "https://api.openai.com/v1").rstrip("/")
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return normalized


def chat_completion_stream(
    api_key: str,
    base_url: Optional[str],
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    response_format: Optional[Dict[str, Any]] = None,
    timeout: int = 300,
) -> ChatCompletionResult:
    """
    Call Chat Completions via SSE and assemble the final text content.

    Some gateways return empty content for non-streaming calls but work
    correctly when `stream=true`, so we normalize on streaming here.
    """

    user_agent = os.environ.get("OPENAI_COMPAT_USER_AGENT", "python-requests/compat")
    url = f"{_normalize_base_url(base_url)}/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if response_format:
        payload["response_format"] = response_format

    with requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": user_agent,
        },
        json=payload,
        timeout=timeout,
        stream=True,
    ) as response:
        if response.status_code >= 400:
            raise RuntimeError(f"HTTP {response.status_code}: {(response.text or '')[:500]}")

        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" not in content_type:
            data = response.json()
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            return ChatCompletionResult(
                content=message.get("content") or "",
                finish_reason=choice.get("finish_reason"),
            )

        parts: List[str] = []
        finish_reason: Optional[str] = None

        for raw_line in response.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8")
            if not raw_line.startswith("data: "):
                continue

            data_str = raw_line[6:]
            if data_str == "[DONE]":
                break

            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choice = (event.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            chunk = delta.get("content")
            if chunk:
                parts.append(chunk)

            if choice.get("finish_reason"):
                finish_reason = choice.get("finish_reason")

        return ChatCompletionResult(content="".join(parts), finish_reason=finish_reason)
