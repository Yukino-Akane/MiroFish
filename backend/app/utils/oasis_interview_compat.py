"""
Compatibility helpers for OASIS interview actions.

Some OpenAI-compatible gateways return empty non-streaming chat completions or
drop async connections during interview calls. We bypass that fragile path for
interviews only and use streaming SSE assembly with retries.
"""

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

import httpx
from camel.messages import BaseMessage
from camel.types import OpenAIBackendRole
from oasis.social_platform.typing import ActionType

from .openai_compat import ChatCompletionResult


def _normalize_base_url(base_url: Optional[str]) -> str:
    normalized = (base_url or "https://api.openai.com/v1").rstrip("/")
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return normalized


def _build_request_payload(
    model: str,
    messages: List[Dict[str, str]],
    model_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    model_config = model_config or {}
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    for key in (
        "temperature",
        "top_p",
        "max_tokens",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "reasoning_effort",
        "parallel_tool_calls",
    ):
        value = model_config.get(key)
        if value is not None:
            payload[key] = value
    return payload


async def async_chat_completion_stream(
    api_key: str,
    base_url: Optional[str],
    model: str,
    messages: List[Dict[str, str]],
    model_config: Optional[Dict[str, Any]] = None,
    timeout: int = 180,
    retry_attempts: int = 3,
) -> ChatCompletionResult:
    """
    Assemble chat completion content from SSE stream with retries.
    """

    url = f"{_normalize_base_url(base_url)}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": os.environ.get(
            "OPENAI_COMPAT_USER_AGENT", "python-requests/compat"
        ),
    }
    payload = _build_request_payload(model, messages, model_config)

    last_error: Optional[Exception] = None

    for attempt in range(retry_attempts):
        try:
            async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code >= 400:
                        body = await response.aread()
                        raise RuntimeError(
                            f"HTTP {response.status_code}: {body.decode('utf-8', errors='replace')[:500]}"
                        )

                    parts: List[str] = []
                    finish_reason: Optional[str] = None
                    buffer = b""

                    async for chunk in response.aiter_bytes():
                        if not chunk:
                            continue
                        buffer += chunk
                        while b"\n" in buffer:
                            line, buffer = buffer.split(b"\n", 1)
                            line = line.strip()
                            if not line.startswith(b"data: "):
                                continue
                            data_str = line[6:].decode("utf-8", errors="replace")
                            if data_str == "[DONE]":
                                return ChatCompletionResult(
                                    content="".join(parts),
                                    finish_reason=finish_reason,
                                )
                            try:
                                event = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            choice = (event.get("choices") or [{}])[0]
                            delta = choice.get("delta") or {}
                            content = delta.get("content")
                            if content:
                                parts.append(content)
                            if choice.get("finish_reason"):
                                finish_reason = choice.get("finish_reason")

                    return ChatCompletionResult(
                        content="".join(parts), finish_reason=finish_reason
                    )
        except Exception as exc:
            last_error = exc
            if attempt < retry_attempts - 1:
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            raise

    raise RuntimeError(str(last_error) if last_error else "Unknown interview error")


async def perform_interview_streaming(self, interview_prompt: str):
    """
    Drop-in replacement for OASIS SocialAgent.perform_interview.
    """
    user_msg = BaseMessage.make_user_message(
        role_name="User", content=("You are a twitter user.")
    )

    if self.interview_record:
        self.update_memory(message=user_msg, role=OpenAIBackendRole.SYSTEM)

    openai_messages, _num_tokens = self.memory.get_context()
    openai_messages = (
        [
            {
                "role": self.system_message.role_name,
                "content": self.system_message.content.split("# RESPONSE FORMAT")[0],
            }
        ]
        + openai_messages
        + [{"role": "user", "content": interview_prompt}]
    )

    model_name = str(self.model_backend.model_type)
    model_config = getattr(self.model_backend, "model_config_dict", {}) or {}
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY / LLM_API_KEY for interview")

    base_url = os.environ.get("OPENAI_API_BASE_URL") or os.environ.get("LLM_BASE_URL")

    result = await async_chat_completion_stream(
        api_key=api_key,
        base_url=base_url,
        model=model_name,
        messages=openai_messages,
        model_config=model_config,
    )

    content = (result.content or "").strip()
    if not content:
        raise ValueError("Interview returned empty content")

    assistant_message = BaseMessage.make_assistant_message(
        role_name="Assistant", content=content
    )

    if self.interview_record:
        self.update_memory(message=assistant_message, role=OpenAIBackendRole.USER)

    interview_data = {"prompt": interview_prompt, "response": content}
    action_result = await self.env.action.perform_action(
        interview_data, ActionType.INTERVIEW.value
    )

    return {
        "user_id": self.social_agent_id,
        "prompt": openai_messages,
        "content": content,
        "success": action_result.get("success", False),
    }


def apply_oasis_interview_patch() -> None:
    """
    Patch OASIS interview path to use streaming-compatible interview calls.
    """

    from oasis.social_agent.agent import SocialAgent

    if getattr(SocialAgent.perform_interview, "_mirofish_patched", False):
        return

    SocialAgent.perform_interview = perform_interview_streaming
    setattr(SocialAgent.perform_interview, "_mirofish_patched", True)
