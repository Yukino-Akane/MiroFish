import asyncio
import json
from types import SimpleNamespace

from app.utils import oasis_interview_compat


class _FakeAsyncStreamResponse:
    def __init__(self, lines, status_code=200, headers=None):
        self._lines = lines
        self.status_code = status_code
        self.headers = headers or {"Content-Type": "text/event-stream"}
        self.text = ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def aiter_bytes(self):
        for line in self._lines:
            if isinstance(line, str):
                yield (line + "\n").encode("utf-8")
            else:
                yield line + b"\n"

    def json(self):
        return {}


class _FakeAsyncClient:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def stream(self, *args, **kwargs):
        return self._response


def test_async_chat_completion_stream_collects_utf8_content(monkeypatch):
    payload = {
        "choices": [
            {
                "delta": {"content": "未来90天台海走势"},
                "finish_reason": "stop",
            }
        ]
    }
    response = _FakeAsyncStreamResponse(
        [f"data: {json.dumps(payload, ensure_ascii=False)}", "data: [DONE]"]
    )

    monkeypatch.setattr(
        oasis_interview_compat.httpx,
        "AsyncClient",
        lambda *args, **kwargs: _FakeAsyncClient(response),
    )

    result = asyncio.run(
        oasis_interview_compat.async_chat_completion_stream(
            api_key="k",
            base_url="https://example.com/v1",
            model="gpt-5.4",
            messages=[{"role": "user", "content": "test"}],
        )
    )

    assert result.content == "未来90天台海走势"


def test_perform_interview_streaming_fallback_returns_content(monkeypatch):
    recorded = {}

    async def fake_stream(**kwargs):
        return oasis_interview_compat.ChatCompletionResult(content="采访回答")

    async def fake_perform_action(interview_data, action_name):
        recorded["interview_data"] = interview_data
        recorded["action_name"] = action_name
        return {"success": True}

    class _FakeMemory:
        def get_context(self):
            return ([], 0)

    agent = SimpleNamespace(
        social_agent_id=7,
        interview_record=False,
        system_message=SimpleNamespace(role_name="system", content="SYS# RESPONSE FORMATignored"),
        memory=_FakeMemory(),
        env=SimpleNamespace(action=SimpleNamespace(perform_action=fake_perform_action)),
        model_backend=SimpleNamespace(model_type="gpt-5.4", model_config_dict={"temperature": 0}),
        update_memory=lambda *args, **kwargs: None,
    )

    monkeypatch.setattr(oasis_interview_compat, "async_chat_completion_stream", fake_stream)

    result = asyncio.run(
        oasis_interview_compat.perform_interview_streaming(agent, "请回答")
    )

    assert result["content"] == "采访回答"
    assert recorded["interview_data"]["response"] == "采访回答"
