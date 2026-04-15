import json

from app.utils import openai_compat


class _FakeResponse:
    def __init__(self, lines, status_code=200, headers=None, encoding="ISO-8859-1"):
        self._lines = lines
        self.status_code = status_code
        self.headers = headers or {"Content-Type": "text/event-stream"}
        self.encoding = encoding
        self.text = ""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def iter_lines(self, decode_unicode=False):
        for line in self._lines:
            if decode_unicode:
                yield line.decode(self.encoding)
            else:
                yield line

    def json(self):
        return {}


def test_chat_completion_stream_decodes_utf8_sse_bytes(monkeypatch):
    chinese_payload = {
        "choices": [
            {
                "delta": {"content": '{"title":"未来90天台海走势"}'},
                "finish_reason": "stop",
            }
        ]
    }
    raw_lines = [
        f"data: {json.dumps(chinese_payload, ensure_ascii=False)}".encode("utf-8"),
        b"data: [DONE]",
    ]

    def fake_post(*args, **kwargs):
        return _FakeResponse(raw_lines)

    monkeypatch.setattr(openai_compat.requests, "post", fake_post)

    result = openai_compat.chat_completion_stream(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="gpt-5.4",
        messages=[{"role": "user", "content": "test"}],
    )

    assert result.content == '{"title":"未来90天台海走势"}'


def test_build_camel_model_factory_kwargs_include_compat_headers():
    kwargs = openai_compat.build_camel_model_factory_kwargs(
        api_key="test-key",
        base_url="https://example.com/v1",
    )

    assert kwargs["api_key"] == "test-key"
    assert kwargs["url"] == "https://example.com/v1"
    assert kwargs["default_headers"]["User-Agent"] == "python-requests/compat"
