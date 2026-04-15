import importlib.util
from pathlib import Path


def _load_run_parallel_simulation_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "run_parallel_simulation.py"
    spec = importlib.util.spec_from_file_location("run_parallel_simulation_test", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_create_model_passes_compat_kwargs(monkeypatch):
    module = _load_run_parallel_simulation_module()

    monkeypatch.setenv("LLM_API_KEY", "key-1")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_MODEL_NAME", "gpt-5.4")

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return "fake-model"

    monkeypatch.setattr(module.ModelFactory, "create", fake_create)

    result = module.create_model({})

    assert result == "fake-model"
    assert captured["api_key"] == "key-1"
    assert captured["url"] == "https://example.com/v1"
    assert captured["default_headers"]["User-Agent"] == "python-requests/compat"
