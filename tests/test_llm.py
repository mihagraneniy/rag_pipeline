"""Выбор модели и ошибки провайдеров. Сеть подменена, ключи ненастоящие."""

import asyncio
import json
import time

import httpx
import pytest
from fastapi import HTTPException
from pydantic import SecretStr, ValidationError

from src.api import router as api
from src.api.schemas import AskRequest
from src.core.config import settings
from src.service.llm.errors import LLMError
from src.service.llm.service import LLMService
from src.service.rag.schemas import RetrievedChunk

KEY = "test-key"


@pytest.fixture
def network(monkeypatch):
    """Подставная сеть: network["local"], ["chat"] и ["health"] — ответы серверов."""
    state = {
        "requests": [],
        "health": httpx.Response(200, json={"status": "ok"}),
        "local": httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ответ local"}}],
                "usage": {"total_tokens": 4},
            },
        ),
        "chat": httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ответ gigachat"},
                    }
                ],
                "created": 1,
                "model": "GigaChat-2",
                "object": "chat.completion",
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        ),
    }

    def handle(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        path = request.url.path
        if path.endswith("/oauth"):
            expires = int(time.time() * 1000) + 1_800_000
            return httpx.Response(200, json={"access_token": "t", "expires_at": expires})
        if path == "/health":
            answer = state["health"]
        elif request.url.host == "llm":
            answer = state["local"]
        else:
            answer = state["chat"]
        if isinstance(answer, Exception):
            raise answer
        return answer

    original = httpx.AsyncClient.__init__

    def patched(self, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handle)
        original(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", patched)
    monkeypatch.setattr(settings, "llm_provider", "local")
    monkeypatch.setattr(settings, "local_llm_url", "http://llm:8080")
    monkeypatch.setattr(settings, "local_model_file", "qwen/qwen.gguf")
    monkeypatch.setattr(settings, "gigachat_credentials", SecretStr(KEY))
    monkeypatch.setattr(settings, "gigachat_ca_bundle_file", "")
    return state


def generate(provider: str | None = None) -> dict:
    return asyncio.run(LLMService().generate("вопрос", provider=provider))


def test_provider_from_settings_and_from_request(network, monkeypatch) -> None:
    assert generate() == {"response": "ответ local", "model": "qwen.gguf", "tokens_used": 4}
    assert generate("gigachat")["response"] == "ответ gigachat"
    monkeypatch.setattr(settings, "llm_provider", "gigachat")
    assert generate() == {"response": "ответ gigachat", "model": "GigaChat-2", "tokens_used": 5}
    assert generate("local")["response"] == "ответ local"


def test_gigachat_reuses_token(network) -> None:
    async def twice():
        service = LLMService()
        await service.generate("раз", system="правила", provider="gigachat")
        await service.generate("два", provider="gigachat")
        await service.close()

    asyncio.run(twice())
    paths = [request.url.path for request in network["requests"]]
    assert sum(path.endswith("/oauth") for path in paths) == 1
    prompts = [json.loads(r.content) for r in network["requests"] if "chat" in r.url.path]
    assert [[m["role"] for m in p["messages"]] for p in prompts] == [["system", "user"], ["user"]]
    assert [p["messages"][-1]["content"] for p in prompts] == ["раз", "два"]


def test_gigachat_without_key_makes_no_requests(network, monkeypatch) -> None:
    monkeypatch.setattr(settings, "gigachat_credentials", SecretStr(""))
    with pytest.raises(LLMError, match="GIGACHAT_CREDENTIALS"):
        generate("gigachat")
    assert network["requests"] == []


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (httpx.Response(403, json={}), "нет доступа"),
        (httpx.Response(404, json={}), "модель не найдена"),
        (httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]"), "GIGACHAT_CA_BUNDLE_FILE"),
        (httpx.ReadTimeout("x"), "истекло время"),
    ],
)
def test_gigachat_errors_are_clear_and_hide_details(network, answer, message) -> None:
    network["chat"] = answer
    with pytest.raises(LLMError, match=message) as error:
        generate("gigachat")
    assert KEY not in str(error.value)
    assert "http" not in str(error.value)


@pytest.mark.parametrize(
    ("answer", "health", "message"),
    [
        (httpx.Response(503, json={}), httpx.Response(503, json={}), "ещё загружается"),
        (httpx.ConnectError("x"), httpx.ConnectError("x"), "llama.cpp не отвечает"),
        (
            httpx.Response(400, json={"error": {"type": "exceed_context_size_error"}}),
            httpx.Response(200, json={}),
            "уменьшите top_k",
        ),
    ],
)
def test_local_errors_are_clear(network, answer, health, message) -> None:
    network["local"], network["health"] = answer, health
    with pytest.raises(LLMError, match=message):
        generate("local")


def test_describe_explains_what_is_missing(network, monkeypatch) -> None:
    monkeypatch.setattr(settings, "gigachat_ca_bundle_file", "certs/нет.cer")
    network["health"] = httpx.ConnectError("нет контейнера")
    info = asyncio.run(LLMService().describe())
    local, gigachat = info["providers"]
    assert info["default"] == "local"
    assert local["available"] is False
    assert "llama.cpp не отвечает" in local["reason"]
    assert (gigachat["available"], gigachat["reason"]) == (
        False,
        "не найден сертификат certs/нет.cer",
    )
    assert KEY not in json.dumps(info)


def test_ask_returns_503_and_does_not_switch_provider(network, monkeypatch) -> None:
    chunk = RetrievedChunk(document_id="a", source_name="a", chunk_id=0, text="т", score=0.9)
    monkeypatch.setattr(api.pipeline.retriever, "search", lambda *_: [chunk])
    monkeypatch.setattr(api.pipeline, "llm", LLMService())
    network["chat"] = httpx.ConnectError("нет сети")
    request = AskRequest(query="вопрос", provider="gigachat")
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.ask_question(request))
    assert error.value.status_code == 503
    assert not any(r.url.host == "llm" for r in network["requests"])


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AskRequest(query="вопрос", provider="openai")
