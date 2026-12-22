import asyncio
from types import SimpleNamespace

import pytest
import httpx
from google import genai

from manga_translator.translators import gemini
from manga_translator.translators import google


class FakeLogger:
    def debug(self, message):
        pass

    def error(self, message):
        pass

    def info(self, message):
        pass

    def warning(self, message):
        pass


def make_translator(generate_content):
    translator = object.__new__(gemini.GeminiTranslator)
    translator.client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content)
        )
    )
    translator.logger = FakeLogger()
    return translator


def test_translator_falls_back_when_configured_model_is_unavailable(monkeypatch):
    model = SimpleNamespace(
        name="models/gemini-2.0-flash",
        supported_actions=None,
        output_token_limit=8192,
    )
    client = SimpleNamespace(
        models=SimpleNamespace(list=lambda: [model])
    )

    def create_client(**kwargs):
        assert kwargs["http_options"]["retry_options"] == {"attempts": 1}
        assert isinstance(
            kwargs["http_options"]["async_client_args"]["transport"],
            httpx.AsyncHTTPTransport,
        )
        return client

    monkeypatch.setattr(gemini, "GEMINI_MODEL", "missing-model")
    monkeypatch.setattr(gemini, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini.genai, "Client", create_client)
    monkeypatch.setattr(
        gemini.CommonGPTTranslator,
        "__init__",
        lambda self, config_key: setattr(self, "logger", FakeLogger()),
    )

    translator = gemini.GeminiTranslator()

    assert translator.model == "gemini-2.0-flash"


@pytest.mark.asyncio
async def test_translate_uses_google_fallback_for_gemini_request_errors(monkeypatch):
    fallback_call = {}

    class FakeGoogleTranslator:
        def __init__(self):
            self.client = SimpleNamespace(aclose=self.aclose)

        async def translate(self, from_lang, to_lang, queries):
            fallback_call["args"] = (from_lang, to_lang, queries)
            return ["Halo"]

        async def aclose(self):
            fallback_call["closed"] = True

    async def fail_request(to_lang, prompt):
        raise gemini._GeminiRequestError("Gemini request failed")

    translator = make_translator(None)
    translator.config = None
    translator.token_count = 0
    translator.token_count_last = 0
    translator._assemble_prompts = lambda from_lang, to_lang, queries: iter(
        [("prompt", len(queries))]
    )
    translator._request_translation = fail_request
    monkeypatch.setattr(gemini, "GoogleTranslator", FakeGoogleTranslator)

    result = await translator._translate(
        "Japanese",
        "Indonesian",
        ["Hello"],
    )

    assert result == ["Halo"]
    assert fallback_call["args"] == ("JPN", "IND", ["Hello"])
    assert fallback_call["closed"] is True


@pytest.mark.asyncio
async def test_google_adapter_uses_googletrans_client(monkeypatch):
    class FakeGoogleClient:
        async def translate(self, queries, dest, src):
            assert (queries, dest, src) == (["Hello"], "id", "ja")
            return [SimpleNamespace(text="Halo")]

        async def aclose(self):
            pass

    monkeypatch.setattr(
        google,
        "GoogleTransClient",
        lambda **kwargs: FakeGoogleClient(),
    )
    translator = google.GoogleTranslator()

    assert await translator.translate("JPN", "IND", ["Hello"]) == ["Halo"]
    await translator.unload()


@pytest.mark.asyncio
async def test_generate_content_retries_rate_limit_at_most_twice():
    attempts = 0
    response = object()

    async def generate_content(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise genai.errors.APIError(429, {"message": "rate limited"})
        return response

    translator = make_translator(generate_content)

    assert await translator._generate_content(model="test-model") is response
    assert attempts == 3


@pytest.mark.asyncio
async def test_generate_content_timeout_cancels_call(monkeypatch):
    cancelled = asyncio.Event()

    async def generate_content(**kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(gemini, "_GEMINI_REQUEST_TIMEOUT", 0.01)
    translator = make_translator(generate_content)

    with pytest.raises(asyncio.TimeoutError):
        await translator._generate_content(model="test-model")

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_generate_content_surfaces_non_rate_limit_failure():
    async def generate_content(**kwargs):
        raise ConnectionError("connection failed")

    translator = make_translator(generate_content)

    with pytest.raises(gemini._GeminiRequestError, match="connection failed"):
        await translator._generate_content(model="test-model")
