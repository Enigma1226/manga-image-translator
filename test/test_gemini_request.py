import asyncio
import threading
from types import SimpleNamespace

import pytest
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
        models=SimpleNamespace(generate_content=generate_content)
    )
    translator.logger = FakeLogger()
    translator.safety_settings = [
        {"category": category, "threshold": "BLOCK_NONE"}
        for category in (
            "HARM_CATEGORY_HARASSMENT",
            "HARM_CATEGORY_HATE_SPEECH",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "HARM_CATEGORY_DANGEROUS_CONTENT",
        )
    ]
    return translator


def test_translator_uses_model_from_environment(monkeypatch):
    client = SimpleNamespace()
    config_keys = []

    def create_client(**kwargs):
        assert kwargs["http_options"]["retry_options"] == {"attempts": 1}
        assert kwargs["http_options"]["timeout"] == 2500
        return client

    monkeypatch.setenv("GEMINI_MODEL", "gemini-flash-lite-latest")
    monkeypatch.setattr(gemini, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini.genai, "Client", create_client)
    monkeypatch.setattr(
        gemini.CommonGPTTranslator,
        "__init__",
        lambda self, config_key: (
            config_keys.append(config_key),
            setattr(self, "logger", FakeLogger()),
        ),
    )

    translator = gemini.GeminiTranslator()

    assert translator.model == "gemini-flash-lite-latest"
    assert config_keys == ["gemini.gemini-flash-lite-latest"]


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
async def test_generate_content_tries_fast_models_once_each(monkeypatch):
    models = []
    response = object()

    def generate_content(**kwargs):
        models.append(kwargs["model"])
        assert kwargs["contents"] == "prompt"
        assert kwargs["config"].temperature == 0.3
        if len(models) == 1:
            raise genai.errors.APIError(503, {"message": "unavailable"})
        return response

    translator = make_translator(generate_content)
    translator.model = "stale-model"

    result = await translator._generate_content("prompt")

    assert result is response
    assert models == gemini._GEMINI_FAST_MODELS


@pytest.mark.asyncio
async def test_generate_content_timeout_returns_without_waiting_for_worker(monkeypatch):
    started = []
    release = threading.Event()
    finished = []
    both_started = threading.Event()
    both_finished = threading.Event()

    def generate_content(**kwargs):
        started.append(kwargs["model"])
        if len(started) == len(gemini._GEMINI_FAST_MODELS):
            both_started.set()
        try:
            release.wait()
        finally:
            finished.append(kwargs["model"])
            if len(finished) == len(gemini._GEMINI_FAST_MODELS):
                both_finished.set()

    monkeypatch.setattr(gemini, "_GEMINI_REQUEST_TIMEOUT", 0.01)
    translator = make_translator(generate_content)

    with pytest.raises(asyncio.TimeoutError):
        await translator._generate_content("prompt")

    assert await asyncio.to_thread(both_started.wait, 1)
    assert started == gemini._GEMINI_FAST_MODELS
    release.set()
    assert await asyncio.to_thread(both_finished.wait, 1)
    assert finished == gemini._GEMINI_FAST_MODELS


@pytest.mark.asyncio
async def test_generate_content_surfaces_non_rate_limit_failure():
    def generate_content(**kwargs):
        raise ConnectionError("connection failed")

    translator = make_translator(generate_content)

    with pytest.raises(gemini._GeminiRequestError, match="connection failed"):
        await translator._generate_content("prompt")
