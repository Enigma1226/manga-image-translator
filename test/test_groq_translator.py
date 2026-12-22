from types import SimpleNamespace

import pytest

import manga_translator.manga_translator as manga_translator_module
from manga_translator.config import Renderer
from manga_translator.translators import groq as groq_translator


class FakeGroqClient:
    def __init__(self, api_key):
        self.api_key = api_key
        self.response_content = ""
        self.request_model = None
        self.request_messages = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create_completion)
        )

    async def create_completion(self, **kwargs):
        self.request_model = kwargs["model"]
        self.request_messages = kwargs["messages"]
        return SimpleNamespace(
            usage=SimpleNamespace(total_tokens=5),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.response_content)
                )
            ],
        )


def test_groq_model_uses_environment_default(monkeypatch):
    client = FakeGroqClient("test-key")
    monkeypatch.setattr(groq_translator.groq, "AsyncGroq", lambda **kwargs: client)
    monkeypatch.setattr(groq_translator, "GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    translator = groq_translator.GroqTranslator()

    assert translator.model == "openai/gpt-oss-20b"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("translated: Halo", "Halo"),
        ('Translated: "Halo"', "Halo"),
        ("terjemahan: 'Halo'", "Halo"),
        ('"Translated: Halo"', "Halo"),
        ('"Halo"', "Halo"),
    ],
)
async def test_groq_translation_cleans_prefix_and_quotes(
    monkeypatch,
    content,
    expected,
):
    client = FakeGroqClient("test-key")
    client.response_content = content
    monkeypatch.setattr(groq_translator.groq, "AsyncGroq", lambda **kwargs: client)
    monkeypatch.setattr(groq_translator, "GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    translator = groq_translator.GroqTranslator()

    result = await translator._request_translation("Indonesian", "Hello")

    assert result == expected
    assert client.request_model == "openai/gpt-oss-20b"
    instruction = 'Output ONLY the translated text without any "Translated:" prefix.'
    assert any(
        instruction in message["content"]
        for message in client.request_messages
        if message["role"] in ("system", "user")
    )


@pytest.mark.asyncio
async def test_groq_translate_cleans_each_dialogue_item():
    class FakeLogger:
        def debug(self, message):
            pass

        def info(self, message):
            pass

    translator = object.__new__(groq_translator.GroqTranslator)
    translator.logger = FakeLogger()
    translator.token_count = 0
    translator.token_count_last = 0
    responses = iter([
        "<|1|>Translated: Halo",
        "<think>internal note</think><|2|>terjemahan: Selamat pagi",
        "<3>translation: Sampai jumpa",
    ])

    async def get_response(to_lang, prompt):
        return next(responses)

    translator._request_translation = get_response

    result = await translator._translate(
        "Japanese",
        "Indonesian",
        ["hello", "good morning", "goodbye"],
    )

    assert result == ["Halo", "Selamat pagi", "Sampai jumpa"]


@pytest.mark.asyncio
async def test_rendering_cleans_translation_prefix_from_each_region(monkeypatch):
    translator = object.__new__(manga_translator_module.MangaTranslator)
    translator._model_usage_timestamps = {}
    translator.font_path = None

    ctx = SimpleNamespace(
        text_regions=[
            SimpleNamespace(translation="  <|1|>Translated: Halo"),
            SimpleNamespace(translation="terjemahan: Selamat pagi"),
            SimpleNamespace(translation=""),
        ],
        img_inpainted=object(),
        img_rgb=object(),
        render_mask=object(),
    )
    render_config = SimpleNamespace(
        renderer=Renderer.default,
        font_size=12,
        font_size_offset=0,
        font_size_minimum=8,
        no_hyphenation=False,
        line_spacing=1.0,
        disable_font_border=False,
    )
    rendered_regions = []

    async def render_text(image, regions, *args):
        rendered_regions.extend(regions)
        return "rendered"

    monkeypatch.setattr(manga_translator_module, "dispatch_rendering", render_text)

    result = await translator._run_text_rendering(
        SimpleNamespace(render=render_config),
        ctx,
    )

    assert result == "rendered"
    assert [region.translation for region in rendered_regions] == [
        "Halo",
        "Selamat pagi",
        "",
    ]
