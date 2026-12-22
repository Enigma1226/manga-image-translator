import asyncio
import io
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from PIL import Image

from server import main


class FakeRequest:
    headers = {"content-type": "application/octet-stream"}

    def __init__(self, image_data):
        self.image_data = image_data

    async def body(self):
        return self.image_data


def make_image_data():
    image = Image.new("RGB", (150, 150))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_imagetrans_retries_worker_method_busy(monkeypatch):
    attempts = 0
    delays = []

    async def get_ctx(req, config, image_data):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise HTTPException(
                status_code=500,
                detail='Translation failed: 429: {"detail":"some Method is already being executed."}',
            )
        return SimpleNamespace(result=None, text_regions=[])

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(main, "get_ctx", get_ctx)
    monkeypatch.setattr(main, "asyncio", SimpleNamespace(sleep=sleep))

    response = await main.translate_imagetrans(FakeRequest(make_image_data()))

    assert response["success"] is True
    assert attempts == 3
    assert delays == [main.IMAGETRANS_RETRY_DELAY_SECONDS] * 2


@pytest.mark.asyncio
async def test_imagetrans_serializes_concurrent_translations(monkeypatch):
    active_requests = 0
    max_active_requests = 0

    async def get_ctx(req, config, image_data):
        nonlocal active_requests, max_active_requests
        active_requests += 1
        max_active_requests = max(max_active_requests, active_requests)
        await asyncio.sleep(0.01)
        active_requests -= 1
        return SimpleNamespace(result=None, text_regions=[])

    monkeypatch.setattr(main, "get_ctx", get_ctx)
    request = FakeRequest(make_image_data())

    await asyncio.gather(
        main.translate_imagetrans(request),
        main.translate_imagetrans(request),
    )

    assert max_active_requests == 1
