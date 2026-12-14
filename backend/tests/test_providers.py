"""HTTP transport tests for OpenAIProvider and GeminiProvider (no live API calls)."""

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

from app.llm.exceptions import ProviderError, ProviderTransientError
from app.llm.gemini_provider import GeminiProvider
from app.llm.openai_provider import OpenAIProvider


class SampleOut(BaseModel):
    label: str
    score: int


def test_openai_provider_payload_and_error_safety() -> None:
    async def run() -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"label":"tech","score":9}'}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAIProvider(api_key="sk-test-123", client=client)
            res = await provider.generate_structured(
                model="test-openai-model",
                system_prompt="sys",
                user_input="usr",
                schema_model=SampleOut,
            )

        assert res.raw_text == '{"label":"tech","score":9}'
        assert res.prompt_tokens == 12
        assert res.completion_tokens == 4
        assert captured["auth"] == "Bearer sk-test-123"
        assert captured["body"]["response_format"]["type"] == "json_schema"
        assert captured["body"]["response_format"]["json_schema"]["strict"] is True
        assert captured["body"]["response_format"]["json_schema"]["schema"]["additionalProperties"] is False

        def handler_429(_: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"error": {"message": "Rate limit hit"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_429)) as client:
            provider = OpenAIProvider(api_key="sk-test-secret-xyz", client=client)
            with pytest.raises(ProviderTransientError) as exc_info:
                await provider.generate_structured(
                    model="test-openai-model",
                    system_prompt="sys",
                    user_input="usr",
                    schema_model=SampleOut,
                )
            assert exc_info.value.status_code == 429
            assert "sk-test-secret-xyz" not in str(exc_info.value)

    asyncio.run(run())


def test_gemini_provider_uses_header_not_query_param() -> None:
    async def run() -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["header_key"] = request.headers.get("x-goog-api-key")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": '{"label":"econ","score":7}'}]}}],
                    "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 5},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = GeminiProvider(api_key="gm-test-secret-abc", client=client)
            res = await provider.generate_structured(
                model="test-gemini-model",
                system_prompt="sys",
                user_input="usr",
                schema_model=SampleOut,
            )

        assert res.raw_text == '{"label":"econ","score":7}'
        assert res.prompt_tokens == 15
        assert res.completion_tokens == 5
        assert captured["header_key"] == "gm-test-secret-abc"
        assert "gm-test-secret-abc" not in captured["url"]
        assert "key=" not in captured["url"]
        assert captured["body"]["generationConfig"]["responseMimeType"] == "application/json"

    asyncio.run(run())


def test_gemini_embed_validates_output_dimension_against_pgvector_column() -> None:
    async def run() -> None:
        captured: dict = {}

        def ok_handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [0.1, 0.2, 0.3, 0.4]}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
            provider = GeminiProvider(api_key="gm-test-secret", client=client)
            res = await provider.embed(
                model="gemini-embedding-2",
                texts=["hello"],
                dimensions=4,
            )

        assert res.vectors == [[0.1, 0.2, 0.3, 0.4]]
        assert captured["body"]["requests"][0]["outputDimensionality"] == 4

        def mismatch_handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [0.1, 0.2]}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(mismatch_handler)) as client:
            provider = GeminiProvider(api_key="gm-test-secret", client=client)
            with pytest.raises(ProviderError, match="does not fit pgvector column dimension 4"):
                await provider.embed(
                    model="gemini-embedding-2",
                    texts=["hello"],
                    dimensions=4,
                )

        def retry_delay_429(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": "Resource exhausted",
                        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "14s"}],
                    }
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(retry_delay_429)) as client:
            provider = GeminiProvider(api_key="gm-test-secret", client=client)
            with pytest.raises(ProviderTransientError) as exc_info:
                await provider.generate_structured(
                    model="gemini-3.5-flash-lite",
                    system_prompt="sys",
                    user_input="usr",
                    schema_model=SampleOut,
                )
            assert exc_info.value.status_code == 429
            assert exc_info.value.retry_after_seconds == pytest.approx(14.0)

    asyncio.run(run())
