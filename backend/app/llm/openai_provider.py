"""OpenAI provider implementation (default LLM & embedding provider)."""

import httpx
from pydantic import BaseModel

from app.llm.base import (
    LLMProvider,
    ProviderEmbeddingResult,
    ProviderStructuredResult,
    make_strict_json_schema,
)
from app.llm.exceptions import ConfigurationError, ProviderError
from app.llm.http_utils import post_json


class OpenAIProvider(LLMProvider):
    """OpenAI REST API provider using structured JSON-schema outputs."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._external_client = client

    def _require_key(self) -> str:
        if not self._api_key:
            raise ConfigurationError("OPENAI_API_KEY is not configured")
        return self._api_key

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._require_key()}",
            "Content-Type": "application/json",
        }

    async def _post(self, path: str, payload: dict) -> dict:
        url = f"{self._base_url}{path}"
        if self._external_client is not None:
            return await post_json(
                self._external_client,
                provider=self.name,
                url=url,
                headers=self._headers(),
                payload=payload,
            )
        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            return await post_json(
                client,
                provider=self.name,
                url=url,
                headers=self._headers(),
                payload=payload,
            )

    async def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_input: str,
        schema_model: type[BaseModel],
        temperature: float = 0.0,
    ) -> ProviderStructuredResult:
        """Call OpenAI Chat Completions with strict JSON-schema response_format."""
        payload = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_model.__name__,
                    "strict": True,
                    "schema": make_strict_json_schema(schema_model),
                },
            },
        }
        data = await self._post("/chat/completions", payload)

        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(self.name, "Response contained no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise ProviderError(self.name, "Response message contained no text content")

        usage = data.get("usage") or {}
        return ProviderStructuredResult(
            raw_text=content,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            provider=self.name,
            model=model,
        )

    async def embed(
        self,
        *,
        model: str,
        texts: list[str],
        dimensions: int,
    ) -> ProviderEmbeddingResult:
        """Call OpenAI Embeddings API with explicit output dimensions."""
        payload = {
            "model": model,
            "input": texts,
            "dimensions": dimensions,
        }
        data = await self._post("/embeddings", payload)

        items = sorted(data.get("data") or [], key=lambda item: int(item.get("index", 0)))
        vectors = [list(map(float, item["embedding"])) for item in items]
        if len(vectors) != len(texts):
            raise ProviderError(
                self.name,
                f"Expected {len(texts)} embeddings, got {len(vectors)}",
            )
        for vec in vectors:
            if len(vec) != dimensions:
                raise ProviderError(
                    self.name,
                    f"OpenAI embedding output size {len(vec)} does not fit pgvector column dimension {dimensions}",
                )

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
        return ProviderEmbeddingResult(
            vectors=vectors,
            prompt_tokens=prompt_tokens,
            provider=self.name,
            model=model,
        )
