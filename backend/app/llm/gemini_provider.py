"""Google Gemini provider implementation (free-tier fallback provider)."""

import httpx
from pydantic import BaseModel

from app.llm.base import LLMProvider, ProviderEmbeddingResult, ProviderStructuredResult
from app.llm.exceptions import ConfigurationError, ProviderError
from app.llm.http_utils import post_json


class GeminiProvider(LLMProvider):
    """Gemini REST API provider passing key via header (never URL query params)."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._external_client = client

    def _require_key(self) -> str:
        if not self._api_key:
            raise ConfigurationError("GEMINI_API_KEY is not configured")
        return self._api_key

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._require_key(),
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
        """Call Gemini generateContent with JSON response schema."""
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_input}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema_model.model_json_schema(),
            },
        }
        data = await self._post(f"/models/{model}:generateContent", payload)

        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(self.name, "Response contained no candidates")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
        if not text:
            raise ProviderError(self.name, "Response candidate contained no text")

        usage = data.get("usageMetadata") or {}
        return ProviderStructuredResult(
            raw_text=text,
            prompt_tokens=int(usage.get("promptTokenCount") or 0),
            completion_tokens=int(usage.get("candidatesTokenCount") or 0),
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
        """Call Gemini batchEmbedContents with explicit outputDimensionality."""
        requests = [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": dimensions,
            }
            for text in texts
        ]
        data = await self._post(f"/models/{model}:batchEmbedContents", {"requests": requests})

        embeddings_raw = data.get("embeddings") or []
        vectors = [list(map(float, item["values"])) for item in embeddings_raw]
        if len(vectors) != len(texts):
            raise ProviderError(
                self.name,
                f"Expected {len(texts)} embeddings, got {len(vectors)}",
            )
        for vec in vectors:
            if len(vec) != dimensions:
                raise ProviderError(
                    self.name,
                    f"Gemini embedding output size {len(vec)} does not fit pgvector column dimension {dimensions}",
                )

        return ProviderEmbeddingResult(
            vectors=vectors,
            prompt_tokens=0,
            provider=self.name,
            model=model,
        )
