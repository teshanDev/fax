"""Provider-agnostic LLM and embedding interface."""

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class ModelTier(StrEnum):
    """Logical model tiers resolved from environment variables."""

    CHEAP = "cheap"
    MID = "mid"
    STRONG = "strong"


@dataclass(frozen=True, slots=True)
class ProviderStructuredResult:
    """Raw structured response returned by a provider."""

    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class ProviderEmbeddingResult:
    """Embedding vectors and token usage returned by a provider."""

    vectors: list[list[float]]
    prompt_tokens: int
    provider: str
    model: str


def make_strict_json_schema(schema_model: type[BaseModel]) -> dict[str, Any]:
    """Generate a JSON schema compatible with strict structured output modes."""
    schema = deepcopy(schema_model.model_json_schema())
    _enforce_strict_objects(schema)
    return schema


def _enforce_strict_objects(node: Any) -> None:
    if isinstance(node, dict):
        if node.get("type") == "object" or "properties" in node:
            node.setdefault("additionalProperties", False)
            props = node.get("properties")
            if isinstance(props, dict):
                node["required"] = list(props.keys())
        for value in node.values():
            _enforce_strict_objects(value)
    elif isinstance(node, list):
        for item in node:
            _enforce_strict_objects(item)


class LLMProvider(ABC):
    """Abstract interface implemented by OpenAI, Gemini, and test fakes."""

    name: str

    @abstractmethod
    async def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_input: str,
        schema_model: type[BaseModel],
        temperature: float = 0.0,
    ) -> ProviderStructuredResult:
        """Generate a JSON response adhering to `schema_model`."""

    @abstractmethod
    async def embed(
        self,
        *,
        model: str,
        texts: list[str],
        dimensions: int,
    ) -> ProviderEmbeddingResult:
        """Generate dense vector embeddings for `texts` with `dimensions`."""
