"""Provider-agnostic LLM & embedding layer for FAX."""

from app.llm.base import (
    LLMProvider,
    ModelTier,
    ProviderEmbeddingResult,
    ProviderStructuredResult,
)
from app.llm.exceptions import (
    BudgetExceededError,
    ConfigurationError,
    InvalidStructuredOutputError,
    LLMError,
    ProviderError,
    ProviderTransientError,
)
from app.llm.gemini_provider import GeminiProvider
from app.llm.openai_provider import OpenAIProvider
from app.llm.pricing import ModelPricing, PricingCatalog
from app.llm.repository import LLMRepository, StageUsageSummary, UsageReport
from app.llm.service import LLMResult, LLMService, compute_cache_key, get_llm_service

__all__ = [
    "BudgetExceededError",
    "ConfigurationError",
    "GeminiProvider",
    "InvalidStructuredOutputError",
    "LLMError",
    "LLMProvider",
    "LLMRepository",
    "LLMResult",
    "LLMService",
    "ModelPricing",
    "ModelTier",
    "OpenAIProvider",
    "PricingCatalog",
    "ProviderEmbeddingResult",
    "ProviderError",
    "ProviderStructuredResult",
    "ProviderTransientError",
    "StageUsageSummary",
    "UsageReport",
    "compute_cache_key",
    "get_llm_service",
]
