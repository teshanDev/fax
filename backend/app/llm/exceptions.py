"""Exceptions raised by the FAX LLM subsystem."""


class LLMError(Exception):
    """Base exception for all LLM and embedding errors."""


class ConfigurationError(LLMError):
    """Raised when required provider, model, or pricing config is missing."""


class BudgetExceededError(LLMError):
    """Raised when daily or monthly LLM spend reaches the configured ceiling."""

    def __init__(self, period: str, spent_usd: float, limit_usd: float) -> None:
        self.period = period
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd
        super().__init__(
            f"{period.capitalize()} LLM budget exceeded: "
            f"${spent_usd:.6f} spent >= ${limit_usd:.6f} limit"
        )


class ProviderTransientError(LLMError):
    """Retryable upstream provider error (HTTP 429, 5xx, or network failure)."""

    def __init__(
        self,
        provider: str,
        status_code: int | None,
        detail: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        self.detail = detail
        self.retry_after_seconds = retry_after_seconds
        code_part = f"HTTP {status_code}" if status_code is not None else "network error"
        super().__init__(f"{provider} transient failure ({code_part}): {detail}")


class ProviderError(LLMError):
    """Non-retryable upstream provider failure."""

    def __init__(self, provider: str, detail: str, status_code: int | None = None) -> None:
        self.provider = provider
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"{provider} error: {detail}")


class InvalidStructuredOutputError(LLMError):
    """Raised when LLM output fails JSON/Pydantic validation after retry."""
