"""Shared safe HTTP request helper for LLM providers (never logs API keys)."""

from typing import Any

import httpx

from app.llm.exceptions import ProviderError, ProviderTransientError


async def post_json(
    client: httpx.AsyncClient,
    *,
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Send a JSON POST request and map 429/5xx/network errors to ProviderTransientError."""
    try:
        response = await client.post(url, headers=headers, json=payload)
    except httpx.RequestError as exc:
        raise ProviderTransientError(provider, None, type(exc).__name__) from exc

    if response.status_code == 429 or response.status_code >= 500:
        detail = _extract_safe_error_detail(response)
        retry_after = _extract_retry_after_seconds(response)
        raise ProviderTransientError(
            provider,
            response.status_code,
            detail,
            retry_after_seconds=retry_after,
        )

    if response.status_code >= 400:
        detail = _extract_safe_error_detail(response)
        raise ProviderError(provider, detail, status_code=response.status_code)

    data = response.json()
    if not isinstance(data, dict):
        raise ProviderError(provider, "Unexpected non-object JSON response")
    return data


def _extract_safe_error_detail(response: httpx.Response) -> str:
    """Extract only safe error text without headers or request credentials."""
    try:
        body = response.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])[:300]
            if isinstance(err, str):
                return err[:300]
    except ValueError:
        pass
    return f"HTTP {response.status_code}"


def _extract_retry_after_seconds(response: httpx.Response) -> float | None:
    """Parse numeric Retry-After header or Gemini RetryInfo.retryDelay into seconds."""
    header_val = response.headers.get("retry-after")
    if header_val:
        try:
            parsed = float(header_val.strip())
            if parsed > 0:
                return min(120.0, parsed)
        except ValueError:
            pass

    try:
        body = response.json()
        if isinstance(body, dict):
            err = body.get("error")
            details = err.get("details") if isinstance(err, dict) else None
            if isinstance(details, list):
                for item in details:
                    if isinstance(item, dict) and isinstance(item.get("retryDelay"), str):
                        raw_delay = item["retryDelay"].strip().rstrip("s")
                        parsed = float(raw_delay)
                        if parsed > 0:
                            return min(120.0, parsed)
    except (ValueError, TypeError):
        pass
    return None
