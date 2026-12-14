"""Token pricing loader backed by backend/llm_pricing.yaml."""

from dataclasses import dataclass
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD price per 1,000,000 input and output tokens."""

    input_per_1m: float | None
    output_per_1m: float | None


class PricingCatalog:
    """Looks up token costs from YAML without hardcoding model prices in code."""

    def __init__(self, entries: dict[str, dict[str, ModelPricing]]) -> None:
        self._entries = entries
        self._warned_missing: set[tuple[str, str]] = set()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PricingCatalog":
        """Load provider/model token pricing from a YAML file."""
        file_path = Path(path)
        if not file_path.is_absolute():
            backend_root = Path(__file__).resolve().parents[2]
            candidate = backend_root / file_path
            if candidate.exists():
                file_path = candidate

        if not file_path.exists():
            logger.warning("LLM pricing file not found at %s; cost estimates default to 0.0", file_path)
            return cls({})

        raw = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
        providers_raw = raw.get("providers") or {}
        entries: dict[str, dict[str, ModelPricing]] = {}

        for provider_name, models_raw in providers_raw.items():
            if not isinstance(models_raw, dict):
                continue
            model_map: dict[str, ModelPricing] = {}
            for model_name, price_raw in models_raw.items():
                if not isinstance(price_raw, dict):
                    continue
                in_price = price_raw.get("input_per_1m")
                out_price = price_raw.get("output_per_1m")
                model_map[str(model_name)] = ModelPricing(
                    input_per_1m=float(in_price) if in_price is not None else None,
                    output_per_1m=float(out_price) if out_price is not None else None,
                )
            entries[str(provider_name).lower()] = model_map

        return cls(entries)

    def get_pricing(self, provider: str, model: str) -> ModelPricing | None:
        """Return pricing entry for (provider, model), if present."""
        return self._entries.get(provider.lower(), {}).get(model)

    def estimate_cost_usd(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        """Compute estimated USD cost for a single LLM or embedding call."""
        pricing = self.get_pricing(provider, model)
        if pricing is None or (pricing.input_per_1m is None and pricing.output_per_1m is None):
            key = (provider.lower(), model)
            if key not in self._warned_missing:
                self._warned_missing.add(key)
                logger.warning(
                    "No complete pricing configured for %s/%s in llm_pricing.yaml; estimating $0.00",
                    provider,
                    model,
                )
            return 0.0

        input_rate = pricing.input_per_1m or 0.0
        output_rate = pricing.output_per_1m or 0.0
        cost = (prompt_tokens / 1_000_000.0) * input_rate + (
            completion_tokens / 1_000_000.0
        ) * output_rate
        return round(cost, 8)
