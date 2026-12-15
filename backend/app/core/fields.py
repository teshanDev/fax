"""Canonical field definitions and field_hint mappings shared across pipeline layers."""

CANONICAL_FIELDS: tuple[str, ...] = ("tech", "lk_legal_econ", "stocks", "global_econ")

FIELD_HINT_MAP: dict[str, str] = {
    "tech": "tech",
    "sri_lanka_legal_economic": "lk_legal_econ",
    "lk_legal_econ": "lk_legal_econ",
    "markets": "stocks",
    "stocks": "stocks",
    "global_economics": "global_econ",
    "global_econ": "global_econ",
}
