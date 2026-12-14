"""Source registry loader backed by backend/sources.yaml."""

from pathlib import Path

import yaml

from app.collect.models import SourceConfig


def load_sources(path: str | Path) -> list[SourceConfig]:
    """Load and validate source definitions from YAML."""
    file_path = Path(path)
    if not file_path.is_absolute():
        backend_root = Path(__file__).resolve().parents[2]
        candidate = backend_root / file_path
        if candidate.exists():
            file_path = candidate

    if not file_path.exists():
        raise FileNotFoundError(f"Sources registry file not found: {file_path}")

    raw = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
    entries = raw.get("sources") or []
    return [SourceConfig.model_validate(entry) for entry in entries]
