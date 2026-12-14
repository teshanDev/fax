"""Normalization, HTML stripping, URL canonicalization, and hashing helpers."""

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import hashlib
import re
from time import struct_time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from bs4 import BeautifulSoup

_TRACKING_PARAMS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
}
_WHITESPACE_RE = re.compile(r"\s+")


def canonicalize_url(raw_url: str) -> str:
    """Normalize a URL and strip common tracking query parameters and fragments."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    parts = urlsplit(cleaned)
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    normalized_path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            normalized_path,
            urlencode(query_pairs, doseq=True),
            "",
        )
    )


def clean_text(raw_html_or_text: str | None, *, max_chars: int = 500) -> str:
    """Strip HTML tags, collapse whitespace, and bound length (no full-text storage)."""
    if not raw_html_or_text:
        return ""
    soup = BeautifulSoup(raw_html_or_text, "html.parser")
    text = _WHITESPACE_RE.sub(" ", soup.get_text(separator=" ", strip=True)).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def compute_raw_hash(title: str, snippet: str) -> str:
    """Compute a deterministic SHA-256 hash over normalized title + snippet."""
    norm_title = _WHITESPACE_RE.sub(" ", title.strip().lower())
    norm_snippet = _WHITESPACE_RE.sub(" ", snippet.strip().lower())
    payload = f"{norm_title}\n{norm_snippet}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_datetime(value: str | int | float | struct_time | None) -> datetime | None:
    """Parse common RSS, ISO-8601, epoch, or struct_time timestamps to UTC."""
    if value is None:
        return None
    if isinstance(value, struct_time):
        return datetime(
            value.tm_year,
            value.tm_mon,
            value.tm_mday,
            value.tm_hour,
            value.tm_min,
            value.tm_sec,
            tzinfo=UTC,
        )
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1_000_000_000_000:
            ts /= 1000.0
        return datetime.fromtimestamp(ts, tz=UTC)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            pass
        try:
            dt = parsedate_to_datetime(raw)
            return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        except (TypeError, ValueError):
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d.%m.%Y", "%d %b %Y", "%d %B %Y"):
            try:
                return datetime.strptime(raw, fmt).replace(tzinfo=UTC)
            except ValueError:
                continue
    return None
