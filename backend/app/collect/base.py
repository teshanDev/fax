"""Base source interface and shared HTTP session factory for collectors."""

from abc import ABC, abstractmethod

import requests

from app.collect.models import CollectedItem, SourceConfig

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def create_http_session() -> requests.Session:
    """Create a requests.Session configured with browser-compatible headers."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


class BaseSource(ABC):
    """Unified interface implemented by RSS, API, and site-specific scrapers."""

    def __init__(
        self,
        config: SourceConfig,
        *,
        session: requests.Session | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.config = config
        self._external_session = session
        self.timeout_seconds = timeout_seconds

    def _get_session(self) -> tuple[requests.Session, bool]:
        if self._external_session is not None:
            return self._external_session, False
        return create_http_session(), True

    @abstractmethod
    def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
        """Fetch and normalize items from this source."""
