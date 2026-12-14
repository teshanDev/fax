"""Site-specific HTML scrapers (requests + BeautifulSoup) behind BaseSource."""

from abc import abstractmethod
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, Tag

from app.collect.base import BaseSource
from app.collect.models import CollectedItem
from app.collect.normalize import canonicalize_url, clean_text, compute_raw_hash, parse_datetime


class BaseScraper(BaseSource):
    """Shared HTML fetching and safe element parsing base for site scrapers."""

    def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
        known_urls = existing_urls or set()
        session, should_close = self._get_session()
        try:
            response = session.get(self.config.url, timeout=self.timeout_seconds)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
        finally:
            if should_close:
                session.close()
        return self._parse_soup(soup, known_urls)

    @abstractmethod
    def _parse_soup(self, soup: BeautifulSoup, known_urls: set[str]) -> list[CollectedItem]:
        """Extract normalized CollectedItem instances from parsed HTML."""

    def _build_item(
        self,
        *,
        href: str,
        title: str,
        snippet: str = "",
        published_raw: str | None = None,
        known_urls: set[str],
    ) -> CollectedItem | None:
        absolute_url = urljoin(self.config.url, href)
        url = canonicalize_url(absolute_url)
        clean_title = clean_text(title, max_chars=500)
        clean_snip = clean_text(snippet, max_chars=500)
        if not url or url in known_urls or len(clean_title) < 8:
            return None
        return CollectedItem(
            url=url,
            title=clean_title,
            snippet=clean_snip,
            published_at=parse_datetime(published_raw),
            raw_hash=compute_raw_hash(clean_title, clean_snip),
        )

    def _parse_card_selector(
        self,
        soup: BeautifulSoup,
        selector: str,
        known_urls: set[str],
    ) -> list[CollectedItem]:
        items: list[CollectedItem] = []
        seen: set[str] = set()
        for node in soup.select(selector):
            link = node if node.name == "a" else node.find("a", href=True)
            if not isinstance(link, Tag):
                continue
            href = str(link.get("href") or "")
            snippet_el = node.find("p") if node.name != "a" else None
            item = self._build_item(
                href=href,
                title=link.get_text(" ", strip=True),
                snippet=snippet_el.get_text(" ", strip=True) if isinstance(snippet_el, Tag) else "",
                known_urls=known_urls | seen,
            )
            if item is not None:
                seen.add(item.url)
                items.append(item)
        return items[:30]


def _extract_sibling_snippet(anchor: Tag) -> str:
    parent = anchor.parent
    if not isinstance(parent, Tag):
        return ""
    container = parent.parent if isinstance(parent.parent, Tag) else parent
    paragraph = container.find("p")
    if isinstance(paragraph, Tag):
        return paragraph.get_text(" ", strip=True)
    return ""


class DailyFTScraper(BaseScraper):
    """Scraper for Daily FT (ft.lk/business)."""

    def _parse_soup(self, soup: BeautifulSoup, known_urls: set[str]) -> list[CollectedItem]:
        items: list[CollectedItem] = []
        seen: set[str] = set()
        for link in soup.select("a[href]"):
            href = str(link.get("href") or "")
            parsed = urlsplit(urljoin(self.config.url, href))
            if "ft.lk" not in parsed.netloc or parsed.path.count("/") < 2:
                continue
            if any(skip in parsed.path.lower() for skip in ("/category/", "/tag/", "/author/")):
                continue
            title_el = link.find(["h1", "h2", "h3", "h4"]) or link
            item = self._build_item(
                href=href,
                title=title_el.get_text(" ", strip=True),
                snippet=_extract_sibling_snippet(link),
                known_urls=known_urls | seen,
            )
            if item is not None:
                seen.add(item.url)
                items.append(item)
        return items[:30]


class DailyMirrorScraper(BaseScraper):
    """Scraper for Daily Mirror Business (dailymirror.lk/business)."""

    def _parse_soup(self, soup: BeautifulSoup, known_urls: set[str]) -> list[CollectedItem]:
        items: list[CollectedItem] = []
        seen: set[str] = set()
        for link in soup.select("a[href]"):
            href = str(link.get("href") or "")
            parsed = urlsplit(urljoin(self.config.url, href))
            if "dailymirror.lk" not in parsed.netloc:
                continue
            if "/business" not in parsed.path.lower() and "/breaking-news" not in parsed.path.lower():
                continue
            if parsed.path.rstrip("/") == "/business":
                continue
            title_el = link.find(["h1", "h2", "h3", "h4", "h5"]) or link
            item = self._build_item(
                href=href,
                title=title_el.get_text(" ", strip=True),
                snippet=_extract_sibling_snippet(link),
                known_urls=known_urls | seen,
            )
            if item is not None:
                seen.add(item.url)
                items.append(item)
        return items[:30]


class CBSLPressReleasesScraper(BaseScraper):
    """Scraper for Central Bank of Sri Lanka press releases (cbsl.gov.lk)."""

    _PRIORITY_SUBPATHS = (
        "/en/press/press-releases/monetary-policy-review",
        "/en/press/press-releases/government-securities",
        "/en/press/press-releases/external-sector-performance",
        "/en/press/press-releases/open-market-operations",
    )

    def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
        known_urls = existing_urls or set()
        session, should_close = self._get_session()
        try:
            response = session.get(self.config.url, timeout=self.timeout_seconds)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            items = self._parse_soup(soup, known_urls)
            if items:
                return items

            # The hub page (/en/press/press-releases) links to category listings; crawl top categories
            seen_urls = set(known_urls)
            for subpath in self._PRIORITY_SUBPATHS:
                sub_url = urljoin(self.config.url, subpath)
                sub_resp = session.get(sub_url, timeout=self.timeout_seconds)
                if sub_resp.status_code != 200:
                    continue
                sub_soup = BeautifulSoup(sub_resp.text, "html.parser")
                for item in self._parse_soup(sub_soup, seen_urls):
                    seen_urls.add(item.url)
                    items.append(item)
            return items[:30]
        finally:
            if should_close:
                session.close()

    def _parse_soup(self, soup: BeautifulSoup, known_urls: set[str]) -> list[CollectedItem]:
        items: list[CollectedItem] = []
        seen: set[str] = set()
        rows = soup.select(".views-row, table tbody tr, .view-content li")

        for node in rows:
            link = node if node.name == "a" else node.find("a", href=True)
            if not isinstance(link, Tag):
                continue
            href = str(link.get("href") or "")
            if not href or href.startswith("#"):
                continue
            date_node = (
                node.find(["time", "span"], class_=lambda c: c and "date" in c.lower())
                if isinstance(node, Tag)
                else None
            )
            date_text = date_node.get_text(" ", strip=True) if isinstance(date_node, Tag) else None
            if not date_text:
                row_text = node.get_text(" ", strip=True)
                first_token = row_text.split(" ", 1)[0] if row_text else ""
                if len(first_token) == 10 and first_token.count(".") == 2:
                    date_text = first_token
            snippet_node = node.find("p") if isinstance(node, Tag) else None
            snippet_text = snippet_node.get_text(" ", strip=True) if isinstance(snippet_node, Tag) else ""

            item = self._build_item(
                href=href,
                title=link.get_text(" ", strip=True),
                snippet=snippet_text,
                published_raw=date_text,
                known_urls=known_urls | seen,
            )
            if item is not None:
                seen.add(item.url)
                items.append(item)
        return items[:30]


class EconomyNextScraper(BaseScraper):
    """Fallback HTML scraper for EconomyNext (economynext.com)."""

    def _parse_soup(self, soup: BeautifulSoup, known_urls: set[str]) -> list[CollectedItem]:
        return self._parse_card_selector(
            soup, "article, .story-card, h2 a[href], h3 a[href]", known_urls
        )


class NewswireScraper(BaseScraper):
    """Fallback HTML scraper for Newswire Sri Lanka (newswire.lk)."""

    def _parse_soup(self, soup: BeautifulSoup, known_urls: set[str]) -> list[CollectedItem]:
        return self._parse_card_selector(
            soup, "article, .post, h2 a[href], h3 a[href]", known_urls
        )


SCRAPER_ADAPTERS: dict[str, type[BaseScraper]] = {
    "daily_ft": DailyFTScraper,
    "daily_mirror": DailyMirrorScraper,
    "cbsl": CBSLPressReleasesScraper,
    "economynext": EconomyNextScraper,
    "newswire": NewswireScraper,
}
