"""Polite KnowYourMeme RSS, Popular catalog, Entry URL, and Search collectors."""

from __future__ import annotations

import html
import re
import time
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote_plus, urljoin

import httpx
from bs4 import BeautifulSoup

from meme_indexer.config import KYM_DELAY_SEC, REQUEST_TIMEOUT_SEC, USER_AGENT
from meme_indexer.taxonomy import (
    compress_usage_guide,
    extract_trigger_words,
    infer_match_modes,
    infer_pillars,
    slugify,
)

KYM_BASE = "https://knowyourmeme.com"
KYM_RSS_CONFIRMED = f"{KYM_BASE}/memes.rss"
KYM_RSS_NEWS = f"{KYM_BASE}/newsfeed.rss"

_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _clean_text(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _strip_kym_title(title: str) -> str:
    return re.sub(r"\s*\|\s*Know\s+Your\s+Meme\s*$", "", (title or "").strip(), flags=re.IGNORECASE).strip()


def _entry_from_fields(
    name: str,
    description: str,
    image_url: str,
    source_url: str,
    source_type: str,
    status: str,
    popularity_score: float,
) -> dict[str, Any]:
    clean_name = _strip_kym_title(name)
    pillars = infer_pillars(clean_name, description)
    return {
        "slug": slugify(clean_name),
        "name": clean_name,
        "aliases": [],
        "trigger_words": extract_trigger_words(clean_name),
        "match_modes": infer_match_modes(clean_name, description, pillars),
        "usage_guide": compress_usage_guide(description, name=clean_name, max_words=20),
        "raw_description": description[:600].strip(),
        "pillars": pillars,
        "image_url": image_url.strip(),
        "clip_url": "",
        "source_url": source_url.strip(),
        "source_type": source_type,
        "status": status,
        "popularity_score": popularity_score,
    }


def fetch_kym_rss(timeout: float = REQUEST_TIMEOUT_SEC) -> list[dict[str, Any]]:
    """Fetch confirmed and newsfeed RSS items from KnowYourMeme."""
    items: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    with httpx.Client(headers=_HEADERS, timeout=timeout, follow_redirects=True) as client:
        for feed_url, pop in ((KYM_RSS_CONFIRMED, 0.72), (KYM_RSS_NEWS, 0.68)):
            try:
                resp = client.get(feed_url)
                if resp.status_code != 200:
                    continue
                root = ET.fromstring(resp.content)
            except Exception:
                continue

            for item in root.findall("./channel/item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc_html = item.findtext("description") or ""
                if not title or not link:
                    continue
                # Skip pure news articles unless they link to a /memes/ entry.
                if "/memes/" not in link and feed_url == KYM_RSS_NEWS:
                    continue
                soup = BeautifulSoup(desc_html, "lxml")
                img_tag = soup.find("img")
                img_url = img_tag.get("src", "") if img_tag else ""
                p_texts = [_clean_text(p.get_text(" ")) for p in soup.find_all("p")]
                description = " ".join(t for t in p_texts if t) or _clean_text(desc_html)
                # Upgrade mobile icon thumbnail to larger original if pattern matches.
                if img_url and "/entries/icons/mobile/" in img_url:
                    img_url = img_url.replace("/entries/icons/mobile/", "/entries/icons/original/")
                entry = _entry_from_fields(
                    name=title,
                    description=description,
                    image_url=img_url,
                    source_url=link,
                    source_type="kym_rss",
                    status="trending",
                    popularity_score=pop,
                )
                if entry["slug"] in seen_slugs:
                    continue
                seen_slugs.add(entry["slug"])
                items.append(entry)
    return items


def parse_kym_entry_html(page_html: str, url: str, source_type: str = "kym_url", status: str = "classic", popularity_score: float = 0.78) -> dict[str, Any] | None:
    """Parse a single KnowYourMeme entry page using OpenGraph metadata + About section."""
    soup = BeautifulSoup(page_html, "lxml")
    og_title = soup.find("meta", property="og:title")
    og_image = soup.find("meta", property="og:image")
    og_desc = soup.find("meta", property="og:description")

    title = og_title.get("content", "") if og_title else ""
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(" ", strip=True) if h1 else ""
    if not title:
        return None

    image_url = og_image.get("content", "") if og_image else ""
    description = og_desc.get("content", "") if og_desc else ""

    # Try enriching with the first paragraph of the About section if og:description is truncated.
    about_h2 = soup.find(id="about")
    if about_h2:
        p = about_h2.find_next("p")
        if p:
            about_text = _clean_text(p.get_text(" "))
            if len(about_text) > len(description):
                description = about_text

    return _entry_from_fields(
        name=title,
        description=description,
        image_url=image_url,
        source_url=url,
        source_type=source_type,
        status=status,
        popularity_score=popularity_score,
    )


def fetch_kym_entry(url: str, timeout: float = REQUEST_TIMEOUT_SEC) -> dict[str, Any] | None:
    """Fetch and parse a single KnowYourMeme entry URL."""
    target = url.strip()
    if not target.startswith("http"):
        target = urljoin(KYM_BASE, target)
    with httpx.Client(headers=_HEADERS, timeout=timeout, follow_redirects=True) as client:
        resp = client.get(target)
        resp.raise_for_status()
        return parse_kym_entry_html(resp.text, str(resp.url), source_type="kym_url", status="classic", popularity_score=0.80)


def fetch_kym_popular(
    pages: int = 2,
    enrich_entries: bool = True,
    max_enrich: int = 25,
    delay_sec: float = KYM_DELAY_SEC,
    timeout: float = REQUEST_TIMEOUT_SEC,
) -> list[dict[str, Any]]:
    """Collect popular classic memes from KnowYourMeme with polite rate limiting."""
    discovered: list[tuple[str, str, str]] = []
    seen_urls: set[str] = set()
    skip_prefixes = (
        "/memes/popular", "/memes/confirmed", "/memes/submissions",
        "/memes/deadpool", "/memes/all", "/memes/researching",
        "/memes/new", "/memes/sites", "/memes/subcultures",
        "/memes/events", "/memes/people", "/memes/cultures",
    )

    with httpx.Client(headers=_HEADERS, timeout=timeout, follow_redirects=True) as client:
        for page in range(1, max(1, pages) + 1):
            url = f"{KYM_BASE}/memes/popular" if page == 1 else f"{KYM_BASE}/memes/popular/page/{page}"
            try:
                resp = client.get(url)
                if resp.status_code != 200:
                    break
            except Exception:
                break

            soup = BeautifulSoup(resp.text, "lxml")
            for a in soup.select('a[href^="/memes/"]'):
                href = (a.get("href") or "").split("?")[0].split("#")[0].rstrip("/")
                if not href or href.count("/") != 2 or any(href.startswith(p) for p in skip_prefixes):
                    continue
                full_url = urljoin(KYM_BASE, href)
                if full_url in seen_urls:
                    continue
                img = a.find("img")
                thumb = ""
                if img:
                    thumb = img.get("data-src") or img.get("src") or ""
                    if thumb.startswith("data:") or "blank" in thumb:
                        thumb = ""
                label = (img.get("alt") if img else "") or a.get_text(" ", strip=True)
                label = re.sub(r"\s+", " ", label or "").strip()
                if not label or len(label) < 2:
                    label = href.split("/")[-1].replace("-", " ").title()
                seen_urls.add(full_url)
                discovered.append((full_url, label, thumb))
            if page < pages:
                time.sleep(delay_sec)

        results: list[dict[str, Any]] = []
        enrich_count = 0
        for full_url, label, thumb in discovered:
            if enrich_entries and enrich_count < max_enrich:
                try:
                    time.sleep(delay_sec)
                    resp = client.get(full_url)
                    if resp.status_code == 200:
                        parsed = parse_kym_entry_html(
                            resp.text, full_url, source_type="kym_popular", status="classic", popularity_score=0.76
                        )
                        if parsed:
                            if not parsed["image_url"] and thumb:
                                parsed["image_url"] = thumb
                            results.append(parsed)
                            enrich_count += 1
                            continue
                except Exception:
                    pass
            # Fallback stub from popular grid if enrichment cap reached or fetch failed.
            if thumb and "/entries/icons/mobile/" in thumb:
                thumb = thumb.replace("/entries/icons/mobile/", "/entries/icons/original/")
            results.append(
                _entry_from_fields(
                    name=label,
                    description=f"Popular classic internet meme from Know Your Meme: {label}.",
                    image_url=thumb,
                    source_url=full_url,
                    source_type="kym_popular",
                    status="classic",
                    popularity_score=0.65,
                )
            )
    return results


def fetch_kym_search(query: str, limit: int = 5, timeout: float = REQUEST_TIMEOUT_SEC) -> list[dict[str, str]]:
    """Search KnowYourMeme and return candidate entry links for on-demand lookup."""
    url = f"{KYM_BASE}/search?q={quote_plus(query)}"
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    with httpx.Client(headers=_HEADERS, timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "lxml")
        for a in soup.select('a[href^="/memes/"]'):
            href = (a.get("href") or "").split("?")[0].rstrip("/")
            if href.count("/") != 2 or any(k in href for k in ("popular", "confirmed", "submissions", "deadpool")):
                continue
            full_url = urljoin(KYM_BASE, href)
            if full_url in seen:
                continue
            title = a.get_text(" ", strip=True) or href.split("/")[-1].replace("-", " ").title()
            if len(title) < 2:
                continue
            seen.add(full_url)
            out.append({"title": title, "url": full_url})
            if len(out) >= limit:
                break
    return out
