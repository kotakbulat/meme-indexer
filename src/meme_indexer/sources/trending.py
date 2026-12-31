"""Trending meme collector combining KnowYourMeme RSS and Reddit meme-api."""

from __future__ import annotations

from typing import Any

import httpx

from meme_indexer.config import REQUEST_TIMEOUT_SEC, USER_AGENT
from meme_indexer.sources.kym import fetch_kym_rss
from meme_indexer.taxonomy import (
    compress_usage_guide,
    extract_trigger_words,
    infer_match_modes,
    infer_pillars,
    slugify,
)

MEME_API_URL = "https://meme-api.com/gimme"


def fetch_reddit_trending(count: int = 25, timeout: float = REQUEST_TIMEOUT_SEC) -> list[dict[str, Any]]:
    """Fetch SFW trending meme posts via public meme-api.com."""
    cnt = max(1, min(50, int(count)))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True) as client:
            resp = client.get(f"{MEME_API_URL}/{cnt}")
            if resp.status_code != 200:
                return []
            payload = resp.json()
    except Exception:
        return []

    for item in payload.get("memes") or []:
        if item.get("nsfw") or item.get("spoiler"):
            continue
        title = str(item.get("title") or "").strip()
        img_url = str(item.get("url") or "").strip()
        post_link = str(item.get("postLink") or "").strip()
        subreddit = str(item.get("subreddit") or "memes").strip()
        ups = int(item.get("ups") or 0)
        if not title or not img_url or len(title) < 4:
            continue
        slug = slugify(title[:80])
        if slug in seen:
            continue
        seen.add(slug)
        raw_desc = f"Trending on r/{subreddit} ({ups} upvotes): {title}."
        pillars = infer_pillars(title, raw_desc)
        if "F:CulturalRelevance" not in pillars and len(pillars) < 4:
            pillars.append("F:CulturalRelevance")
        pop = min(0.82, 0.50 + min(ups, 50000) / 160000.0)
        out.append({
            "slug": slug,
            "name": title[:90],
            "aliases": [],
            "trigger_words": extract_trigger_words(title),
            "match_modes": infer_match_modes(title, raw_desc, pillars),
            "usage_guide": compress_usage_guide(f"Trending r/{subreddit} meme joke about {title}", name=title, max_words=20),
            "raw_description": raw_desc[:600],
            "pillars": pillars,
            "image_url": img_url,
            "clip_url": "",
            "source_url": post_link,
            "source_type": "reddit",
            "status": "trending",
            "popularity_score": round(pop, 3),
        })
    return out


def fetch_trending_all(reddit_count: int = 25) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Collect trending entries from KYM RSS + Newsfeed and Reddit meme-api."""
    kym_items = fetch_kym_rss()
    reddit_items = fetch_reddit_trending(count=reddit_count) if reddit_count > 0 else []
    stats = {"kym_rss": len(kym_items), "reddit": len(reddit_items)}
    return [*kym_items, *reddit_items], stats
