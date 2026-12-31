"""Public classic meme template APIs (Memegen.link and Imgflip)."""

from __future__ import annotations

from typing import Any

import httpx

from meme_indexer.config import REQUEST_TIMEOUT_SEC, USER_AGENT
from meme_indexer.taxonomy import (
    compress_usage_guide,
    extract_trigger_words,
    infer_match_modes,
    infer_pillars,
    slugify,
)

MEMEGEN_URL = "https://api.memegen.link/templates/"
IMGFLIP_URL = "https://api.imgflip.com/get_memes"


def fetch_memegen_templates(timeout: float = REQUEST_TIMEOUT_SEC) -> list[dict[str, Any]]:
    """Fetch ~200 classic blank meme templates from Memegen.link."""
    out: list[dict[str, Any]] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True) as client:
        resp = client.get(MEMEGEN_URL)
        resp.raise_for_status()
        data = resp.json()

    for idx, item in enumerate(data):
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        keywords = [str(k).strip() for k in (item.get("keywords") or []) if str(k).strip()]
        example_lines = [
            str(ln).strip()
            for ln in ((item.get("example") or {}).get("text") or [])
            if str(ln).strip()
        ]
        example_text = " / ".join(example_lines)
        source_url = str(item.get("source") or "").strip()
        image_url = str(item.get("blank") or "").strip()

        raw_parts = [f"Classic meme template: {name}."]
        if example_text:
            raw_parts.append(f"Example caption: {example_text}.")
        if keywords:
            raw_parts.append(f"Related: {', '.join(keywords)}.")
        raw_desc = " ".join(raw_parts)

        usage_hint = f"Template '{name}' for ironic caption jokes"
        if example_text:
            usage_hint += f" (e.g., {example_text})"
        pillars = infer_pillars(name, raw_desc, keywords)
        if "E:Template" not in pillars:
            pillars = (["E:Template"] + pillars)[:4]

        pop = max(0.45, 0.72 - idx * 0.0008)
        out.append({
            "slug": slugify(name),
            "name": name,
            "aliases": keywords[:4],
            "trigger_words": extract_trigger_words(name, keywords=keywords),
            "match_modes": infer_match_modes(name, raw_desc, pillars),
            "usage_guide": compress_usage_guide(usage_hint, name=name, max_words=20),
            "raw_description": raw_desc[:600],
            "pillars": pillars,
            "image_url": image_url,
            "clip_url": "",
            "source_url": source_url,
            "source_type": "memegen",
            "status": "classic",
            "popularity_score": round(pop, 3),
        })
    return out


def fetch_imgflip_memes(timeout: float = REQUEST_TIMEOUT_SEC) -> list[dict[str, Any]]:
    """Fetch top 100 classic meme templates from Imgflip's public API."""
    out: list[dict[str, Any]] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True) as client:
        resp = client.get(IMGFLIP_URL)
        resp.raise_for_status()
        payload = resp.json()

    memes = ((payload.get("data") or {}).get("memes") or [])
    for idx, item in enumerate(memes):
        name = str(item.get("name", "")).strip()
        image_url = str(item.get("url", "")).strip()
        if not name or not image_url:
            continue
        raw_desc = f"Top popular meme format on Imgflip: {name}."
        pillars = infer_pillars(name, raw_desc)
        if "E:Template" not in pillars:
            pillars = (["E:Template"] + pillars)[:4]
        pop = max(0.50, 0.78 - idx * 0.002)
        out.append({
            "slug": slugify(name),
            "name": name,
            "aliases": [],
            "trigger_words": extract_trigger_words(name),
            "match_modes": infer_match_modes(name, raw_desc, pillars),
            "usage_guide": compress_usage_guide(f"Popular template '{name}' for relatable reactions, comparisons, or irony.", name=name, max_words=20),
            "raw_description": raw_desc,
            "pillars": pillars,
            "image_url": image_url,
            "clip_url": "",
            "source_url": f"https://imgflip.com/memegenerator/{item.get('id', '')}",
            "source_type": "imgflip",
            "status": "classic",
            "popularity_score": round(pop, 3),
        })
    return out
