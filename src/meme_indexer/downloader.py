"""Download meme images and optional short video clips to local storage."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from meme_indexer.config import DEFAULT_DOWNLOAD_DIR, REQUEST_TIMEOUT_SEC, USER_AGENT
from meme_indexer.db import MemeDB
from meme_indexer.sources.clips import download_clip, find_clip_url

_ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def _guess_extension(url: str, content_type: str | None) -> str:
    if content_type:
        ct = content_type.split(";", 1)[0].strip().lower()
        guessed = mimetypes.guess_extension(ct)
        if guessed == ".jpe":
            return ".jpg"
        if guessed in _ALLOWED_EXTS:
            return guessed
    path_ext = Path(urlparse(url).path).suffix.lower()
    if path_ext in _ALLOWED_EXTS:
        return path_ext
    return ".jpg"


def download_meme_assets(
    db: MemeDB,
    id_or_slug: int | str,
    out_dir: Path | str | None = None,
    include_clip: bool = False,
) -> dict[str, Any]:
    """Download image (and optionally short clip) for a meme and record local paths in DB."""
    meme = db.get_meme(id_or_slug)
    if meme is None:
        raise ValueError(f"Meme not found: {id_or_slug}")

    target_dir = Path(out_dir) if out_dir else DEFAULT_DOWNLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "id": meme["id"],
        "slug": meme["slug"],
        "name": meme["name"],
        "image_path": meme.get("local_image_path", ""),
        "clip_path": meme.get("local_clip_path", ""),
        "clip_url": meme.get("clip_url", ""),
        "errors": [],
    }

    updates: dict[str, Any] = {}
    img_url = (meme.get("image_url") or "").strip()
    if img_url:
        headers = {
            "User-Agent": USER_AGENT,
            "Referer": meme.get("source_url") or "https://knowyourmeme.com/",
        }
        try:
            with httpx.Client(headers=headers, timeout=REQUEST_TIMEOUT_SEC, follow_redirects=True) as client:
                resp = client.get(img_url)
                resp.raise_for_status()
                ext = _guess_extension(str(resp.url), resp.headers.get("content-type"))
                out_file = target_dir / f"{meme['slug']}{ext}"
                out_file.write_bytes(resp.content)
                result["image_path"] = str(out_file)
                result["image_bytes"] = len(resp.content)
                updates["local_image_path"] = str(out_file)
        except Exception as exc:
            result["errors"].append(f"Image download failed: {exc}")
    else:
        result["errors"].append("No image_url available for this meme.")

    if include_clip:
        clip_url = (meme.get("clip_url") or "").strip()
        if not clip_url:
            clip_url = find_clip_url(meme["name"])
            if clip_url:
                updates["clip_url"] = clip_url
                result["clip_url"] = clip_url
        if clip_url:
            clip_path = download_clip(clip_url, target_dir / f"{meme['slug']}_clip")
            if clip_path:
                result["clip_path"] = str(clip_path)
                updates["local_clip_path"] = str(clip_path)
            else:
                result["errors"].append(f"Clip download skipped/failed (may exceed 25s limit): {clip_url}")
        else:
            result["errors"].append("Could not find a YouTube clip URL via yt-dlp.")

    if updates:
        db.update_meme_fields(meme["id"], updates)

    return result
