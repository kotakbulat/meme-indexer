"""On-demand YouTube short meme clip lookup via yt-dlp."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from meme_indexer.config import YTDLP_BIN


def find_clip_url(meme_name: str, timeout: int = 20) -> str:
    """Search YouTube via yt-dlp for a short meme clip or green-screen reaction."""
    if not meme_name or not Path(YTDLP_BIN).exists():
        # Try bare command name in case YTDLP_BIN is on PATH without full path.
        ytdlp = YTDLP_BIN or "yt-dlp"
    else:
        ytdlp = YTDLP_BIN

    query = f"ytsearch1:{meme_name} meme clip green screen"
    cmd = [
        ytdlp,
        "--flat-playlist",
        "--dump-single-json",
        "--no-warnings",
        query,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return ""
        data = json.loads(proc.stdout)
        entries = data.get("entries") or []
        if not entries:
            return ""
        first = entries[0]
        url = first.get("url") or ""
        if url and not url.startswith("http"):
            return f"https://www.youtube.com/watch?v={url}"
        return str(url)
    except Exception:
        return ""


def download_clip(clip_url: str, output_stem: Path, max_duration_sec: int = 25, timeout: int = 90) -> Path | None:
    """Download a short meme clip (<=720p MP4) using yt-dlp."""
    if not clip_url:
        return None
    ytdlp = YTDLP_BIN or "yt-dlp"
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    out_tpl = str(output_stem) + ".%(ext)s"
    cmd = [
        ytdlp,
        "-f", "mp4[height<=720]/best[height<=720]/best",
        "--merge-output-format", "mp4",
        "--match-filter", f"duration <= {max_duration_sec}",
        "--no-playlist",
        "--no-warnings",
        "-o", out_tpl,
        clip_url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            return None
        for cand in output_stem.parent.glob(f"{output_stem.name}.*"):
            if cand.is_file() and cand.stat().st_size > 1024:
                return cand
    except Exception:
        return None
    return None
