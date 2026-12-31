"""FastAPI backend serving the local Meme Indexer gallery, script matcher, and sync API."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from meme_indexer.config import DB_PATH, DEFAULT_DOWNLOAD_DIR
from meme_indexer.db import MemeDB
from meme_indexer.downloader import download_meme_assets
from meme_indexer.embeddings import OfflineEmbedder
from meme_indexer.search import hybrid_search, match_script
from meme_indexer.sources.clips import find_clip_url
from meme_indexer.sources.kym import fetch_kym_entry, fetch_kym_popular
from meme_indexer.sources.templates import fetch_imgflip_memes, fetch_memegen_templates
from meme_indexer.sources.trending import fetch_trending_all
from meme_indexer.taxonomy import extract_trigger_words, infer_match_modes, infer_pillars, slugify

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Local Meme Indexer", version="0.1.0")
_db = MemeDB(DB_PATH)
_embedder = OfflineEmbedder()
_sync_lock = threading.Lock()
_sync_state: dict[str, Any] = {"running": False, "job": "", "message": "Idle", "last_result": None}


class MemeCreate(BaseModel):
    name: str
    usage_guide: str
    aliases: list[str] = Field(default_factory=list)
    trigger_words: list[str] = Field(default_factory=list)
    pillars: list[str] = Field(default_factory=list)
    image_url: str = ""
    clip_url: str = ""
    source_url: str = ""
    status: str = "classic"


class MemePatch(BaseModel):
    name: str | None = None
    usage_guide: str | None = None
    aliases: list[str] | None = None
    trigger_words: list[str] | None = None
    pillars: list[str] | None = None
    image_url: str | None = None
    clip_url: str | None = None
    source_url: str | None = None
    status: str | None = None


class ImportUrlRequest(BaseModel):
    url: str


class ScriptMatchRequest(BaseModel):
    script: str
    wpm: int = 170
    min_gap_sec: float = 15.0
    max_gap_sec: float = 30.0
    top_k: int = 3
    ignore_tone_guard: bool = False


class DownloadRequest(BaseModel):
    out_dir: str | None = None
    include_clip: bool = False


class BatchDownloadRequest(BaseModel):
    slugs: list[str]
    out_dir: str | None = None
    include_clip: bool = False


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = STATIC_DIR / "index.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/stats")
def api_stats() -> dict[str, Any]:
    return _db.get_stats()


@app.get("/api/memes")
def api_list_memes(
    status: str = Query("all"),
    pillar: str = Query("all"),
    source_type: str = Query("all"),
    q: str = Query(""),
    limit: int = Query(60, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    items, total = _db.list_memes(status=status, pillar=pillar, source_type=source_type, q=q, limit=limit, offset=offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@app.get("/api/search")
def api_search(
    q: str = Query(""),
    context: str = Query(""),
    mode: str = Query("all"),
    status: str = Query("all"),
    pillar: str = Query("all"),
    limit: int = Query(18, ge=1, le=60),
) -> dict[str, Any]:
    results = hybrid_search(
        db=_db,
        embedder=_embedder,
        query=q,
        context=context,
        mode=mode,
        status=status,
        pillar=pillar,
        limit=limit,
    )
    return {"query": q, "count": len(results), "results": results}


@app.post("/api/match-script")
def api_match_script(req: ScriptMatchRequest) -> dict[str, Any]:
    return match_script(
        db=_db,
        embedder=_embedder,
        script_text=req.script,
        wpm=req.wpm,
        min_gap_sec=req.min_gap_sec,
        max_gap_sec=req.max_gap_sec,
        top_k=req.top_k,
        ignore_tone_guard=req.ignore_tone_guard,
    )


@app.post("/api/memes")
def api_create_meme(req: MemeCreate) -> dict[str, Any]:
    pillars = req.pillars or infer_pillars(req.name, req.usage_guide, req.trigger_words)
    triggers = req.trigger_words or extract_trigger_words(req.name, aliases=req.aliases)
    entry = {
        "slug": slugify(req.name),
        "name": req.name.strip(),
        "aliases": req.aliases,
        "trigger_words": triggers,
        "match_modes": infer_match_modes(req.name, req.usage_guide, pillars),
        "usage_guide": req.usage_guide,
        "raw_description": req.usage_guide,
        "pillars": pillars,
        "image_url": req.image_url,
        "clip_url": req.clip_url,
        "source_url": req.source_url,
        "source_type": "manual",
        "status": req.status if req.status in ("classic", "trending") else "classic",
        "popularity_score": 0.90,
    }
    mid, action = _db.upsert_meme(entry)
    _embedder.reindex_missing(_db, force=False)
    return {"action": action, "meme": _db.get_meme(mid)}


@app.post("/api/memes/import-url")
def api_import_url(req: ImportUrlRequest) -> dict[str, Any]:
    try:
        entry = fetch_kym_entry(req.url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {exc}") from exc
    if not entry:
        raise HTTPException(status_code=422, detail="Could not extract meme metadata from URL.")
    mid, action = _db.upsert_meme(entry)
    _embedder.reindex_missing(_db, force=False)
    return {"action": action, "meme": _db.get_meme(mid)}


@app.patch("/api/memes/{meme_id}")
def api_patch_meme(meme_id: str, req: MemePatch) -> dict[str, Any]:
    updated = _db.update_meme_fields(meme_id, req.model_dump(exclude_none=True))
    if not updated:
        raise HTTPException(status_code=404, detail="Meme not found")
    _embedder.reindex_missing(_db, force=False)
    return {"meme": _db.get_meme(updated["id"])}


@app.delete("/api/memes/{meme_id}")
def api_delete_meme(meme_id: str) -> dict[str, Any]:
    ok = _db.delete_meme(meme_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Meme not found")
    return {"deleted": True}


@app.post("/api/memes/{meme_id}/download")
def api_download_meme(meme_id: str, req: DownloadRequest | None = None) -> dict[str, Any]:
    opts = req or DownloadRequest()
    try:
        return download_meme_assets(_db, meme_id, out_dir=opts.out_dir, include_clip=opts.include_clip)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/download-batch")
def api_download_batch(req: BatchDownloadRequest) -> dict[str, Any]:
    out = []
    for slug in req.slugs:
        try:
            out.append(download_meme_assets(_db, slug, out_dir=req.out_dir, include_clip=req.include_clip))
        except Exception as exc:
            out.append({"slug": slug, "errors": [str(exc)]})
    return {"results": out}


@app.post("/api/memes/{meme_id}/find-clip")
def api_find_clip(meme_id: str) -> dict[str, Any]:
    meme = _db.get_meme(meme_id)
    if not meme:
        raise HTTPException(status_code=404, detail="Meme not found")
    url = find_clip_url(meme["name"])
    if url:
        _db.update_meme_fields(meme["id"], {"clip_url": url})
    return {"slug": meme["slug"], "clip_url": url}


def _run_sync_job(job: str) -> None:
    try:
        db = MemeDB(DB_PATH)
        added = updated = 0
        items: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        if job == "classic":
            for name, fn in (
                ("memegen", fetch_memegen_templates),
                ("imgflip", fetch_imgflip_memes),
                ("kym_popular", lambda: fetch_kym_popular(pages=2, enrich_entries=True, max_enrich=20)),
            ):
                try:
                    batch = fn()
                    items.extend(batch)
                    counts[name] = len(batch)
                except Exception:
                    counts[name] = 0
        else:
            items, counts = fetch_trending_all(reddit_count=25)

        for it in items:
            try:
                _, act = db.upsert_meme(it)
                if act == "inserted":
                    added += 1
                else:
                    updated += 1
            except Exception:
                continue
        emb = _embedder.reindex_missing(db, force=False)
        msg = f"Done {job}: +{added} added, ~{updated} updated, {emb} embedded ({counts})"
        db.log_sync_run(f"sync_{job}", added, updated, "ok", msg)
        db.close()
        _sync_state.update({"running": False, "job": job, "message": msg, "last_result": {"added": added, "updated": updated, "embedded": emb, "sources": counts}})
    except Exception as exc:
        _sync_state.update({"running": False, "job": job, "message": f"Sync error: {exc}", "last_result": None})


@app.post("/api/sync/{job}")
def api_sync(job: str) -> dict[str, Any]:
    if job not in ("classic", "trending"):
        raise HTTPException(status_code=400, detail="Job must be 'classic' or 'trending'")
    with _sync_lock:
        if _sync_state["running"]:
            return {"started": False, "state": _sync_state}
        _sync_state.update({"running": True, "job": job, "message": f"Syncing {job} memes...", "last_result": None})
        threading.Thread(target=_run_sync_job, args=(job,), daemon=True).start()
    return {"started": True, "state": _sync_state}


@app.get("/api/sync/status")
def api_sync_status() -> dict[str, Any]:
    return _sync_state


@app.get("/media/{filename}")
def api_media(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = DEFAULT_DOWNLOAD_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(target)
