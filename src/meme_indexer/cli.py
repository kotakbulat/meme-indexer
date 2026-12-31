"""CLI interface for meme-indexer (used by humans and AI coding agents)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from meme_indexer.config import DB_PATH, DEFAULT_DOWNLOAD_DIR, SEED_PATH
from meme_indexer.db import MemeDB
from meme_indexer.downloader import download_meme_assets
from meme_indexer.embeddings import OfflineEmbedder
from meme_indexer.search import hybrid_search, match_script
from meme_indexer.sources.clips import find_clip_url
from meme_indexer.sources.kym import fetch_kym_entry, fetch_kym_popular
from meme_indexer.sources.templates import fetch_imgflip_memes, fetch_memegen_templates
from meme_indexer.sources.trending import fetch_trending_all
from meme_indexer.taxonomy import extract_trigger_words, infer_match_modes, infer_pillars, slugify


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _load_seed(db: MemeDB, seed_path: Path = SEED_PATH) -> tuple[int, int]:
    if not seed_path.exists():
        return 0, 0
    items = json.loads(seed_path.read_text(encoding="utf-8"))
    added = updated = 0
    for item in items:
        _, action = db.upsert_meme(item)
        if action == "inserted":
            added += 1
        else:
            updated += 1
    return added, updated


def cmd_init(args: argparse.Namespace) -> int:
    db = MemeDB(DB_PATH)
    added, updated = _load_seed(db)
    embedder = OfflineEmbedder()
    print(f"Loaded curated seed: +{added} added, ~{updated} updated.")
    print(f"Preparing offline embedding model: {embedder.model_name} ...")
    embedder.warmup()
    emb_count = embedder.reindex_missing(db, force=False)
    stats = db.get_stats()
    db.log_sync_run("init_seed", added, updated, "ok", f"Embedded {emb_count} records")
    db.close()
    print(f"Ready! Total memes: {stats['total']} (embedded: {stats['embedded']}, newly embedded: {emb_count})")
    return 0


def cmd_sync_classic(args: argparse.Namespace) -> int:
    db = MemeDB(DB_PATH)
    embedder = OfflineEmbedder()
    collected: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    if not args.no_memegen:
        try:
            mg = fetch_memegen_templates()
            collected.extend(mg)
            source_counts["memegen"] = len(mg)
        except Exception as exc:
            print(f"[warn] Memegen fetch failed: {exc}", file=sys.stderr)
            source_counts["memegen"] = 0

    if not args.no_imgflip:
        try:
            im = fetch_imgflip_memes()
            collected.extend(im)
            source_counts["imgflip"] = len(im)
        except Exception as exc:
            print(f"[warn] Imgflip fetch failed: {exc}", file=sys.stderr)
            source_counts["imgflip"] = 0

    if args.kym_pages > 0:
        try:
            kp = fetch_kym_popular(
                pages=args.kym_pages,
                enrich_entries=True,
                max_enrich=args.max_kym_enrich,
            )
            collected.extend(kp)
            source_counts["kym_popular"] = len(kp)
        except Exception as exc:
            print(f"[warn] KYM popular fetch failed: {exc}", file=sys.stderr)
            source_counts["kym_popular"] = 0

    added = updated = 0
    for item in collected:
        try:
            _, action = db.upsert_meme(item)
            if action == "inserted":
                added += 1
            else:
                updated += 1
        except Exception:
            continue

    emb_count = embedder.reindex_missing(db, force=False)
    notes = f"sources={source_counts}, embedded={emb_count}"
    db.log_sync_run("sync_classic", added, updated, "ok", notes)
    stats = db.get_stats()
    db.close()
    print(f"sync-classic done: +{added} added, ~{updated} updated, {emb_count} embedded | {source_counts}")
    print(f"DB totals: {stats['total']} total ({stats['classic']} classic, {stats['trending']} trending)")
    return 0


def cmd_sync_trending(args: argparse.Namespace) -> int:
    db = MemeDB(DB_PATH)
    embedder = OfflineEmbedder()
    items, source_counts = fetch_trending_all(reddit_count=args.reddit_count)
    added = updated = 0
    for item in items:
        try:
            _, action = db.upsert_meme(item)
            if action == "inserted":
                added += 1
            else:
                updated += 1
        except Exception:
            continue
    emb_count = embedder.reindex_missing(db, force=False)
    notes = f"sources={source_counts}, embedded={emb_count}"
    db.log_sync_run("sync_trending", added, updated, "ok", notes)
    stats = db.get_stats()
    db.close()
    print(f"sync-trending done: +{added} added, ~{updated} updated, {emb_count} embedded | {source_counts}")
    print(f"DB totals: {stats['total']} total ({stats['classic']} classic, {stats['trending']} trending)")
    return 0


def cmd_add_url(args: argparse.Namespace) -> int:
    entry = fetch_kym_entry(args.url)
    if not entry:
        print("Failed to parse KnowYourMeme entry.", file=sys.stderr)
        return 1
    db = MemeDB(DB_PATH)
    meme_id, action = db.upsert_meme(entry)
    embedder = OfflineEmbedder()
    embedder.reindex_missing(db, force=False)
    saved = db.get_meme(meme_id)
    db.close()
    if args.json:
        _print_json({"action": action, "meme": saved})
    else:
        print(f"{action.upper()}: [{saved['slug']}] {saved['name']}")
        print(f"  Usage: {saved['usage_guide']}")
        print(f"  Image: {saved['image_url']}")
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    triggers = [t.strip() for t in (args.triggers or "").split(",") if t.strip()]
    pillars = [p.strip() for p in (args.pillars or "").split(",") if p.strip()]
    aliases = [a.strip() for a in (args.aliases or "").split(",") if a.strip()]
    if not pillars:
        pillars = infer_pillars(args.name, args.usage, triggers)
    if not triggers:
        triggers = extract_trigger_words(args.name, aliases=aliases)
    entry = {
        "slug": slugify(args.name),
        "name": args.name.strip(),
        "aliases": aliases,
        "trigger_words": triggers,
        "match_modes": infer_match_modes(args.name, args.usage, pillars),
        "usage_guide": args.usage.strip(),
        "raw_description": args.usage.strip(),
        "pillars": pillars,
        "image_url": (args.image_url or "").strip(),
        "clip_url": (args.clip_url or "").strip(),
        "source_url": (args.source_url or "").strip(),
        "source_type": "manual",
        "status": args.status,
        "popularity_score": 0.90,
    }
    db = MemeDB(DB_PATH)
    meme_id, action = db.upsert_meme(entry)
    embedder = OfflineEmbedder()
    embedder.reindex_missing(db, force=False)
    saved = db.get_meme(meme_id)
    db.close()
    if args.json:
        _print_json({"action": action, "meme": saved})
    else:
        print(f"{action.upper()}: [{saved['slug']}] {saved['name']} -> {saved['usage_guide']}")
    return 0


def cmd_reindex(args: argparse.Namespace) -> int:
    db = MemeDB(DB_PATH)
    embedder = OfflineEmbedder()
    count = embedder.reindex_missing(db, force=args.force)
    stats = db.get_stats()
    db.close()
    print(f"Reindexed {count} memes. Embedded total: {stats['embedded']}/{stats['total']}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    db = MemeDB(DB_PATH)
    embedder = OfflineEmbedder()
    results = hybrid_search(
        db=db,
        embedder=embedder,
        query=args.query,
        context=args.context or "",
        mode=args.mode,
        status=args.status,
        pillar=args.pillar,
        limit=args.limit,
    )
    db.close()
    if args.json:
        _print_json({"query": args.query, "count": len(results), "results": results})
        return 0
    if not results:
        print("No matching memes found.")
        return 0
    print(f"Top {len(results)} results for: {args.query!r}")
    for i, m in enumerate(results, 1):
        print(f"{i}. [{m['slug']}] {m['name']} ({m['status']}, score={m['score']:.3f} | trig={m['trigger_score']:.2f} sem={m['semantic_score']:.2f} fts={m['fts_score']:.2f})")
        print(f"   Reason : {m['match_reason']}")
        print(f"   Usage  : {m['usage_guide']}")
        print(f"   Pillars: {', '.join(m['pillars'])}")
        print(f"   Image  : {m['image_url']}")
    return 0


def cmd_match_script(args: argparse.Namespace) -> int:
    if args.script == "-":
        text = sys.stdin.read()
    else:
        text = Path(args.script).read_text(encoding="utf-8")
    db = MemeDB(DB_PATH)
    embedder = OfflineEmbedder()
    result = match_script(
        db=db,
        embedder=embedder,
        script_text=text,
        wpm=args.wpm,
        min_gap_sec=args.min_gap,
        max_gap_sec=args.max_gap,
        top_k=args.top_k,
        ignore_tone_guard=args.ignore_tone_guard,
    )
    if args.download_dir:
        for slot in result["slots"]:
            slug = slot["selected"]["slug"]
            dl = download_meme_assets(db, slug, out_dir=args.download_dir, include_clip=False)
            slot["download"] = dl
    db.close()

    if args.json:
        _print_json(result)
        return 0
    print(f"Script: ~{result['word_count']} words, est. {result['duration_fmt']} @ {result['wpm']} WPM | {len(result['slots'])} [MEME-PICT] slots")
    for s in result["slots"]:
        sel = s["selected"]
        print(f"\n[{s['timecode']}] {s['cue_tag']}")
        print(f"  Line : {s['sentence']}")
        print(f"  Meme : {sel['name']} (score={sel['score']:.3f}, {sel['match_reason']})")
        print(f"  Usage: {sel['usage_guide']}")
        print(f"  Image: {sel['image_url']}")
        if len(s["alternatives"]) > 1:
            alts = ", ".join(a["slug"] for a in s["alternatives"][1:])
            print(f"  Alts : {alts}")
    if result["skipped_solemn"]:
        print("\nSkipped solemn beats (Tone Guard):")
        for sk in result["skipped_solemn"]:
            print(f"  [{sk['time']}] {sk['text']}")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    db = MemeDB(DB_PATH)
    out = args.out or str(DEFAULT_DOWNLOAD_DIR)
    res = download_meme_assets(db, args.meme, out_dir=out, include_clip=args.include_clip)
    db.close()
    if args.json:
        _print_json(res)
    else:
        print(f"Downloaded [{res['slug']}] {res['name']}:")
        if res["image_path"]:
            print(f"  Image: {res['image_path']}")
        if res["clip_path"]:
            print(f"  Clip : {res['clip_path']}")
        if res["clip_url"]:
            print(f"  URL  : {res['clip_url']}")
        for err in res["errors"]:
            print(f"  [warn] {err}", file=sys.stderr)
    return 0 if (res["image_path"] or res["clip_path"]) else 1


def cmd_find_clip(args: argparse.Namespace) -> int:
    db = MemeDB(DB_PATH)
    meme = db.get_meme(args.meme)
    if not meme:
        db.close()
        print(f"Meme not found: {args.meme}", file=sys.stderr)
        return 1
    url = find_clip_url(meme["name"])
    if url:
        db.update_meme_fields(meme["id"], {"clip_url": url})
    db.close()
    if args.json:
        _print_json({"slug": meme["slug"], "name": meme["name"], "clip_url": url})
    else:
        print(url or "No clip found.")
    return 0 if url else 1


def cmd_stats(args: argparse.Namespace) -> int:
    db = MemeDB(DB_PATH)
    stats = db.get_stats()
    db.close()
    if args.json:
        _print_json(stats)
    else:
        print(f"Total memes      : {stats['total']}")
        print(f"Embedded offline : {stats['embedded']}/{stats['total']}")
        print(f"Classic/Trending : {stats['classic']} classic / {stats['trending']} trending")
        print(f"Downloaded local : {stats['downloaded_images']} images / {stats['downloaded_clips']} clips")
        print(f"Sources          : {stats['by_source']}")
        print(f"Models           : {stats['embedding_models']}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    print(f"Starting Meme Indexer Web App at http://{args.host}:{args.port}")
    uvicorn.run("meme_indexer.web.app:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="meme-indexer", description="Offline local meme indexer, hybrid search & web gallery.")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("init", help="Init DB, load curated seed, and cache offline embedding model.")
    sp.set_defaults(func=cmd_init)

    sp = sub.add_parser("sync-classic", help="Sync classic memes from Memegen, Imgflip, and KYM Popular.")
    sp.add_argument("--kym-pages", type=int, default=2)
    sp.add_argument("--max-kym-enrich", type=int, default=25)
    sp.add_argument("--no-memegen", action="store_true")
    sp.add_argument("--no-imgflip", action="store_true")
    sp.set_defaults(func=cmd_sync_classic)

    sp = sub.add_parser("sync-trending", help="Sync trending memes from KYM RSS/Newsfeed and Reddit meme-api.")
    sp.add_argument("--reddit-count", type=int, default=25)
    sp.set_defaults(func=cmd_sync_trending)

    sp = sub.add_parser("add-url", help="Import a single meme from a KnowYourMeme URL.")
    sp.add_argument("url")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_add_url)

    sp = sub.add_parser("add", help="Manually add a meme entry.")
    sp.add_argument("--name", required=True)
    sp.add_argument("--usage", required=True, help="Usage guide (auto-clamped to <=20 words)")
    sp.add_argument("--triggers", default="", help="Comma-separated trigger words")
    sp.add_argument("--aliases", default="", help="Comma-separated aliases")
    sp.add_argument("--pillars", default="", help="Comma-separated pillar tags")
    sp.add_argument("--image-url", default="")
    sp.add_argument("--clip-url", default="")
    sp.add_argument("--source-url", default="")
    sp.add_argument("--status", choices=["classic", "trending"], default="classic")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_add)

    sp = sub.add_parser("reindex", help="Compute offline embeddings for unembedded (or all) memes.")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_reindex)

    sp = sub.add_parser("search", help="Hybrid trigger + FTS5 + offline semantic search.")
    sp.add_argument("query")
    sp.add_argument("--context", default="")
    sp.add_argument("--mode", choices=["all", "word_pun", "situational", "reaction"], default="all")
    sp.add_argument("--status", choices=["all", "classic", "trending"], default="all")
    sp.add_argument("--pillar", default="all")
    sp.add_argument("--limit", type=int, default=5)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("match-script", help="Suggest [MEME-PICT] placements across a script.")
    sp.add_argument("script", help="Path to script file, or '-' for stdin.")
    sp.add_argument("--wpm", type=int, default=170)
    sp.add_argument("--min-gap", type=float, default=15.0)
    sp.add_argument("--max-gap", type=float, default=30.0)
    sp.add_argument("--top-k", type=int, default=3)
    sp.add_argument("--download-dir", default="")
    sp.add_argument("--ignore-tone-guard", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_match_script)

    sp = sub.add_parser("download", help="Download a meme image (and optional short clip).")
    sp.add_argument("meme", help="Meme id or slug")
    sp.add_argument("--out", default="")
    sp.add_argument("--include-clip", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_download)

    sp = sub.add_parser("find-clip", help="Look up a short YouTube clip/green-screen URL via yt-dlp.")
    sp.add_argument("meme", help="Meme id or slug")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_find_clip)

    sp = sub.add_parser("stats", help="Show index statistics.")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_stats)

    sp = sub.add_parser("serve", help="Run local FastAPI Web App UI.")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
