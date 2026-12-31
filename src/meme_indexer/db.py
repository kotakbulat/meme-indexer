"""SQLite + FTS5 storage layer for the local meme indexer."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from meme_indexer.taxonomy import enforce_word_limit, slugify

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS memes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]',
    trigger_words TEXT NOT NULL DEFAULT '[]',
    match_modes TEXT NOT NULL DEFAULT '["situational","reaction"]',
    usage_guide TEXT NOT NULL,
    raw_description TEXT NOT NULL DEFAULT '',
    pillars TEXT NOT NULL DEFAULT '[]',
    image_url TEXT NOT NULL DEFAULT '',
    clip_url TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT 'manual',
    status TEXT NOT NULL DEFAULT 'classic',
    popularity_score REAL NOT NULL DEFAULT 0.5,
    local_image_path TEXT NOT NULL DEFAULT '',
    local_clip_path TEXT NOT NULL DEFAULT '',
    embedding BLOB,
    embedding_model TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memes_status ON memes(status);
CREATE INDEX IF NOT EXISTS idx_memes_source_type ON memes(source_type);

CREATE VIRTUAL TABLE IF NOT EXISTS memes_fts USING fts5(
    name,
    aliases,
    trigger_words,
    usage_guide,
    pillars,
    content='memes',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS memes_ai AFTER INSERT ON memes BEGIN
    INSERT INTO memes_fts(rowid, name, aliases, trigger_words, usage_guide, pillars)
    VALUES (new.id, new.name, new.aliases, new.trigger_words, new.usage_guide, new.pillars);
END;

CREATE TRIGGER IF NOT EXISTS memes_ad AFTER DELETE ON memes BEGIN
    INSERT INTO memes_fts(memes_fts, rowid, name, aliases, trigger_words, usage_guide, pillars)
    VALUES ('delete', old.id, old.name, old.aliases, old.trigger_words, old.usage_guide, old.pillars);
END;

CREATE TRIGGER IF NOT EXISTS memes_au AFTER UPDATE ON memes BEGIN
    INSERT INTO memes_fts(memes_fts, rowid, name, aliases, trigger_words, usage_guide, pillars)
    VALUES ('delete', old.id, old.name, old.aliases, old.trigger_words, old.usage_guide, old.pillars);
    INSERT INTO memes_fts(rowid, name, aliases, trigger_words, usage_guide, pillars)
    VALUES (new.id, new.name, new.aliases, new.trigger_words, new.usage_guide, new.pillars);
END;

CREATE TABLE IF NOT EXISTS sync_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_type TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL DEFAULT '',
    added_count INTEGER NOT NULL DEFAULT 0,
    updated_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running',
    notes TEXT NOT NULL DEFAULT ''
);
"""

# Higher number = stronger editorial authority; lower-priority scrapes never overwrite richer curated text.
SOURCE_PRIORITY = {
    "manual": 100,
    "curated": 90,
    "kym_url": 75,
    "kym_popular": 60,
    "kym_rss": 55,
    "memegen": 45,
    "imgflip": 40,
    "reddit": 30,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            return [x.strip() for x in val.split(",") if x.strip()]
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if str(x).strip()]
    return []


def _merge_lists(existing: list[str], incoming: list[str], limit: int = 20) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in [*existing, *incoming]:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
        if len(out) >= limit:
            break
    return out


class MemeDB:
    """Thin SQLite wrapper managing memes, FTS5 index, vectors, and sync logs."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def row_to_dict(self, row: sqlite3.Row | None, include_embedding: bool = False) -> dict[str, Any] | None:
        if row is None:
            return None
        d: dict[str, Any] = {
            "id": row["id"],
            "slug": row["slug"],
            "name": row["name"],
            "aliases": _json_list(row["aliases"]),
            "trigger_words": _json_list(row["trigger_words"]),
            "match_modes": _json_list(row["match_modes"]),
            "usage_guide": row["usage_guide"],
            "raw_description": row["raw_description"],
            "pillars": _json_list(row["pillars"]),
            "image_url": row["image_url"],
            "clip_url": row["clip_url"],
            "source_url": row["source_url"],
            "source_type": row["source_type"],
            "status": row["status"],
            "popularity_score": float(row["popularity_score"]),
            "local_image_path": row["local_image_path"],
            "local_clip_path": row["local_clip_path"],
            "embedding_model": row["embedding_model"],
            "has_embedding": row["embedding"] is not None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if include_embedding:
            d["embedding"] = row["embedding"]
        return d

    def get_meme(self, id_or_slug: int | str, include_embedding: bool = False) -> dict[str, Any] | None:
        if isinstance(id_or_slug, int) or str(id_or_slug).isdigit():
            row = self.conn.execute("SELECT * FROM memes WHERE id = ?", (int(id_or_slug),)).fetchone()
            if row:
                return self.row_to_dict(row, include_embedding=include_embedding)
        slug = slugify(str(id_or_slug))
        row = self.conn.execute("SELECT * FROM memes WHERE slug = ?", (slug,)).fetchone()
        return self.row_to_dict(row, include_embedding=include_embedding)

    def upsert_meme(self, data: dict[str, Any]) -> tuple[int, str]:
        """Insert or merge a meme record without letting lower-priority scrapes overwrite curated data.

        Returns (meme_id, action) where action is 'inserted' or 'updated'.
        """
        name = str(data.get("name", "")).strip()
        if not name:
            raise ValueError("Meme name is required")
        slug = slugify(data.get("slug") or name)
        now = _now_iso()

        aliases = _json_list(data.get("aliases"))
        trigger_words = _json_list(data.get("trigger_words"))
        match_modes = _json_list(data.get("match_modes")) or ["situational", "reaction"]
        pillars = _json_list(data.get("pillars"))
        usage_guide = enforce_word_limit(str(data.get("usage_guide", "")), max_words=20)
        raw_description = str(data.get("raw_description", "") or "").strip()
        image_url = str(data.get("image_url", "") or "").strip()
        clip_url = str(data.get("clip_url", "") or "").strip()
        source_url = str(data.get("source_url", "") or "").strip()
        source_type = str(data.get("source_type", "manual") or "manual").strip()
        status = str(data.get("status", "classic") or "classic").strip().lower()
        if status not in ("classic", "trending"):
            status = "classic"
        popularity = float(data.get("popularity_score", 0.5))
        local_image_path = str(data.get("local_image_path", "") or "").strip()
        local_clip_path = str(data.get("local_clip_path", "") or "").strip()

        existing = self.conn.execute("SELECT * FROM memes WHERE slug = ?", (slug,)).fetchone()
        if existing is None:
            cur = self.conn.execute(
                """
                INSERT INTO memes (
                    slug, name, aliases, trigger_words, match_modes,
                    usage_guide, raw_description, pillars,
                    image_url, clip_url, source_url, source_type, status,
                    popularity_score, local_image_path, local_clip_path,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    slug,
                    name,
                    json.dumps(aliases, ensure_ascii=False),
                    json.dumps(trigger_words, ensure_ascii=False),
                    json.dumps(match_modes, ensure_ascii=False),
                    usage_guide,
                    raw_description,
                    json.dumps(pillars, ensure_ascii=False),
                    image_url,
                    clip_url,
                    source_url,
                    source_type,
                    status,
                    popularity,
                    local_image_path,
                    local_clip_path,
                    now,
                    now,
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid), "inserted"

        old_prio = SOURCE_PRIORITY.get(existing["source_type"], 20)
        new_prio = SOURCE_PRIORITY.get(source_type, 20)
        incoming_wins = new_prio >= old_prio

        merged_name = name if (incoming_wins and name) else existing["name"]
        merged_aliases = _merge_lists(_json_list(existing["aliases"]), aliases, limit=15)
        merged_triggers = _merge_lists(_json_list(existing["trigger_words"]), trigger_words, limit=24)
        merged_modes = _merge_lists(_json_list(existing["match_modes"]), match_modes, limit=5)
        merged_pillars = _merge_lists(_json_list(existing["pillars"]), pillars, limit=6)
        merged_usage = usage_guide if (incoming_wins and data.get("usage_guide")) else existing["usage_guide"]
        merged_raw = raw_description if (incoming_wins and raw_description) else (existing["raw_description"] or raw_description)
        merged_img = image_url if (image_url and (incoming_wins or not existing["image_url"])) else existing["image_url"]
        merged_clip = clip_url if (clip_url and (incoming_wins or not existing["clip_url"])) else existing["clip_url"]
        merged_src = source_url if (source_url and (incoming_wins or not existing["source_url"])) else existing["source_url"]
        merged_src_type = source_type if incoming_wins else existing["source_type"]
        # Preserve classic status if already classic and incoming is just a low-priority reddit trend; otherwise allow update.
        merged_status = existing["status"] if existing["source_type"] in ("curated", "manual") and not incoming_wins else status
        merged_pop = max(float(existing["popularity_score"]), popularity)
        merged_local_img = local_image_path or existing["local_image_path"]
        merged_local_clip = local_clip_path or existing["local_clip_path"]

        text_changed = (
            merged_name != existing["name"]
            or merged_usage != existing["usage_guide"]
            or json.dumps(merged_triggers, ensure_ascii=False) != existing["trigger_words"]
            or json.dumps(merged_aliases, ensure_ascii=False) != existing["aliases"]
            or json.dumps(merged_pillars, ensure_ascii=False) != existing["pillars"]
        )

        self.conn.execute(
            """
            UPDATE memes SET
                name = ?, aliases = ?, trigger_words = ?, match_modes = ?,
                usage_guide = ?, raw_description = ?, pillars = ?,
                image_url = ?, clip_url = ?, source_url = ?, source_type = ?,
                status = ?, popularity_score = ?,
                local_image_path = ?, local_clip_path = ?,
                embedding = CASE WHEN ? THEN NULL ELSE embedding END,
                embedding_model = CASE WHEN ? THEN '' ELSE embedding_model END,
                updated_at = ?
            WHERE id = ?
            """,
            (
                merged_name,
                json.dumps(merged_aliases, ensure_ascii=False),
                json.dumps(merged_triggers, ensure_ascii=False),
                json.dumps(merged_modes, ensure_ascii=False),
                merged_usage,
                merged_raw,
                json.dumps(merged_pillars, ensure_ascii=False),
                merged_img,
                merged_clip,
                merged_src,
                merged_src_type,
                merged_status,
                merged_pop,
                merged_local_img,
                merged_local_clip,
                1 if text_changed else 0,
                1 if text_changed else 0,
                now,
                existing["id"],
            ),
        )
        self.conn.commit()
        return int(existing["id"]), "updated"

    def update_meme_fields(self, id_or_slug: int | str, fields: dict[str, Any]) -> dict[str, Any] | None:
        existing = self.get_meme(id_or_slug)
        if existing is None:
            return None
        allowed = {
            "name", "aliases", "trigger_words", "match_modes", "usage_guide",
            "raw_description", "pillars", "image_url", "clip_url", "source_url",
            "status", "popularity_score", "local_image_path", "local_clip_path",
        }
        updates: dict[str, Any] = {}
        invalidate_embed = False
        for k, v in fields.items():
            if k not in allowed or v is None:
                continue
            if k in ("aliases", "trigger_words", "match_modes", "pillars"):
                updates[k] = json.dumps(_json_list(v), ensure_ascii=False)
                invalidate_embed = True
            elif k == "usage_guide":
                updates[k] = enforce_word_limit(str(v), max_words=20)
                invalidate_embed = True
            elif k == "name":
                updates[k] = str(v).strip()
                invalidate_embed = True
            elif k == "raw_description":
                updates[k] = str(v).strip()
                invalidate_embed = True
            elif k == "popularity_score":
                updates[k] = float(v)
            else:
                updates[k] = str(v).strip()
        if not updates:
            return existing
        set_parts = [f"{col} = ?" for col in updates]
        params: list[Any] = list(updates.values())
        if invalidate_embed:
            set_parts.extend(["embedding = NULL", "embedding_model = ''"])
        set_parts.append("updated_at = ?")
        params.append(_now_iso())
        params.append(existing["id"])
        self.conn.execute(f"UPDATE memes SET {', '.join(set_parts)} WHERE id = ?", params)
        self.conn.commit()
        return self.get_meme(existing["id"])

    def delete_meme(self, id_or_slug: int | str) -> bool:
        existing = self.get_meme(id_or_slug)
        if existing is None:
            return False
        self.conn.execute("DELETE FROM memes WHERE id = ?", (existing["id"],))
        self.conn.commit()
        return True

    def save_embeddings(self, pairs: list[tuple[int, bytes, str]]) -> None:
        now = _now_iso()
        self.conn.executemany(
            "UPDATE memes SET embedding = ?, embedding_model = ?, updated_at = ? WHERE id = ?",
            [(vec_bytes, model_name, now, meme_id) for meme_id, vec_bytes, model_name in pairs],
        )
        self.conn.commit()

    def get_missing_embeddings(self, model_name: str, force: bool = False) -> list[dict[str, Any]]:
        if force:
            rows = self.conn.execute("SELECT * FROM memes ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM memes WHERE embedding IS NULL OR embedding_model != ? ORDER BY id",
                (model_name,),
            ).fetchall()
        return [self.row_to_dict(r) for r in rows if r is not None]  # type: ignore[misc]

    def get_all_embeddings(self, model_name: str | None = None) -> tuple[list[int], np.ndarray]:
        if model_name:
            rows = self.conn.execute(
                "SELECT id, embedding FROM memes WHERE embedding IS NOT NULL AND embedding_model = ? ORDER BY id",
                (model_name,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, embedding FROM memes WHERE embedding IS NOT NULL ORDER BY id"
            ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        ids = [int(r["id"]) for r in rows]
        vecs = [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
        dim = vecs[0].shape[0]
        filtered_ids: list[int] = []
        filtered_vecs: list[np.ndarray] = []
        for mid, vec in zip(ids, vecs):
            if vec.shape[0] == dim:
                filtered_ids.append(mid)
                filtered_vecs.append(vec)
        return filtered_ids, np.vstack(filtered_vecs).astype(np.float32)

    def list_memes(
        self,
        status: str | None = None,
        pillar: str | None = None,
        source_type: str | None = None,
        q: str | None = None,
        limit: int = 60,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where: list[str] = []
        params: list[Any] = []
        if status and status != "all":
            where.append("status = ?")
            params.append(status)
        if source_type and source_type != "all":
            where.append("source_type = ?")
            params.append(source_type)
        if pillar and pillar != "all":
            where.append("pillars LIKE ?")
            params.append(f"%{pillar}%")
        if q and q.strip():
            like = f"%{q.strip()}%"
            where.append("(name LIKE ? OR aliases LIKE ? OR trigger_words LIKE ? OR usage_guide LIKE ?)")
            params.extend([like, like, like, like])
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        total = int(self.conn.execute(f"SELECT COUNT(*) FROM memes {clause}", params).fetchone()[0])
        rows = self.conn.execute(
            f"SELECT * FROM memes {clause} ORDER BY popularity_score DESC, id DESC LIMIT ? OFFSET ?",
            [*params, int(limit), int(offset)],
        ).fetchall()
        return [self.row_to_dict(r) for r in rows if r is not None], total  # type: ignore[misc]

    def fts_search(self, fts_query: str, limit: int = 40) -> list[tuple[int, float]]:
        """Run FTS5 BM25 query returning list of (meme_id, normalized_score_0_1)."""
        if not fts_query.strip():
            return []
        try:
            rows = self.conn.execute(
                """
                SELECT rowid AS id, bm25(memes_fts, 4.0, 2.5, 4.0, 2.0, 1.0) AS rank
                FROM memes_fts
                WHERE memes_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        if not rows:
            return []
        # bm25 returns negative values (lower is better). Convert smoothly to (0, 1].
        scores: list[tuple[int, float]] = []
        raw_vals = [-float(r["rank"]) for r in rows]
        max_val = max(max(raw_vals), 1e-6)
        for r, rv in zip(rows, raw_vals):
            norm = max(0.0, min(1.0, rv / max_val))
            scores.append((int(r["id"]), norm))
        return scores

    def log_sync_run(
        self,
        job_type: str,
        added: int,
        updated: int,
        status: str,
        notes: str = "",
        started_at: str | None = None,
    ) -> int:
        now = _now_iso()
        cur = self.conn.execute(
            """
            INSERT INTO sync_runs (job_type, started_at, finished_at, added_count, updated_count, status, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (job_type, started_at or now, now, int(added), int(updated), status, notes),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def get_sync_runs(self, limit: int = 15) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM sync_runs ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        total = int(self.conn.execute("SELECT COUNT(*) FROM memes").fetchone()[0])
        embedded = int(self.conn.execute("SELECT COUNT(*) FROM memes WHERE embedding IS NOT NULL").fetchone()[0])
        classic = int(self.conn.execute("SELECT COUNT(*) FROM memes WHERE status = 'classic'").fetchone()[0])
        trending = int(self.conn.execute("SELECT COUNT(*) FROM memes WHERE status = 'trending'").fetchone()[0])
        downloaded_img = int(self.conn.execute("SELECT COUNT(*) FROM memes WHERE local_image_path != ''").fetchone()[0])
        downloaded_clip = int(self.conn.execute("SELECT COUNT(*) FROM memes WHERE local_clip_path != ''").fetchone()[0])
        with_clip_url = int(self.conn.execute("SELECT COUNT(*) FROM memes WHERE clip_url != ''").fetchone()[0])
        by_source_rows = self.conn.execute(
            "SELECT source_type, COUNT(*) AS cnt FROM memes GROUP BY source_type ORDER BY cnt DESC"
        ).fetchall()
        models_rows = self.conn.execute(
            "SELECT embedding_model, COUNT(*) AS cnt FROM memes WHERE embedding_model != '' GROUP BY embedding_model"
        ).fetchall()
        return {
            "total": total,
            "embedded": embedded,
            "classic": classic,
            "trending": trending,
            "downloaded_images": downloaded_img,
            "downloaded_clips": downloaded_clip,
            "with_clip_url": with_clip_url,
            "by_source": {r["source_type"]: int(r["cnt"]) for r in by_source_rows},
            "embedding_models": {r["embedding_model"]: int(r["cnt"]) for r in models_rows},
            "last_syncs": self.get_sync_runs(limit=5),
        }
