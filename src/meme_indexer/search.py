"""Hybrid keyword + FTS5 + offline semantic search and script-to-meme matching."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from meme_indexer.db import MemeDB
from meme_indexer.embeddings import OfflineEmbedder

# Light Tone Guard keywords (EN + ID) to avoid dropping comedy memes on solemn moments.
SOLEMN_TERMS = {
    "funeral", "passed away", "tragedy", "died", "death", "grief", "mourning",
    "genocide", "suicide", "victim", "cancer", "memorial", "cemetery", "heartbreak",
    "meninggal", "wafat", "duka", "tragedi", "pemakaman", "korban", "bunuh diri",
    "kematian", "berduka", "bencana besar", "kanker", "trauma",
}

_ID_EN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "of", "to",
    "for", "and", "or", "but", "with", "that", "this", "it", "be", "by", "as",
    "yang", "yg", "dan", "di", "ke", "dari", "ini", "itu", "atau", "untuk",
    "dengan", "pada", "adalah", "bisa", "akan", "sudah", "ada", "tidak", "tak",
    "jika", "kalau", "saat", "ketika", "secara", "sangat", "sedang", "juga",
    "ya", "aja", "saja", "nya", "kita", "kamu", "aku", "saya", "mereka",
}


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[a-zA-Z0-9']+", text or "") if t.strip("'")]


def _build_fts_query(text: str) -> str:
    tokens = [t for t in _tokenize(text) if len(t) >= 2 and t not in _ID_EN_STOPWORDS]
    if not tokens:
        tokens = [t for t in _tokenize(text) if len(t) >= 2]
    if not tokens:
        return ""
    unique = list(dict.fromkeys(tokens))[:10]
    return " OR ".join(f'"{tok}"*' if len(tok) >= 4 else f'"{tok}"' for tok in unique)


def _compute_trigger_score(query_text: str, meme: dict[str, Any]) -> tuple[float, list[str]]:
    q_norm = re.sub(r"\s+", " ", (query_text or "").lower()).strip()
    if not q_norm:
        return 0.0, []
    q_tokens = set(_tokenize(q_norm))
    name = (meme.get("name") or "").lower()
    aliases = [a.lower() for a in (meme.get("aliases") or [])]
    triggers = [t.lower() for t in (meme.get("trigger_words") or [])]

    best = 0.0
    hits: list[str] = []

    if q_norm == name or q_norm in aliases:
        best = max(best, 1.0)
        hits.append(f"exact:{meme['name']}")
    elif len(q_norm) >= 3 and re.search(rf"\b{re.escape(q_norm)}\b", name):
        best = max(best, 0.90)
        hits.append(f"name:{q_norm}")

    for trig in triggers:
        if not trig:
            continue
        if q_norm == trig:
            best = max(best, 0.98)
            hits.append(f"trigger:{trig}")
        elif len(trig) >= 3 and re.search(rf"\b{re.escape(trig)}\b", q_norm):
            # Longer multi-word trigger matches are even stronger signals.
            w = 0.92 if " " in trig else 0.84
            best = max(best, w)
            hits.append(f"trigger:{trig}")
        elif " " in trig:
            trig_toks = [t for t in _tokenize(trig) if t not in _ID_EN_STOPWORDS and len(t) >= 2]
            if len(trig_toks) >= 2 and all(t in q_tokens for t in trig_toks):
                best = max(best, 0.90)
                hits.append(f"phrase:{trig}")
        elif len(q_norm) >= 3 and trig.startswith(q_norm) and len(trig.split()) == 1:
            best = max(best, 0.55)
            hits.append(f"prefix:{trig}")

    # Token overlap boost when query is a short phrase or name tokens overlap.
    name_tokens = {t for t in _tokenize(name) if t not in _ID_EN_STOPWORDS and len(t) >= 3}
    meaningful_q = {t for t in q_tokens if t not in _ID_EN_STOPWORDS and len(t) >= 3}
    if name_tokens and meaningful_q:
        overlap = name_tokens & meaningful_q
        if overlap:
            ratio = len(overlap) / max(len(name_tokens), 1)
            best = max(best, 0.45 + 0.35 * ratio)
            hits.extend(f"tok:{t}" for t in sorted(overlap)[:3])

    dedup_hits = list(dict.fromkeys(hits))[:4]
    return min(1.0, best), dedup_hits


def hybrid_search(
    db: MemeDB,
    embedder: OfflineEmbedder,
    query: str,
    context: str = "",
    mode: str = "all",
    status: str | None = None,
    pillar: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Run hybrid Trigger + FTS5 + Offline Semantic search over memes.db."""
    q_clean = (query or "").strip()
    ctx_clean = (context or "").strip()
    combined_text = f"{q_clean}. {ctx_clean}".strip(". ") if ctx_clean else q_clean
    if not combined_text:
        rows, _ = db.list_memes(status=status, pillar=pillar, limit=limit)
        return rows

    # 1. Fetch semantic similarity against all cached embeddings.
    sem_scores: dict[int, float] = {}
    emb_ids, emb_mat = db.get_all_embeddings(model_name=embedder.model_name)
    if emb_ids and emb_mat.shape[0] > 0:
        q_vec = embedder.embed_query(combined_text)
        sims = emb_mat @ q_vec
        for mid, raw_sim in zip(emb_ids, sims):
            # Cosine sim for MiniLM multilingual typically spans ~0.05..0.85; clamp negatives cleanly.
            sem_scores[mid] = max(0.0, float(raw_sim))

    # 2. Fetch FTS5 BM25 scores.
    fts_scores = dict(db.fts_search(_build_fts_query(combined_text), limit=80))

    # 3. Build candidate pool (top semantic + FTS + direct LIKE fallback for trigger matching).
    top_sem_ids = [
        mid for mid, _ in sorted(sem_scores.items(), key=lambda x: x[1], reverse=True)[:100]
    ]
    like_ids: list[int] = []
    q_terms = [t for t in _tokenize(q_clean) if len(t) >= 2 and t not in _ID_EN_STOPWORDS][:5]
    if not q_terms and q_clean:
        q_terms = [q_clean.lower()]
    for term in q_terms:
        like = f"%{term}%"
        found = db.conn.execute(
            "SELECT id FROM memes WHERE LOWER(name) LIKE ? OR LOWER(aliases) LIKE ? OR LOWER(trigger_words) LIKE ? LIMIT 30",
            (like, like, like),
        ).fetchall()
        like_ids.extend(int(r["id"]) for r in found)

    cand_ids = list(dict.fromkeys([*top_sem_ids, *fts_scores.keys(), *like_ids]))
    if not cand_ids:
        return []

    placeholders = ",".join("?" for _ in cand_ids)
    rows = db.conn.execute(f"SELECT * FROM memes WHERE id IN ({placeholders})", cand_ids).fetchall()

    # Adaptive weights: short keyword queries lean on trigger/FTS; longer situational phrases lean on semantics.
    q_word_count = len(_tokenize(q_clean))
    if q_word_count <= 2 and not ctx_clean:
        w_trig, w_fts, w_sem, w_pop = 0.50, 0.20, 0.24, 0.06
    else:
        w_trig, w_fts, w_sem, w_pop = 0.30, 0.14, 0.50, 0.06

    scored: list[dict[str, Any]] = []
    for row in rows:
        meme = db.row_to_dict(row)
        if meme is None:
            continue
        if status and status != "all" and meme["status"] != status:
            continue
        if pillar and pillar != "all":
            if not any(pillar.lower() in p.lower() for p in meme["pillars"]):
                continue
        if mode and mode != "all":
            if mode not in (meme.get("match_modes") or []):
                continue

        trig_score, trig_hits = _compute_trigger_score(combined_text, meme)
        # Check bare query trigger separately if context was provided so exact words still shine.
        if ctx_clean:
            q_trig, q_hits = _compute_trigger_score(q_clean, meme)
            if q_trig > trig_score:
                trig_score = q_trig
                trig_hits = q_hits

        fts_score = fts_scores.get(meme["id"], 0.0)
        sem_score = sem_scores.get(meme["id"], 0.0)
        pop_score = max(0.0, min(1.0, float(meme.get("popularity_score", 0.5))))

        total = w_trig * trig_score + w_fts * fts_score + w_sem * sem_score + w_pop * pop_score

        if trig_score >= 0.80:
            reason = f"Literal/Trigger ({', '.join(trig_hits[:2])})"
        elif sem_score >= 0.42:
            reason = f"Semantic Situational (cos={sem_score:.2f})"
        elif fts_score >= 0.40:
            reason = f"Keyword/FTS Match (fts={fts_score:.2f})"
        else:
            reason = f"Hybrid Match (sem={sem_score:.2f})"

        meme["score"] = round(float(total), 4)
        meme["trigger_score"] = round(float(trig_score), 4)
        meme["fts_score"] = round(float(fts_score), 4)
        meme["semantic_score"] = round(float(sem_score), 4)
        meme["match_reason"] = reason
        scored.append(meme)

    scored.sort(key=lambda m: (-m["score"], -m["trigger_score"], -m["semantic_score"], -m["popularity_score"]))
    return scored[:limit]


def _split_sentences(script_text: str) -> list[str]:
    """Split script text into clean spoken beats preserving approximate order."""
    # Remove obvious stage tags like [VISUAL: ...] or [MUSIC: ...] if present.
    cleaned = re.sub(r"\[[^\]]{0,120}\]", " ", script_text or "")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    beats: list[str] = []
    for line in lines:
        parts = re.split(r"(?<=[.!?])\s+", line)
        for p in parts:
            p = p.strip()
            if len(p.split()) >= 2:
                beats.append(p)
    return beats


def _is_solemn_beat(text: str) -> bool:
    low = (text or "").lower()
    return any(re.search(rf"\b{re.escape(term)}\b", low) for term in SOLEMN_TERMS)


def _format_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def match_script(
    db: MemeDB,
    embedder: OfflineEmbedder,
    script_text: str,
    wpm: int = 170,
    min_gap_sec: float = 15.0,
    max_gap_sec: float = 30.0,
    top_k: int = 3,
    min_score: float = 0.28,
    ignore_tone_guard: bool = False,
) -> dict[str, Any]:
    """Scan a script and recommend non-duplicate [MEME-PICT] slots every min_gap..max_gap seconds."""
    beats = _split_sentences(script_text)
    if not beats:
        return {"duration_sec": 0, "wpm": wpm, "slots": [], "skipped_solemn": []}

    wps = max(1.0, wpm / 60.0)
    timeline: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, sent in enumerate(beats):
        wc = len(sent.split())
        dur = wc / wps
        start = cursor
        end = cursor + dur
        cursor = end
        timeline.append({
            "index": idx,
            "text": sent,
            "words": wc,
            "start_sec": start,
            "end_sec": end,
            "mid_sec": (start + end) / 2.0,
            "solemn": _is_solemn_beat(sent),
        })

    total_dur = cursor
    skipped_solemn = [
        {"time": _format_ts(b["start_sec"]), "text": b["text"]}
        for b in timeline
        if b["solemn"]
    ]

    # Pre-score every non-solemn beat so window selection picks the sharpest meme moment.
    scored_beats: list[dict[str, Any]] = []
    for b in timeline:
        if b["solemn"] and not ignore_tone_guard:
            continue
        cands = hybrid_search(db, embedder, b["text"], mode="all", limit=max(8, top_k * 3))
        if not cands:
            continue
        top = cands[0]
        if top["score"] >= min_score:
            scored_beats.append({**b, "candidates": cands})

    # Greedy interval scheduler enforcing [min_gap_sec, max_gap_sec] spacing and no duplicate memes.
    slots: list[dict[str, Any]] = []
    used_slugs: set[str] = set()
    window_start = 0.0
    # Allow first meme quickly (as soon as 2s in) if a strong beat exists before max_gap_sec.
    while window_start < total_dur:
        window_end = window_start + max_gap_sec
        in_window = [
            sb for sb in scored_beats
            if sb["start_sec"] >= window_start
            and sb["start_sec"] < window_end
            and (not slots or sb["start_sec"] - slots[-1]["start_sec"] >= min_gap_sec)
        ]
        if not in_window:
            window_start += min_gap_sec
            continue

        # Sort beats in this window by best unused candidate score.
        best_choice = None
        best_beat = None
        best_cands: list[dict[str, Any]] = []
        for sb in in_window:
            unused = [c for c in sb["candidates"] if c["slug"] not in used_slugs]
            if not unused:
                continue
            if best_choice is None or unused[0]["score"] > best_choice["score"]:
                best_choice = unused[0]
                best_beat = sb
                best_cands = unused[:top_k]

        if best_beat is None or best_choice is None:
            window_start += min_gap_sec
            continue

        used_slugs.add(best_choice["slug"])
        display_dur = 1.5
        start_s = best_beat["start_sec"]
        trigger_type = "word_pun" if best_choice.get("trigger_score", 0) >= 0.80 else "situational"

        slots.append({
            "slot": len(slots) + 1,
            "start_sec": round(start_s, 1),
            "timecode": _format_ts(start_s),
            "duration_sec": display_dur,
            "sentence": best_beat["text"],
            "trigger_type": trigger_type,
            "cue_tag": (
                f"[MEME-PICT | {display_dur:.1f}s | slug: {best_choice['slug']} | "
                f"trigger: {trigger_type} | placement: pop-in]"
            ),
            "selected": best_choice,
            "alternatives": best_cands,
        })
        window_start = start_s + min_gap_sec

    return {
        "duration_sec": round(total_dur, 1),
        "duration_fmt": _format_ts(total_dur),
        "word_count": sum(b["words"] for b in timeline),
        "wpm": wpm,
        "min_gap_sec": min_gap_sec,
        "max_gap_sec": max_gap_sec,
        "slots": slots,
        "skipped_solemn": skipped_solemn,
    }
