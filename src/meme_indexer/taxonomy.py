"""Memeability taxonomy (6 Pillars A-F, 52 parameters) and text helpers."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

# Full 52 memeability parameters organized into the 6 Pillars (A-F).
PILLARS: dict[str, dict[str, object]] = {
    "A": {
        "name": "Recognition & Relatability",
        "params": {
            1: "Relatability",
            2: "Universality",
            3: "Recognizable behavior",
            4: "Shared frustration",
            5: "Shared experience",
            6: "Self-identification",
            7: "Social observation",
        },
    },
    "B": {
        "name": "Humor & Absurdity",
        "params": {
            8: "Absurdity",
            9: "Unexpectedness",
            10: "Irony",
            11: "Incongruity",
            12: "Exaggeration",
            13: "Understatement",
            14: "Deadpan humor",
            15: "Dark humor",
            16: "Anti-humor",
            17: "Nonsensical logic",
            18: "Unintentional comedy",
        },
    },
    "C": {
        "name": "Emotional Intensity",
        "params": {
            19: "Surprise",
            20: "Shock",
            21: "Cringe",
            22: "Secondhand embarrassment",
            23: "Frustration",
            24: "Disbelief",
            25: "Wholesomeness",
            26: "Awe",
            27: "Emotional contrast",
        },
    },
    "D": {
        "name": "Visual & Auditory Identity",
        "params": {
            28: "Distinctive facial expression",
            29: "Distinctive body language",
            30: "Catchphrase",
            31: "Distinctive voice",
            32: "Iconic sound",
            33: "Memorable composition",
            34: "Exaggerated reaction",
            35: "Distinctive character design",
        },
    },
    "E": {
        "name": "Reproducibility & Remixability",
        "params": {
            36: "Easy to imitate",
            37: "Easy to quote",
            38: "Easy to remix",
            39: "Template potential",
            40: "Adaptability",
            41: "Context substitution",
            42: "Character archetype",
            43: "Reaction potential",
            44: "Low reproduction effort",
        },
    },
    "F": {
        "name": "Social & Cultural Characteristics",
        "params": {
            45: "Cultural relevance",
            46: "Community relevance",
            47: "Timeliness",
            48: "Controversial interpretation",
            49: "Social commentary",
            50: "Shared understanding",
            51: "Identity expression",
            52: "Participatory potential",
        },
    },
}

# Keyword heuristics to assign 2-5 concise pillar tags for scraped memes.
_PILLAR_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("A:Relatability", ("relatable", "everyday", "everyone", "office", "school", "work", "mom", "dad", "friend", "relationship", "struggle", "sleep", "money", "bill", "exam")),
    ("A:SharedFrustration", ("frustrat", "annoying", "lag", "bug", "error", "loading", "traffic", "wait", "fail", "broken", "pain")),
    ("A:SocialObservation", ("society", "politics", "corporate", "internet", "twitter", "tiktok", "social media", "trend", "boomer", "gen z", "millennial")),
    ("B:Absurdity", ("absurd", "bizarre", "surreal", "cursed", "weird", "random", "shitpost", "brainrot", "deep-fried", "nonsense", "ridiculous")),
    ("B:Irony", ("ironic", "irony", "sarcas", "mock", "parody", "satire", "contradict", "expectation", "reality", "plot twist", "backfire", "hypocrit")),
    ("B:Exaggeration", ("exaggerat", "dramatic", "extreme", "giant", "huge", "massive", "big", "overreact", "hyperbol", "1000", "infinite", "peak")),
    ("B:Deadpan", ("deadpan", "blank", "unimpressed", "flat", "serious face", "calm", "fine", "staring")),
    ("B:DarkHumor", ("dark", "grim", "doom", "disaster", "burning", "fire", "funeral", "dead", "skull", "rip", "depression", "apocalypse")),
    ("C:Surprise", ("surprise", "shock", "twist", "reveal", "sudden", "unexpected", "what", "nani", "gasp", "disbelief", "stunned")),
    ("C:Cringe", ("cringe", "awkward", "embarrass", "uncomfortable", "sweat", "nervous", "side eye", "yikes", "regret")),
    ("C:Awe", ("awe", "amazing", "epic", "masterpiece", "cinema", "legend", "chad", "goat", "impressive", "respect", "win", "victory")),
    ("C:Wholesome", ("wholesome", "cute", "heartwarming", "happy", "love", "hug", "smile", "cat", "dog", "pup", "vibing", "chill")),
    ("D:FacialExpression", ("face", "expression", "look", "stare", "smile", "smirk", "cry", "laugh", "eyebrow", "glare", "frown", "grin", "reaction image", "reaction")),
    ("D:BodyLanguage", ("pointing", "standing", "looking up", "shrug", "falling", "running", "dancing", "walking", "sitting", "hands", "pose", "t-pose")),
    ("D:Catchphrase", ("phrase", "quote", "saying", "caption", "copypasta", "catchphrase", "line", "dialogue", "said", "says")),
    ("D:CharacterDesign", ("cartoon", "anime", "character", "bunny", "doge", "pepe", "frog", "cat", "spongebob", "batman", "spider-man", "wojak")),
    ("E:Template", ("exploitable", "template", "object labeling", "format", "caption", "snowclone", "macro", "two-panel", "four-panel", "panel", "overlay", "remix")),
    ("E:Reaction", ("reaction", "reply", "respond", "when you", "tfw", "mfw", "pov", "me when")),
    ("E:Archetype", ("virgin", "chad", "guy", "girl", "boss", "noob", "pro", "clown", "npc", "boomer", "sigma", "gigachad", "enjoyer")),
    ("F:CulturalRelevance", ("viral", "tiktok", "twitter", "reddit", "youtube", "twitch", "movie", "tv", "show", "film", "game", "gaming", "series", "news", "celebrity")),
    ("F:CommunityJoke", ("anime", "gaming", "programmer", "finance", "crypto", "fandom", "minecraft", "fortnite", "roblox", "jujutsu", "jojo", "discord")),
]

_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "and",
    "or", "but", "as", "not", "no", "so", "if", "when", "who", "what", "why",
    "how", "into", "about", "also", "known", "meme", "memes", "image", "picture",
    "refers", "referring", "series", "exploitable", "format", "template",
    "macro", "photo", "screenshot", "character", "online", "internet", "used",
    "usually", "often", "people", "typically", "features", "featuring", "depicting",
}

_BOILERPLATE_PATTERNS = [
    r"^\s*[^.,;:\n]{1,60}?\s+(?:is|are)\s+(?:a|an|the)\s+(?:viral\s+)?(?:internet\s+)?(?:meme|reaction\s+image|exploitable(?:\s+image)?|image\s+macro|catchphrase|copypasta|trend|video(?:\s+format)?)\s+(?:featuring|depicting|showing|of|from|used\s+to|that)\s+",
    r"^\s*[^.,;:\n]{1,60}?\s+refers\s+to\s+(?:a|an|the)\s+",
    r"\balso\s+known\s+(?:simply\s+)?as\s+[^.,;]+[,;]\s*",
    r"\bwhich\s+(?:circulated|went\s+viral|became\s+popular|originated)\s+in\s+[A-Za-z]+\s+\d{4}[,;]?\s*",
    r"\s*\|\s*Know\s+Your\s+Meme\s*$",
]


def slugify(text: str) -> str:
    """Create a deterministic ASCII slug suitable for deduplication and filenames."""
    normalized = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    normalized = normalized.lower()
    normalized = re.sub(r"['\"’`]", "", normalized)
    normalized = re.sub(r"[^a-z0-9]+", "-", normalized)
    return normalized.strip("-") or "meme-entry"


def enforce_word_limit(text: str, max_words: int = 20) -> str:
    """Clamp text cleanly to at most `max_words` whitespace-delimited words."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return "Reaction meme for ironic, exaggerated, or relatable moments."
    words = cleaned.split(" ")
    if len(words) <= max_words:
        return cleaned if cleaned[-1] in ".!?" else cleaned + "."
    clipped = words[:max_words]
    # Trim trailing dangling connectors/prepositions for readability.
    dangling = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or", "but", "by", "as", "that", "which", "who", "from", "into"}
    while len(clipped) > 6 and clipped[-1].lower().strip(",;:") in dangling:
        clipped.pop()
    result = " ".join(clipped).rstrip(",;:-–—")
    if not result.endswith((".", "!", "?")):
        result += "."
    return result


def compress_usage_guide(text: str, name: str = "", max_words: int = 20) -> str:
    """Strip KnowYourMeme boilerplate and compress to a concise <=20-word usage guide."""
    raw = re.sub(r"<[^>]+>", " ", text or "")
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return enforce_word_limit(f"Use {name or 'this meme'} for exaggerated ironic or reaction moments.", max_words)

    cleaned = raw
    for pat in _BOILERPLATE_PATTERNS:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE).strip()

    # Prefer a clause that states usage ("used to...", "representing...", etc.)
    usage_match = re.search(
        r"\b((?:used|typically used|often used|commonly used|posted|shared)\s+to\s+[^.!?\n]+)",
        raw,
        flags=re.IGNORECASE,
    )
    if usage_match:
        candidate = usage_match.group(1).strip()
        candidate = candidate[0].upper() + candidate[1:]
        return enforce_word_limit(candidate, max_words)

    # Otherwise take the first concise sentence.
    first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0].strip()
    if len(first_sentence.split()) < 4:
        first_sentence = re.split(r"(?<=[.!?])\s+", raw, maxsplit=1)[0].strip()
    if first_sentence:
        first_sentence = first_sentence[0].upper() + first_sentence[1:]
    return enforce_word_limit(first_sentence, max_words)


def infer_pillars(
    name: str,
    description: str = "",
    keywords: Iterable[str] | None = None,
    max_tags: int = 4,
) -> list[str]:
    """Return 2-4 pillar tags from A-F matching the meme's name, description, and keywords."""
    blob = " ".join([name or "", description or "", " ".join(keywords or [])]).lower()
    scored: list[tuple[int, str]] = []
    seen_groups: set[str] = set()
    for tag, hints in _PILLAR_RULES:
        hits = sum(1 for h in hints if h in blob)
        if hits > 0:
            scored.append((hits, tag))
    scored.sort(key=lambda x: (-x[0], x[1]))

    selected: list[str] = []
    # First pass: maximize pillar diversity (one tag per pillar letter A-F).
    for _, tag in scored:
        grp = tag.split(":", 1)[0]
        if grp not in seen_groups:
            selected.append(tag)
            seen_groups.add(grp)
        if len(selected) >= max_tags:
            return selected
    # Second pass: fill remaining slots with highest-scoring tags.
    for _, tag in scored:
        if tag not in selected:
            selected.append(tag)
        if len(selected) >= max_tags:
            return selected
    # Guarantee at least 2 useful pillar tags.
    for fallback in ("A:Relatability", "E:Reaction", "D:FacialExpression"):
        if len(selected) >= 2:
            break
        if fallback not in selected:
            selected.append(fallback)
    return selected[:max_tags]


def extract_trigger_words(
    name: str,
    keywords: Iterable[str] | None = None,
    aliases: Iterable[str] | None = None,
    max_terms: int = 12,
) -> list[str]:
    """Extract clean normalized trigger words/phrases for literal word-play matching."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        t = re.sub(r"\s+", " ", (term or "").strip().lower())
        t = t.strip(".,!?;:\"'()[]{}")
        if len(t) < 2 or t in seen or t in _STOPWORDS:
            return
        seen.add(t)
        terms.append(t)

    _add(name)
    for alias in aliases or []:
        _add(alias)
    for kw in keywords or []:
        _add(kw)

    # Individual meaningful words from the meme name and aliases.
    for src in [name, *(aliases or [])]:
        for tok in re.findall(r"[a-zA-Z0-9']+", (src or "").lower()):
            tok = tok.strip("'")
            if len(tok) >= 3 and tok not in _STOPWORDS:
                _add(tok)

    return terms[:max_terms]


def infer_match_modes(name: str, description: str = "", pillars: Iterable[str] | None = None) -> list[str]:
    """Classify meme into one or more matching modes: word_pun, situational, reaction."""
    modes: list[str] = []
    blob = f"{name} {description}".lower()
    p_set = set(pillars or [])
    if "D:Catchphrase" in p_set or any(k in blob for k in ("pun", "phrase", "saying", "wordplay", "literal")):
        modes.append("word_pun")
    if "E:Reaction" in p_set or "D:FacialExpression" in p_set or "reaction" in blob:
        modes.append("reaction")
    if any(p.startswith(("A:", "B:", "C:")) for p in p_set) or not modes:
        modes.append("situational")
    return modes
