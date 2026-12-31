"""Project paths and runtime configuration for meme-indexer."""

from __future__ import annotations

import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "memes.db"
MODEL_CACHE_DIR = DATA_DIR / "models"
SEED_PATH = DATA_DIR / "seed_curated.json"
DEFAULT_DOWNLOAD_DIR = BASE_DIR / "downloads"
ASSETS_MEME_DIR = Path(
    r"C:\Users\MyNameisJack2261\proj\3-money-making\3-assets\4-images\meme-cache"
)

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

YTDLP_BIN = shutil.which("yt-dlp") or r"C:\Users\MyNameisJack2261\Videos\tool\yt-dlp.exe"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
KYM_DELAY_SEC = 0.6
REQUEST_TIMEOUT_SEC = 20.0
