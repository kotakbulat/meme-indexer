# Local Meme Indexer (Offline Hybrid Search + Web App)

Indexer meme lokal 100% offline untuk workflow editing video (`extra-meme-pict.md`).
Menggabungkan **SQLite + FTS5** dan **embedding ONNX multibahasa offline** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via `fastembed`) sehingga query **Bahasa Indonesia maupun Bahasa Inggris** dapat mencocokkan meme literal (`"big"` → Big Chungus) maupun situasional (`"karakter wanita yg secara fisik besar"` → Willem Dafoe / Bruno Mars Looking Up).

## Setup (Sudah Siap Pakai)

Environment Python 3.12 dikelola dengan `uv` di `.venv\`.

```powershell
cd C:\Users\MyNameisJack2261\proj\2-ai-workplace\10-antigravity\meme-indexer
.\.venv\Scripts\meme-indexer.exe init
```

## Perintah CLI Utama

```powershell
# Cari meme (100% offline setelah init)
.\.venv\Scripts\meme-indexer.exe search "big" --limit 5
.\.venv\Scripts\meme-indexer.exe search "win" --limit 5
.\.venv\Scripts\meme-indexer.exe search "karakter wanita yg secara fisik besar" --limit 5 --json

# Otomatis petakan skrip video ke slot [MEME-PICT] tiap 15-30 detik
.\.venv\Scripts\meme-indexer.exe match-script path\to\script.txt --wpm 170 --min-gap 15 --max-gap 30

# Download gambar (opsional + klip pendek YouTube via yt-dlp)
.\.venv\Scripts\meme-indexer.exe download big-chungus --out "C:\Users\MyNameisJack2261\proj\3-money-making\3-assets\4-images\meme-cache"
.\.venv\Scripts\meme-indexer.exe download nah-id-win --include-clip

# Update database meme klasik & trending
.\.venv\Scripts\meme-indexer.exe sync-classic --kym-pages 2 --max-kym-enrich 25
.\.venv\Scripts\meme-indexer.exe sync-trending --reddit-count 25

# Tambah meme tertentu dari URL KnowYourMeme atau manual
.\.venv\Scripts\meme-indexer.exe add-url "https://knowyourmeme.com/memes/absolute-cinema"
.\.venv\Scripts\meme-indexer.exe add --name "My Meme" --usage "Dipakai saat sesuatu sangat ironis." --triggers "ironis,gagal"

# Statistik & Jalankan Web App lokal
.\.venv\Scripts\meme-indexer.exe stats
.\.venv\Scripts\meme-indexer.exe serve --port 8765
```

Web App lokal terbuka di `http://127.0.0.1:8765` dengan 3 tab: **Search & Gallery**, **Script Matcher**, dan **Add & Sync**.

## Arsitektur Data

- `data/memes.db`: SQLite WAL + FTS5 + vector embeddings float32.
- `data/models/`: Cache lokal model ONNX (tidak butuh internet setelah download pertama).
- `data/seed_curated.json`: Starter pack meme klasik & viral dengan `usage_guide` ≤20 kata dan tag pilar A–F.
- `downloads/`: Folder default penyimpanan gambar/klip yang di-download on-demand.
