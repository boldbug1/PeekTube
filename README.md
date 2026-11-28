# PeekTube

**Ctrl+F for YouTube videos.**  
Extract 1-second frames from any YouTube link and search across timestamps using natural-language text (e.g. `"smiling male"`) or a reference image—via a minimal local web UI or CLI.

---

## Features

- **Fast 1s Frame Extraction (`yt-frames`)**
  - Uses `yt-dlp` stream resolution + FFmpeg HTTP range-seeking (`-ss` before `-i`)—no full video pre-download required.
  - Defaults to `144p` H.264 video-only + JPEG for rapid scanning (configurable up to `720p` / `1080p`).
  - Splits longer videos across parallel FFmpeg workers and falls back automatically to `yt-dlp --download-sections` when needed.
  - Saves deterministic frame files alongside a timestamp `manifest.json`.
- **Local Multimodal Search (`video-search` / `peektube`)**
  - Powered by ONNX Runtime (`fastembed`) with **`siglip2`** (`google/siglip2-base-patch16-224`, default) or **`clip`** (`Qdrant/clip-ViT-B-32`, lighter/faster).
  - Search by **text query** or **reference image** in one shared embedding space stored locally in `<frames_dir>/.search_index/`.
  - Merges adjacent frame hits into scene spans with clickable YouTube `?t=` timestamp links.
- **Minimal Web UI (`peektube ui`)**
  - Floating side-dock to switch between **Text Search**, **Image Search** (drag & drop or click "Find Similar"), and **YouTube Extraction**.
  - Lightbox frame preview with Previous/Next navigation and direct YouTube timestamp links.

---

## Setup

### Prerequisites
- Python 3.10+
- `ffmpeg` on `PATH`

### Install
```powershell
git clone https://github.com/boldbug1/PeekTube.git
cd PeekTube

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

---

## Quick Start

### 1. Launch the Web UI
```powershell
video-search ui
```
*(Starts at `http://127.0.0.1:8000` and opens your browser.)*

### 2. Extract Frames (CLI)
```powershell
# Full video (default: duration=full, max-height=144p, 1 frame/sec)
yt-frames "https://www.youtube.com/watch?v=VIDEO_ID"

# First 1 minute
yt-frames "https://www.youtube.com/watch?v=VIDEO_ID" 60

# 1 minute starting at 02:30 in 480p
yt-frames "https://www.youtube.com/watch?v=VIDEO_ID" --start 02:30 --duration 01:00 --max-height 480
```

### 3. Search Extracted Frames (CLI)
```powershell
# Search by text
video-search text frames\VIDEO_ID "smiling male"

# Return all matches above a score threshold
video-search text frames\VIDEO_ID "smiling male" --min-score 0.14 --top-k 0

# Search by reference image
video-search image frames\VIDEO_ID query.jpg

# End-to-end from a YouTube URL (extracts if needed -> indexes -> searches)
video-search ask "https://www.youtube.com/watch?v=VIDEO_ID" --text "smiling male"
video-search ask "https://www.youtube.com/watch?v=VIDEO_ID" --image query.jpg --duration 01:00
```

*(Note: `peektube` is also installed as a CLI alias when running `pip install -e .`.)*

---

## Project Structure

```text
PeekTube/
├── yt_frames/          # YouTube stream probing & parallel 1fps FFmpeg extractor
├── video_search/       # ONNX SigLIP2/CLIP embedder, NumPy vector index, CLI & Web UI
│   └── static/         # Minimalist frontend (HTML, CSS, JS)
├── tests/              # Unit & local integration test suite
└── pyproject.toml
```

## Running Tests

```powershell
pytest -v
```
