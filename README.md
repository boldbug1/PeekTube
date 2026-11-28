<div align="center">
  <img src="assets/logo.svg" alt="PeekTube logo" width="110" />
  <h1>PeekTube</h1>
  <p><strong>Ctrl+F for YouTube videos.</strong></p>
  <p>
    Extract 1-second frames from any YouTube link and search across timestamps using natural-language text (e.g. <code>"red apple"</code>) or a reference image.
  </p>

  <p>
    <img src="https://img.shields.io/badge/version-v0.0.1-111318?style=flat-square" alt="Version v0.0.1" />
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/FFmpeg-1fps%20parallel-007808?style=flat-square&logo=ffmpeg&logoColor=white" alt="FFmpeg" />
    <img src="https://img.shields.io/badge/yt--dlp-stream%20probe-ef4444?style=flat-square&logo=youtube&logoColor=white" alt="yt-dlp" />
    <img src="https://img.shields.io/badge/SigLIP2%20%2F%20CLIP-ONNX%20Runtime-5A4FCF?style=flat-square" alt="SigLIP2 / CLIP ONNX" />
  </p>

  <p>
    <code>youtube</code> · <code>frame-extraction</code> · <code>video-search</code> · <code>multimodal-search</code> · <code>siglip2</code> · <code>clip</code> · <code>onnxruntime</code> · <code>ffmpeg</code> · <code>yt-dlp</code>
  </p>
</div>

---

## Screenshots

| Text Search | Image Search |
| :---: | :---: |
| ![PeekTube Text Search](assets/screenshot-text.png) | ![PeekTube Image Search](assets/screenshot-image.png) |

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
- **Minimal Web UI (`video-search ui`)**
  - Floating side-dock to switch between **Text Search** and **Image Search** (drag & drop or click **Find Similar**).
  - Link-first workflow with preset duration selector and lightbox frame preview.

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
video-search text frames\VIDEO_ID "red apple"

# Return all matches above a score threshold
video-search text frames\VIDEO_ID "red apple" --min-score 0.14 --top-k 0

# Search by reference image
video-search image frames\VIDEO_ID query.jpg

# End-to-end from a YouTube URL (extracts if needed -> indexes -> searches)
video-search ask "https://www.youtube.com/watch?v=VIDEO_ID" --text "red apple"
video-search ask "https://www.youtube.com/watch?v=VIDEO_ID" --image query.jpg --duration 01:00
```

*(Note: `peektube` is also installed as a CLI alias when running `pip install -e .`.)*

---

## Project Structure

```text
PeekTube/
├── assets/             # PeekTube SVG logo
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
