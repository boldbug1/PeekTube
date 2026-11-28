# yt-frames

Fast YouTube frame extractor that captures 1 frame per second (configurable) directly from YouTube stream URLs using `yt-dlp` and parallel `ffmpeg` workers.

## Setup (.venv)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Requirements
- Python 3.10+
- `ffmpeg` on `PATH`
- `yt-dlp` (automatically installed in `.venv` via `pip install -e .`)

## Usage

### CLI
```bash
# Extract 1 frame/sec for the full video (default duration = full, default max-height = 144p)
python -m yt_frames "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Extract first 60 seconds
python -m yt_frames "https://youtu.be/dQw4w9WgXcQ" 60

# Extract 2 minutes 30 seconds starting at 01:00 in 480p
python -m yt_frames "https://youtu.be/dQw4w9WgXcQ" --duration 02:30 --start 01:00 --max-height 480
```

If installed via `pip install -e .`, you can also run `yt-frames <url> [duration]`.

### Options
- `url`: YouTube video URL
- `duration` / `--duration`, `-d`: `full` (default), seconds (`60`), or `MM:SS` / `HH:MM:SS`
- `--start`, `-s`: Start offset (default `0`, or `?t=` from URL)
- `--interval`, `-i`: Seconds between frames (default `1`)
- `--max-height`: Max video height (default `144` for fastest extraction)
- `--format`: Output image format: `jpg` (default), `webp`, or `png`
- `--workers`, `-w`: Parallel FFmpeg chunk workers (`auto` by default)
- `--output`, `-o`: Output directory (default `./frames/<video_id>`)
- `--overwrite`: Replace existing frames in the output directory

### Python API
```python
from yt_frames import extract_frames

result = extract_frames("https://youtu.be/dQw4w9WgXcQ", duration="00:30")
print(result.frame_count, result.manifest_path)
```

---

## Multimodal Frame Search (`video-search`)

Search extracted frames using natural-language text (e.g. `"smiling male"`) or a reference image. Uses `fastembed` (ONNX Runtime) with `SigLIP2` (`google/siglip2-base-patch16-224`, default) or `CLIP` (`--model clip`) and stores a fast local NumPy index in `<frames_dir>/.search_index/`.

### CLI Usage
```powershell
# 1. Index an already-extracted frames folder (optional; search commands auto-index if needed)
.\.venv\Scripts\video-search.exe index .\frames\VIDEO_ID

# 2. Search by text -> returns matching timestamps, scene spans, and frame file paths
.\.venv\Scripts\video-search.exe text .\frames\VIDEO_ID "smiling male"

# 3. Search by reference image -> returns most similar frame(s) & timestamps
.\.venv\Scripts\video-search.exe image .\frames\VIDEO_ID .\query.jpg

# 4. All-in-one from a YouTube URL (extracts if needed, indexes if needed, and searches)
.\.venv\Scripts\video-search.exe ask "https://www.youtube.com/watch?v=VIDEO_ID" --text "smiling male"
.\.venv\Scripts\video-search.exe ask "https://www.youtube.com/watch?v=VIDEO_ID" --image .\query.jpg --duration 01:00
```

### Web UI (Local Browser Frontend)
```powershell
# Launch the local web UI (opens http://127.0.0.1:8000)
.\.venv\Scripts\video-search.exe ui
```
From the web UI you can browse extracted frame folders, extract frames from a new YouTube URL, search by text (e.g. `"smiling male"`) or uploaded/existing image, preview frames in a lightbox modal, and jump straight to YouTube timestamps.

### Search Options
- `--top-k`: Maximum matching frames to return (default `10`, `0` = return all)
- `--min-score`: Optional minimum cosine similarity threshold
- `--merge-gap`: Max gap in seconds between matching frames to merge into one time span (default `2.0`)
- `--model`: `siglip2` (default, 768d, highest accuracy) or `clip` (512d, lighter/faster)
- `--json`: Output structured JSON (with `spans` and `hits`)
