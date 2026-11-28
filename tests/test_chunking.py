"""Unit and local FFmpeg integration tests for windowing, chunking, and extraction."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from yt_frames.extractor import (
    choose_worker_count,
    compute_window,
    extract_frames,
    format_timestamp_hms,
    plan_chunks,
)
from yt_frames.youtube import VideoInfo


class TestChunkingAndWindow(unittest.TestCase):
    def test_compute_window_full_and_clamped(self) -> None:
        self.assertEqual(compute_window(120.0, 0.0, None, False), (0.0, 120.0))
        self.assertEqual(compute_window(120.0, 30.0, None, False), (30.0, 90.0))
        self.assertEqual(compute_window(120.0, 100.0, 60.0, False), (100.0, 20.0))

    def test_compute_window_errors(self) -> None:
        with self.assertRaises(ValueError):
            compute_window(None, 0.0, None, True)
        with self.assertRaises(ValueError):
            compute_window(60.0, 60.0, 10.0, False)
        self.assertEqual(compute_window(None, 5.0, 25.0, True), (5.0, 25.0))

    def test_choose_worker_count(self) -> None:
        self.assertEqual(choose_worker_count(30.0, "https", None), 1)
        self.assertGreaterEqual(choose_worker_count(120.0, "https", None), 2)
        self.assertEqual(choose_worker_count(300.0, "m3u8_native", None), 1)
        self.assertEqual(choose_worker_count(300.0, "m3u8_native", 4), 1)
        self.assertEqual(choose_worker_count(300.0, "https", 3), 3)

    def test_plan_chunks_contiguous_and_aligned(self) -> None:
        chunks = plan_chunks(start_s=10.0, duration_s=125.0, interval_s=1.0, workers=4)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0].start_s, 10.0)
        total = sum(c.duration_s for c in chunks)
        self.assertAlmostEqual(total, 125.0)
        for i in range(len(chunks) - 1):
            self.assertAlmostEqual(chunks[i].start_s + chunks[i].duration_s, chunks[i + 1].start_s)

    def test_format_timestamp_hms(self) -> None:
        self.assertEqual(format_timestamp_hms(0), "00:00:00")
        self.assertEqual(format_timestamp_hms(3661), "01:01:01")
        self.assertEqual(format_timestamp_hms(1.5), "00:00:01.500")

    def test_local_ffmpeg_parallel_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sample_mp4 = tmp_path / "sample_44s.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=44:size=256x144:rate=30",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(sample_mp4),
                ],
                check=True,
            )

            fake_info = VideoInfo(
                video_id="synthetic44",
                title="Synthetic 144p Test",
                source_url="https://youtu.be/synthetic44",
                duration=44.0,
                stream_url=str(sample_mp4),
                http_headers={},
                protocol="https",
                width=256,
                height=144,
                vcodec="avc1",
                ext="mp4",
                is_live=False,
            )

            out_dir = tmp_path / "out"
            with patch("yt_frames.extractor.probe_video", return_value=fake_info):
                result = extract_frames(
                    url="https://youtu.be/synthetic44",
                    duration="full",
                    workers=2,
                    output_dir=out_dir,
                )

            self.assertEqual(result.mode, "parallel")
            self.assertEqual(result.workers_used, 2)
            self.assertEqual(result.frame_count, 44)
            self.assertTrue(result.manifest_path.exists())

            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["frame_count"], 44)
            self.assertEqual(manifest["resolution"], {"width": 256, "height": 144})
            self.assertEqual(manifest["frames"][0]["timestamp_s"], 0.0)
            self.assertEqual(manifest["frames"][-1]["timestamp_s"], 43.0)
            for entry in manifest["frames"]:
                self.assertTrue((out_dir / entry["file"]).exists())


if __name__ == "__main__":
    unittest.main()
