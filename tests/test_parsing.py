"""Unit tests for URL, timestamp, duration, and format selector parsing."""

import unittest

from yt_frames.youtube import (
    build_format_selector,
    extract_start_from_url,
    parse_duration,
    parse_timestamp,
    validate_youtube_url,
)


class TestParsing(unittest.TestCase):
    def test_parse_timestamp_formats(self) -> None:
        self.assertEqual(parse_timestamp(0), 0.0)
        self.assertEqual(parse_timestamp(90), 90.0)
        self.assertEqual(parse_timestamp("12.5"), 12.5)
        self.assertEqual(parse_timestamp("45s"), 45.0)
        self.assertEqual(parse_timestamp("01:30"), 90.0)
        self.assertEqual(parse_timestamp("01:02:03.5"), 3723.5)
        self.assertEqual(parse_timestamp("1m30s"), 90.0)
        self.assertEqual(parse_timestamp("1h2m3s"), 3723.0)

    def test_parse_timestamp_invalid(self) -> None:
        for bad in ("", -1, "-5", "1:99", "abc", "12:60:00"):
            with self.assertRaises(ValueError):
                parse_timestamp(bad)

    def test_parse_duration(self) -> None:
        self.assertIsNone(parse_duration(None))
        self.assertIsNone(parse_duration("full"))
        self.assertIsNone(parse_duration("FULL"))
        self.assertEqual(parse_duration("60"), 60.0)
        self.assertEqual(parse_duration("02:30"), 150.0)
        for bad in (0, "0", -10):
            with self.assertRaises(ValueError):
                parse_duration(bad)

    def test_extract_start_from_url(self) -> None:
        self.assertEqual(extract_start_from_url("https://www.youtube.com/watch?v=abc&t=90"), 90.0)
        self.assertEqual(extract_start_from_url("https://youtu.be/abc?t=1m30s"), 90.0)
        self.assertEqual(extract_start_from_url("https://youtu.be/abc#t=15s"), 15.0)
        self.assertEqual(extract_start_from_url("https://youtu.be/abc"), 0.0)

    def test_build_format_selector(self) -> None:
        selector = build_format_selector(144)
        self.assertIn("height<=144", selector)
        self.assertIn("vcodec^=avc1", selector)
        with self.assertRaises(ValueError):
            build_format_selector(0)

    def test_validate_youtube_url(self) -> None:
        self.assertEqual(
            validate_youtube_url(" https://youtu.be/jNQXAC9IVRw "),
            "https://youtu.be/jNQXAC9IVRw",
        )
        self.assertEqual(
            validate_youtube_url("https://www.youtube.com/watch?v=jNQXAC9IVRw"),
            "https://www.youtube.com/watch?v=jNQXAC9IVRw",
        )
        for bad in (
            "",
            "file:///etc/passwd",
            "http://127.0.0.1:8000/secret",
            "https://evil.com/watch?v=123",
            "--exec=calc",
            "https://youtu.be/",
        ):
            with self.assertRaises(ValueError):
                validate_youtube_url(bad)


if __name__ == "__main__":
    unittest.main()
