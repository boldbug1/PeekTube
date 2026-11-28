"""Integration tests for the local web UI server and JSON/multipart API."""

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from video_search.cli import main as cli_main
from video_search.embedder import l2_normalize
from video_search.web import create_server, parse_multipart_form


class _WebFakeEmbedder:
    @property
    def model_id(self) -> str:
        return "siglip2"

    def embed_images(self, image_paths, batch_size: int = 32) -> np.ndarray:
        vecs = []
        for path in image_paths:
            with Image.open(path) as img:
                mean_rgb = np.asarray(img.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
            vecs.append(mean_rgb)
        return l2_normalize(np.vstack(vecs))

    def embed_texts(self, texts) -> np.ndarray:
        vecs = []
        for text in texts:
            if "smiling" in text.lower() or "red" in text.lower():
                vecs.append([1.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return l2_normalize(np.vstack(vecs))


def _save_jpeg(path: Path, rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=rgb).save(buf, format="JPEG")
    data = buf.getvalue()
    path.write_bytes(data)
    return data


class TestWebServer(unittest.TestCase):
    def test_parse_multipart_form(self) -> None:
        boundary = "----TestBoundary123"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="video_id"\r\n\r\n'
            "demoVid\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="q.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8") + b"\xff\xd8\xff" + f"\r\n--{boundary}--\r\n".encode("utf-8")

        fields, files = parse_multipart_form(f"multipart/form-data; boundary={boundary}", body)
        self.assertEqual(fields["video_id"], "demoVid")
        self.assertEqual(files["file"], ("q.jpg", b"\xff\xd8\xff"))

    def test_api_endpoints_and_static_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_root = Path(tmp) / "frames"
            vid_dir = frames_root / "demoVid1234"
            vid_dir.mkdir(parents=True)

            _save_jpeg(vid_dir / "frame_000001_00000s.jpg", (250, 10, 10))
            _save_jpeg(vid_dir / "frame_000002_00001s.jpg", (10, 10, 250))
            (vid_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "video_id": "demoVid1234",
                        "title": "Demo Video",
                        "source_url": "https://www.youtube.com/watch?v=demoVid1234",
                        "extracted_duration_s": 2.0,
                        "frames": [
                            {"index": 1, "timestamp_s": 0.0, "timestamp": "00:00:00", "file": "frame_000001_00000s.jpg"},
                            {"index": 2, "timestamp_s": 1.0, "timestamp": "00:00:01", "file": "frame_000002_00001s.jpg"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            server = create_server(
                frames_root=frames_root,
                host="127.0.0.1",
                port=0,
                embedders={"siglip2": _WebFakeEmbedder()},
            )
            base_url = f"http://127.0.0.1:{server.server_port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                # 1. Static HTML
                with urlopen(f"{base_url}/") as r:
                    html = r.read().decode("utf-8")
                    self.assertIn("<dialog id=\"preview-dialog\"", html)

                # 2. List videos
                with urlopen(f"{base_url}/api/videos") as r:
                    videos_resp = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(videos_resp["videos"][0]["video_id"], "demoVid1234")
                    self.assertFalse(videos_resp["videos"][0]["indexed"])

                # 3. Text search (auto-indexes)
                req = Request(
                    f"{base_url}/api/search/text",
                    data=json.dumps({"video_id": "demoVid1234", "query": "smiling male", "top_k": 2}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as r:
                    txt_resp = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(txt_resp["hits"][0]["timestamp_s"], 0.0)
                    self.assertEqual(txt_resp["hits"][0]["image_url"], "/media/demoVid1234/frame_000001_00000s.jpg")

                # 4. Image search by existing frame
                req_sim = Request(
                    f"{base_url}/api/search/image",
                    data=json.dumps({"video_id": "demoVid1234", "frame_file": "frame_000002_00001s.jpg", "top_k": 1}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_sim) as r:
                    img_resp = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(img_resp["hits"][0]["timestamp_s"], 1.0)

                # 5. Multipart image upload search
                img_bytes = _save_jpeg(Path(tmp) / "upload.jpg", (255, 0, 0))
                boundary = "----WebTestUpload"
                mp_body = (
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="video_id"\r\n\r\n'
                    "demoVid1234\r\n"
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="top_k"\r\n\r\n'
                    "1\r\n"
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="file"; filename="upload.jpg"\r\n'
                    "Content-Type: image/jpeg\r\n\r\n"
                ).encode("utf-8") + img_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
                req_up = Request(
                    f"{base_url}/api/search/image",
                    data=mp_body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
                with urlopen(req_up) as r:
                    up_resp = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(up_resp["hits"][0]["timestamp_s"], 0.0)

                # 6. /api/ask with YouTube URL (reusing cached frames without re-extracting)
                req_ask = Request(
                    f"{base_url}/api/ask",
                    data=json.dumps({
                        "url": "https://www.youtube.com/watch?v=demoVid1234",
                        "duration": "full",
                        "query": "smiling male",
                        "top_k": 2,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_ask) as r:
                    ask_resp = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(ask_resp["video_id"], "demoVid1234")
                    self.assertEqual(ask_resp["hits"][0]["timestamp_s"], 0.0)

                # 7. Reject malicious/invalid inputs on /api/ask
                for bad_payload in (
                    {"url": "https://evil.com/watch?v=demoVid1234", "duration": "full", "query": "test"},
                    {"url": "https://youtu.be/demoVid1234", "duration": "dwdwd", "query": "test"},
                    {"url": "--exec=calc", "duration": "full", "query": "test"},
                ):
                    bad_req = Request(
                        f"{base_url}/api/ask",
                        data=json.dumps(bad_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(bad_req)
                    self.assertEqual(ctx.exception.code, 400)

                # Reject fake image upload
                bad_mp = (
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="url"\r\n\r\n'
                    "https://youtu.be/demoVid1234\r\n"
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="file"; filename="evil.jpg"\r\n'
                    "Content-Type: image/jpeg\r\n\r\n"
                ).encode("utf-8") + b"not-a-real-image" + f"\r\n--{boundary}--\r\n".encode("utf-8")
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(
                        Request(
                            f"{base_url}/api/ask",
                            data=bad_mp,
                            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                            method="POST",
                        )
                    )
                self.assertEqual(ctx.exception.code, 400)

                # 8. Media serving + path traversal protection
                with urlopen(f"{base_url}/media/demoVid1234/frame_000001_00000s.jpg") as r:
                    self.assertEqual(r.status, 200)
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(f"{base_url}/media/demoVid1234/manifest.json")
                self.assertEqual(ctx.exception.code, 403)
            finally:
                server.shutdown()
                server.server_close()

    def test_cli_ui_subcommand(self) -> None:
        with unittest.mock.patch("video_search.cli.serve_ui") as mock_serve:
            rc = cli_main(["ui", "--no-open", "--port", "8123"])
            self.assertEqual(rc, 0)
            mock_serve.assert_called_once_with(
                frames_root="./frames",
                host="127.0.0.1",
                port=8123,
                open_browser=False,
            )


if __name__ == "__main__":
    unittest.main()
