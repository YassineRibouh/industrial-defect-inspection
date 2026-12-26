"""Offline UI contract tests. No private data or API process needed."""

import base64
import sys
import unittest
from io import BytesIO
from unittest.mock import patch

import app
from PIL import Image


def png(mode, size):
    out = BytesIO()
    Image.new(mode, size).save(out, "PNG")
    return out.getvalue()


class Bench(unittest.TestCase):
    def test_ui(self):
        self.assertEqual(len(app.PRODUCTS), 12)
        self.assertFalse(app.build().analytics_enabled)

    def test_bad_input(self):
        self.assertEqual(app.inspect("../", "good", None), app.EMPTY)
        self.assertIn("JPEG", app.inspect("pcb3", "upload", None))

    @patch("app.httpx.Client")
    def test_upload(self, client):
        raw = png("RGB", (380, 240))
        post = client.return_value.__enter__.return_value.post
        data = dict(
            category="pcb3",
            revision="patchcore-local-v1",
            score=3.0,
            threshold=3.0,
            decision="review",
            inference_ms=83,
            heatmap_png_base64=base64.b64encode(png("L", (224, 224))).decode(),
        )
        post.return_value.json.return_value = data
        result = app.inspect("pcb3", "upload", raw)
        self.assertIn("Review", result)
        self.assertEqual(result.count("data:image/png"), 3)
        self.assertEqual(post.call_args.kwargs["files"]["image"][1], raw)
        data["decision"] = "no_flag"
        self.assertIn("unavailable", app.inspect("pcb3", "upload", raw))
        post.return_value.status_code = 422
        self.assertIn("Invalid photo", app.inspect("pcb3", "upload", raw))


def live():
    with app.httpx.Client(timeout=10, trust_env=False) as client:
        client.get("http://127.0.0.1:7860/").raise_for_status()
        response = client.get(app.API + "/models")
        response.raise_for_status()
        catalog = response.json()
        if sorted(catalog["categories"]) != sorted(app.PRODUCTS):
            raise RuntimeError("Product list mismatch")
    for case, decision in [
        ("defect", "Review"),
        ("good", "No flag"),
        ("alarm", "Review"),
    ]:
        result = app.inspect("pcb3", case, None)
        if decision not in result or result.count("data:image/png") != 3:
            raise RuntimeError(f"Unexpected pcb3 result for {case}")
    print("P4 ready. Gradio, 12 products and three PCB3 predictions verified.")


if __name__ == "__main__" and "--live" in sys.argv:
    live()
elif __name__ == "__main__":
    unittest.main()
