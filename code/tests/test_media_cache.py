"""Cached media evidence must be reusable and bound to actual asset bytes."""

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from media import MediaInspector


class MediaCacheTests(unittest.TestCase):
    def test_reuse_skips_inference_but_changed_pixels_require_new_inspection(self):
        class Model:
            model = "fixture-local-model"
            context = 12288

            def __init__(self):
                self.calls = 0
                self.usage = []
                self.lock = threading.Lock()

            def json(self, *args, **kwargs):
                self.calls += 1
                usage = {
                    "cache_key": "f" * 64,
                    "provider": "fixture",
                    "model": self.model,
                    "category": "creative_vision",
                    "cache_hit": False,
                    "input_tokens": 1,
                    "output_tokens": 1,
                }
                self.usage.append(usage)
                return {
                    "summary": "inspection " + str(self.calls),
                    "observations": [],
                    "uncertainties": [],
                }, usage

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "media").mkdir()
            asset = root / "media/ad.png"
            Image.new("RGB", (8, 8), "red").save(asset)
            model = Model()
            inspector = MediaInspector(root, model, root / "work")
            inspector.report_cache = root / "cache"
            inspector.local_ocr = lambda image: {"engine": "fixture", "status": "observed", "lines": []}
            first = inspector.inspect("media/ad.png")
            again = inspector.inspect("media/ad.png")
            self.assertEqual(model.calls, 1)
            self.assertEqual(first["summary"], again["summary"])
            self.assertTrue(again["usage"]["cache_hit"])
            Image.new("RGB", (8, 8), "white").save(asset)
            changed = inspector.inspect("media/ad.png")
            self.assertEqual(model.calls, 2)
            self.assertNotEqual(first["sha256"], changed["sha256"])
            self.assertNotEqual(first["summary"], changed["summary"])


if __name__ == "__main__":
    unittest.main()
