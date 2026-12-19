"""Concurrency must preserve checkpoint provenance and avoid duplicate model requests."""

import io
import json
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import LocalModel
from main import run_requests
from agent import CREATIVE_REQUIREMENT
from audits import review_block


class ParallelTests(unittest.TestCase):
    def test_identical_requests_share_one_fetch_but_different_requests_can_overlap(self):
        class Transport:
            def __init__(self):
                self.calls = 0
                self.active = 0
                self.maximum = 0
                self.lock = threading.Lock()

            def open(self, request, timeout):
                with self.lock:
                    self.calls += 1
                    self.active += 1
                    self.maximum = max(self.maximum, self.active)
                time.sleep(0.05)
                with self.lock:
                    self.active -= 1
                return io.BytesIO(
                    json.dumps(
                        {
                            "model": "qwen3.5:9b-q4_K_M",
                            "message": {"content": '{"ready":true}'},
                            "done_reason": "stop",
                            "prompt_eval_count": 7,
                            "eval_count": 5,
                        }
                    ).encode()
                )

        with tempfile.TemporaryDirectory() as tmp:
            transport = Transport()
            models = [LocalModel(cache_dir=tmp) for _ in range(2)]
            for model in models:
                model._opener = transport
            with ThreadPoolExecutor(2) as pool:
                futures = [
                    pool.submit(m.json, "Public system", "Identical public input", max_tokens=40)
                    for m in models
                ]
                results = [f.result() for f in futures]
            self.assertEqual(transport.calls, 1)
            self.assertEqual(sorted(u["cache_hit"] for _, u in results), [False, True])
            self.assertEqual([len(m.usage) for m in models], [1, 1])
            with ThreadPoolExecutor(2) as pool:
                futures = [
                    pool.submit(m.json, "Public system", "Different input " + str(i), max_tokens=40)
                    for i, m in enumerate(models)
                ]
                for future in futures:
                    future.result()
            self.assertEqual(transport.calls, 3)
            self.assertEqual(transport.maximum, 2)

    def test_checkpoints_resume_and_csv_order_survive_out_of_order_completion(self):
        class Agent:
            code_version = "fixture-source"

            def __init__(self, fail=False):
                self.fail = fail

            def run(self, request):
                if self.fail:
                    raise AssertionError("A completed case must resume without inference")
                time.sleep(0.04 if request["case_id"] == "case_0" else 0.005)
                record = {"case_id": request["case_id"]}
                return record, {"request": request, "code_version": self.code_version, "output": record}

        requests = [{"case_id": "case_" + str(i)} for i in range(5)]
        completed = []
        with tempfile.TemporaryDirectory() as tmp:
            records = run_requests(
                requests,
                Agent,
                tmp,
                workers=2,
                progress=lambda r, o, n, total: completed.append(r["case_id"]),
            )
            self.assertNotEqual(completed[0], "case_0")
            self.assertEqual([r["case_id"] for r in records], [r["case_id"] for r in requests])
            self.assertEqual(len(list(Path(tmp).glob("case_*.json"))), 5)
            resumed = run_requests(requests, lambda: Agent(fail=True), tmp, workers=2)
            self.assertEqual(resumed, records)

    def test_indivisible_booking_does_not_imply_a_visible_artwork_requirement(self):
        self.assertFalse(
            CREATIVE_REQUIREMENT.search("Signed indivisible booking, no partial placement.")
        )
        self.assertTrue(CREATIVE_REQUIREMENT.search("Artwork must show a visible pickup selector."))

    def test_approval_checks_the_cleared_crop_instead_of_the_full_master(self):
        class Model:
            def json(self, system, prompt, **kwargs):
                self.payload = json.loads(prompt)
                return {
                    "blocked": False,
                    "reason": "Cleared crop",
                    "mandatory_prelaunch_changes": [],
                }, {}

        model = Model()
        bundle = {
            "scopes": [
                {
                    "scope": {"scope_id": "s"},
                    "current_ad_limits": [{"ad_id": "a", "reason": "Top crop cleared"}],
                    "deliveries": [{"ad": {"ad_id": "a"}, "segments": []}],
                }
            ]
        }
        visuals = {
            "a": {
                "crop_top_pct": None,
                "approved_crop_inspection": {"crop_top_pct": 76, "summary": "No other address"},
            }
        }
        review_block(bundle, visuals, {"scope_id": "s", "ad_id": "a"}, model)
        self.assertEqual(model.payload["visual_evidence"]["crop_top_pct"], 76)
        self.assertIn("cleared crop", model.payload["booking_render_note"])


if __name__ == "__main__":
    unittest.main()
