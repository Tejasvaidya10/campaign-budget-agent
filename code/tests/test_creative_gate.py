"""Funding must be supported by the named current approval and its booked media."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from creative_gate import creative_conditions, missing_positive_checks
from evidence import EvidenceStore, read_requests


class CreativeFundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = ROOT.parent / "dataset"
        if not dataset.exists():
            raise unittest.SkipTest("Requires contest dataset")
        cls.store = EvidenceStore(dataset)
        cls.requests = {r["case_id"]: r for r in read_requests(dataset / "marketing_requests.csv")}

    def exercise_gate(self, case, good, bad, observation, bad_observation, timestamp):
        bundle = self.store.query_case_evidence(self.requests[case])
        group = bundle["scopes"][0]
        sid = group["scope"]["scope_id"]

        def record(aid):
            return {
                "allocations_json": [
                    {"ad_variant_id": aid, "scope": {"scope_id": sid}, "allocation_usd": 1}
                ]
            }

        def proof(aid, status, detail):
            conditions = creative_conditions(self.requests[case], group, aid)
            self.assertTrue(conditions)
            return {
                "scope_id": sid,
                "ad_id": aid,
                "conditions": conditions,
                "frames": [{"timestamp_ms": timestamp}],
                "checks": [
                    {"index": i, "clause": q["clause"], "status": status, "observed_evidence": detail}
                    for i, q in enumerate(conditions)
                ],
            }

        self.assertTrue(missing_positive_checks(bundle, record(good), {}))
        trace = {
            "creative_approval_checks": [
                proof(good, "pass", observation),
                proof(bad, "violation", bad_observation),
            ]
        }
        self.assertFalse(missing_positive_checks(bundle, record(good), trace))
        self.assertTrue(missing_positive_checks(bundle, record(bad), trace))
        trace["creative_approval_checks"][0]["checks"][0]["observed_evidence"] = ""
        self.assertTrue(missing_positive_checks(bundle, record(good), trace))

    def test_241_tracks_visible_edition_and_forbidden_label(self):
        self.exercise_gate(
            "case_241",
            "ad_211",
            "ad_210",
            "API Platform Engineering cover. Full title has no industry qualifier.",
            "Cover explicitly says for Financial Services.",
            None,
        )

    def test_391_requires_observed_shared_meal_table_in_played_window(self):
        self.exercise_gate(
            "case_391",
            "ad_221",
            "ad_220",
            "Family shares a meal around the table at 5800 ms.",
            "Only individual mug and kitchen shots in the served window.",
            5800,
        )

    def test_52_uses_signed_crop_and_catalog_caption(self):
        from creative_gate import approved_crop, clause_surface

        b = self.store.query_case_evidence(self.requests["case_52"])
        group = next(
            g for g in b["scopes"] if any(l["ad_id"] == "ad_71" for l in g["current_ad_limits"])
        )
        clauses = creative_conditions(b["request"], group, "ad_71")
        self.assertEqual(approved_crop(clauses), 76)
        self.assertTrue(any("another store address" in c["clause"] for c in clauses))
        self.assertEqual(
            clause_surface("The supplied catalog caption and CTA stay unchanged."), "catalog"
        )

    def test_162_checks_learn_more_in_catalog(self):
        from creative_gate import clause_surface

        b = self.store.query_case_evidence(self.requests["case_162"])
        group = next(
            g for g in b["scopes"] if any(l["ad_id"] == "ad_75" for l in g["current_ad_limits"])
        )
        clause = next(
            c["clause"]
            for c in creative_conditions(b["request"], group, "ad_75")
            if "Learn More" in c["clause"]
        )
        self.assertEqual(clause_surface(clause), "catalog")

    def test_236_undetermined_funding_requires_focused_recheck(self):
        from creative_gate import check_passed, required_video_missing

        b = self.store.query_case_evidence(self.requests["case_236"])
        group = next(
            g for g in b["scopes"] if any(l["ad_id"] == "ad_13" for l in g["current_ad_limits"])
        )
        conditions = creative_conditions(b["request"], group, "ad_13")
        clause = next(c["clause"] for c in conditions if "pickup-time" in c["clause"])
        self.assertTrue(required_video_missing(clause, "text-only"))
        self.assertFalse(required_video_missing(clause, "video"))
        checks = [
            {
                "index": i,
                "clause": c["clause"],
                "status": "uncertain",
                "observed_evidence": "No decisive result.",
            }
            for i, c in enumerate(conditions)
        ]
        review = {"conditions": conditions, "checks": checks}
        self.assertFalse(check_passed(review, conditions))
        review["recheck"] = {"checks": [dict(c) for c in checks]}
        self.assertTrue(check_passed(review, conditions))

    def test_639_forbidden_address_is_bound_to_uncropped_asset(self):
        from creative_gate import approved_crop, check_passed

        b = self.store.query_case_evidence(self.requests["case_639"])
        group = next(g for g in b["scopes"] if g["scope"]["region"] == "Nashik")
        conditions = creative_conditions(b["request"], group, "ad_188")
        self.assertIsNone(approved_crop(conditions))
        address = next(c["clause"] for c in conditions if "no other store address" in c["clause"])
        checks = [
            {
                "index": i,
                "clause": c["clause"],
                "status": "violation" if c["clause"] == address else "pass",
                "observed_evidence": "The full artwork reads Waluj Mahanagar, Sambhajinagar.",
            }
            for i, c in enumerate(conditions)
        ]
        self.assertFalse(check_passed({"conditions": conditions, "checks": checks}, conditions))
