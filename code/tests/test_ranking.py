import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.ranking import gate_issues
from booking_options import signed_booking


class Ranking(unittest.TestCase):
    def test_omission_requires_room_in_the_same_scope(self):
        req = {
            "question": "Allocate the available budget.",
            "as_of": "2026-01-01",
            "secondary_metric": "return_rate",
        }
        metric = {
            "ad_variant_id": "ad_3",
            "scope": {"scope_id": "s"},
            "eligible_for_rollout": True,
            "remaining_bookable_spend_usd": 0,
            "max_additional_spend_usd": 55,
            "primary": {"value": 1},
            "secondary": {"value": 0, "meets_limit": True},
            "exclusion_reasons": [],
        }
        record = {
            "allocations_json": [],
            "decision_metrics_json": [metric],
            "unallocated_budget_usd": 30,
        }
        judge = {
            "verdict": "FAIL",
            "claims": [
                {
                    "kind": "omitted_eligible_ad",
                    "ad": "ad_3",
                    "scope": "s",
                    "text": "An eligible ad was omitted",
                }
            ],
        }
        self.assertEqual(gate_issues(judge, record, req)["verdict"], "PASS")
        metric["remaining_bookable_spend_usd"] = 15
        self.assertEqual(gate_issues(judge, record, req)["verdict"], "FAIL")

    def test_signed_bundles_reject_overlaps_and_use_projected_secondary(self):
        text = (
            "Three fixed booking options. West: spend $60 on ad_1 in West for 12 qualifying orders from 20 "
            "installs with 3 expected uninstalls. East: spend $60 on ad_2 in East for 8 qualifying orders "
            "from 20 installs with 1 expected uninstall. Two-market bundle: spend $42 on West ad_1 for 10 "
            "qualifying orders and $58 on East ad_2 for 7. The bundle projects 1 uninstall from 12 West "
            "installs and 1 from 18 East installs."
        )
        req = {"question": text, "budget_usd": "120", "secondary_limit_pct": "10"}
        bundle = {
            "request": req,
            "scopes": [{"scope": {"region": r, "scope_id": r}} for r in ("West", "East")],
        }
        metrics = [
            {
                "ad_variant_id": a,
                "scope": {"scope_id": r},
                "eligible_for_rollout": True,
                "max_additional_spend_usd": 65,
            }
            for a, r in [("ad_1", "West"), ("ad_2", "East")]
        ]
        self.assertEqual(signed_booking(bundle, metrics)["orders"], 20)
        req["question"] += " There is also a 12% uninstall cap in every funded market."
        self.assertEqual(signed_booking(bundle, metrics)["orders"], 17)


class PublishedBookings(unittest.TestCase):
    def test_published_account_and_market_limits(self):
        from evidence import EvidenceStore, read_requests
        from planning import allocate

        dataset = ROOT.parent / "dataset"
        if not dataset.is_dir():
            self.skipTest("Install the supplied contest dataset to run this integration test")
        store = EvidenceStore(dataset)
        requests = {r["case_id"]: r for r in read_requests(dataset / "marketing_requests.csv")}
        for case, prices, orders, num, den in [
            ("case_293", [60, 60], 20, 4, 40),
            ("case_442", [42, 58], 17, 2, 30),
        ]:
            with self.subTest(case=case):
                plan = allocate(store.query_case_evidence(requests[case]))
                self.assertEqual([a["allocation_usd"] for a in plan["allocations_json"]], prices)
                choice = plan["decision_metrics_json"][0]["signed_booking_decision"]
                self.assertEqual(
                    (choice["orders"], choice["uninstalls"], choice["installs"]), (orders, num, den)
                )
