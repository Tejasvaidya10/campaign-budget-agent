from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision_checks import contradictory_claim, reconcile_creative
from planning import price_test, test_verdicts


class FinalDecisions(unittest.TestCase):
    def test_blocked_variant_cannot_receive_suggested_spend(self):
        plan = {
            "allocations_json": [
                {"ad_variant_id": "ad_2", "scope": {"scope_id": "S"}, "allocation_usd": 160}
            ],
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_1",
                    "scope": {"scope_id": "S"},
                    "exclusion_reasons": ["window mismatch"],
                }
            ],
        }
        draft = {"ad_variant_id": "ad_1", "proposed_change": "Keep for rollout. Apply the full $160."}
        self.assertTrue(contradictory_claim(draft, plan["allocations_json"]))
        reviewed = reconcile_creative(draft, plan)
        self.assertIn("window mismatch", reviewed["reason"])
        self.assertFalse(contradictory_claim(reviewed, plan["allocations_json"]))

    def slots(self, capacity):
        req = {"decision_deadline": "2026-02-25"}
        slots = [
            price_test(
                {
                    "slot_name": name,
                    "mutually_exclusive_group": "x",
                    "cost_terms": {"quoted_total_cost_usd": cost},
                    "timing": {
                        "start_date": "2026-02-22",
                        "review_days": 2,
                        "available_recipients_per_arm": roster,
                        "recipients_per_arm": n,
                        "recipients_per_arm_per_day": pace,
                    },
                },
                35,
                req,
            )
            for name, n, pace, roster, cost in [
                ("Standard", 24, 12, 30, 28),
                ("Accelerated", 16, 16, capacity, 22),
            ]
        ]
        return slots, test_verdicts(slots, req)[0]

    def test_exact_deadline_slot(self):
        slots, answer = self.slots(17)
        self.assertTrue(slots[1]["fits_deadline"])
        self.assertIn("Choose Accelerated", answer)

    def test_roster_shortfall_and_one_day_late(self):
        slots, answer = self.slots(13)
        self.assertEqual(slots[1]["timing"]["result_deadline"], "2026-02-25")
        self.assertIn("No feasible test", answer)
        self.assertIn("needs 3 more approved recipients per arm", answer)
        self.assertIn("needs 1 more day", answer)
