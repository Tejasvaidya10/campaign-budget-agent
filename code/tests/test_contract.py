"""Counterexamples for evidence leakage and unsafe budget decisions."""

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence import latest, status, segment_view
from planning import allocate, price_test, creative_design_audit
from contracts import grounded_schema, PLANNER_SCHEMA
from agent import valid_test_draft, needs_visual_review
from audits import requested_unit_definition, verify_pending_assignment


def fixture():
    req = {
        "case_id": "fixture",
        "campaign_id": "fixture_campaign",
        "question": "Use the verified results.",
        "as_of": "2026-01-10",
        "budget_usd": "150",
        "objective": "cost_per_outcome",
        "success_event": "fulfilled",
        "secondary_metric": "failure_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": "6",
        "outcome_value_usd": "",
        "incentive_cost_usd": "",
    }

    def delivery(aid, count, num, den):
        return {
            "delivery": {
                "delivery_id": "delivery_" + aid,
                "scope_id": "scope_fixture",
                "ad_id": aid,
                "spend_usd": 80,
            },
            "ad": {"ad_id": aid, "campaign_id": "fixture_campaign", "ad_source": "campaign"},
            "calculated": {"qualifying_outcomes": count, "primary_status": "confirmed"},
            "guardrail_report": {"numerator": num, "denominator": den, "window_days": 3},
        }

    return {
        "request": req,
        "scopes": [
            {
                "scope": {"scope_id": "scope_fixture", "eligible": 1, "max_spend_usd": 150},
                "current_ad_limits": [
                    {
                        "ad_id": "ad_fixture_a",
                        "limit_id": "limit_fixture",
                        "max_spend_usd": 90,
                        "remaining_capacity": None,
                        "reason": "Approved cap.",
                    }
                ],
                "deliveries": [delivery("ad_fixture_a", 19, 1, 20), delivery("ad_fixture_b", 22, 2, 24)],
            }
        ],
    }


class ContractTests(unittest.TestCase):
    def test_shared_cap_is_applied_across_ads_at_the_cutoff(self):
        bundle = json.loads(
            json.dumps(fixture()).replace("ad_fixture_a", "ad_91").replace("ad_fixture_b", "ad_92")
        )
        bundle["scopes"][0]["scope"]["max_spend_usd"] = 150
        bundle["request"]["question"] = (
            "The shared cap covers ad_91 and ad_92 together. "
            "The shared cap published and effective on 2026-01-01 was $115. "
            "The shared cap published and effective on 2026-01-09 is $57. "
            "The shared cap published and effective on 2026-01-15 is $150."
        )
        result = allocate(bundle)
        self.assertEqual(sum(a["allocation_usd"] for a in result["allocations_json"]), 57)
        self.assertEqual(result["unallocated_budget_usd"], 93)
        self.assertTrue(
            all(m["remaining_bookable_spend_usd"] == 0 for m in result["decision_metrics_json"])
        )

    def test_pending_matched_roster_is_not_a_confirmed_assignment_defect(self):
        comp = {
            "design": [
                {
                    "assignment_method": "Publisher check is still open.",
                    "held_fixed": "mutually exclusive assignment roster and matched audit window",
                }
            ],
            "arm_deliveries": [{"calculated": {"primary_status": "pending"}}],
        }
        raw = {"clean_test_needed": True, "summary": "Invented repeated people"}
        result, notes = verify_pending_assignment(raw, comp)
        self.assertFalse(result["clean_test_needed"])
        self.assertFalse(result["causal_comparison_supported"])
        self.assertIsNone(result["unique_eligible_units_supported"])
        self.assertTrue(notes)
        comp["design"][0]["assignment_method"] += " No cross-list shopper key; repeat shoppers."
        unchanged, notes = verify_pending_assignment(raw, comp)
        self.assertEqual(unchanged, raw)
        self.assertEqual(notes, [])

    def test_unit_definition_excludes_the_rollout_question(self):
        self.assertEqual(
            requested_unit_definition(
                (
                    "Decide whether Texas should finance the newer ad. What should we wait for? Count one "
                    "first verified publication per eligible marketer."
                )
            ),
            "Count one first verified publication per eligible marketer.",
        )
        self.assertEqual(
            requested_unit_definition(
                "What can we claim? A workspace counts once its first announcement is live on both channels."
            ),
            "A workspace counts once its first announcement is live on both channels.",
        )
        self.assertIsNone(requested_unit_definition("Should we fund this ad?"))

    def test_added_opening_preserves_body_but_cta_change_is_another_factor(self):
        b = fixture()
        a, c = b["scopes"][0]["deliveries"]
        a["ad"].update(ad_copy="Original body", cta="Learn More", media_path="media/same.png")
        c["ad"].update(
            ad_copy="New opening\nOriginal body", cta="Learn More", media_path="media/same.png"
        )
        comp = {
            "design": [
                {"arm_id": "A", "delivery_id": a["delivery"]["delivery_id"]},
                {"arm_id": "B", "delivery_id": c["delivery"]["delivery_id"]},
            ],
            "arm_deliveries": [a, c],
        }
        audit = creative_design_audit(b, comp)
        self.assertTrue(audit["isolated_change"])
        self.assertTrue(audit["original_body_unchanged"])
        self.assertEqual(audit["added_opening_line"], "New opening")
        c["ad"]["cta"] = "Buy now"
        self.assertFalse(creative_design_audit(b, comp)["isolated_change"])

    def test_latest_snapshot_is_not_a_request_for_a_visual_test(self):
        b = fixture()
        b.update(comparisons=[], reference_extracts=[])
        b["request"]["question"] = (
            "Use the latest performance snapshot to allocate the available market caps."
        )
        self.assertFalse(needs_visual_review(b))
        b["request"]["question"] = "Propose a test of the video opening shot."
        self.assertTrue(needs_visual_review(b))

    def test_citation_restrictions_do_not_force_unrelated_free_text(self):
        b = fixture()
        b["reference_extracts"] = []
        schema = grounded_schema(PLANNER_SCHEMA, b)
        creative = schema["properties"]["creative_recommendations"]["items"]["properties"]
        test = schema["properties"]["proposed_tests"]["items"]["properties"]
        self.assertIn("ad_fixture_a", creative["source_id"]["enum"])
        for field in ("element", "reference", "proposed_change", "reason"):
            self.assertNotIn("enum", creative[field])
        for field in ("arms", "varied", "held_fixed"):
            self.assertNotIn("enum", test[field]["items"])
        self.assertEqual(
            test["cost_terms"]["anyOf"][0]["properties"]["source_ids"]["items"]["enum"],
            ["fixture", "limit_fixture"],
        )
        self.assertNotIn(
            "enum",
            PLANNER_SCHEMA["properties"]["creative_recommendations"]["items"]["properties"]["reason"],
        )

    def test_identical_or_label_only_test_arms_are_not_a_design(self):
        self.assertFalse(
            valid_test_draft(
                {
                    "arms": ["case_1", "case_1"],
                    "varied": ["case_1"],
                    "held_fixed": ["case_1"],
                    "decision_rule": "case_1",
                }
            )
        )
        self.assertTrue(
            valid_test_draft(
                {
                    "arms": ["Original opening", "New opening"],
                    "varied": ["opening line"],
                    "held_fixed": ["audience", "CTA"],
                    "decision_rule": "Lower qualifying CPO and pass the settled return ceiling",
                }
            )
        )

    def test_report_cutoff_and_snapshots(self):
        rows = [
            {"event": "fulfilled", "reported_on": "2026-01-01", "count": 3},
            {"event": "fulfilled", "reported_on": "2026-01-05", "count": 4},
            {"event": "fulfilled", "reported_on": "2026-01-20", "count": 1000},
        ]
        selected = latest(rows, ("event",), "2026-01-10")
        self.assertEqual(selected[0]["count"], 4)
        self.assertEqual(len(selected), 1)

    def test_zero_and_pending_remain_distinct(self):
        self.assertEqual(status({"count": 0, "settles_on": None}), "confirmed")
        self.assertEqual(status({"count": None, "settles_on": "2026-01-20"}), "pending")
        self.assertEqual(status(None), "unavailable")

    def test_video_cta_rate_uses_playbacks_at_segment_start(self):
        row = {
            "segment_start_ms": 3000,
            "segment_end_ms": 4000,
            "playbacks_at_start": 100,
            "playbacks_at_end": 50,
            "cta_clicks": 5,
        }
        metric = segment_view(row)["calculated"]
        self.assertEqual(metric["cta_clicks_per_100_playbacks_at_start"], 5)
        self.assertEqual(metric["retention_pct"], 50)
        row["playbacks_at_start"] = 0
        row["playbacks_at_end"] = 0
        self.assertIsNone(segment_view(row)["calculated"]["cta_clicks_per_100_playbacks_at_start"])

    def test_cheaper_failing_ad_is_not_funded(self):
        plan = allocate(fixture())
        self.assertEqual(
            plan["allocations_json"],
            [
                {
                    "ad_variant_id": "ad_fixture_a",
                    "scope": {"scope_id": "scope_fixture"},
                    "allocation_usd": 90,
                }
            ],
        )
        self.assertEqual(plan["unallocated_budget_usd"], 60)

    def test_pending_guardrail_cannot_borrow_other_cohort_rate(self):
        b = fixture()
        b["scopes"][0]["deliveries"][0]["guardrail_report"].update(
            numerator=None, settles_on="2026-01-20"
        )
        self.assertEqual(allocate(b)["allocations_json"], [])

    def test_failed_uniqueness_audit_prevents_funding_a_raw_sum(self):
        b = fixture()
        s = b["scopes"][0]
        second = copy.deepcopy(s["deliveries"][0])
        second["delivery"]["delivery_id"] = "delivery_repeat"
        s["deliveries"].append(second)
        b["comparisons"] = [
            {
                "comparison_id": "audit_fixture",
                "assignment_audit_result": {"pooling_supported": False},
                "design": [
                    {"arm_id": "arm_a", "delivery_id": d["delivery"]["delivery_id"]}
                    for d in (s["deliveries"][0], second)
                ],
            }
        ]
        plan = allocate(b)
        m = next(m for m in plan["decision_metrics_json"] if m["ad_variant_id"] == "ad_fixture_a")
        self.assertIsNone(m["qualifying_outcomes"])
        self.assertEqual(m["reported_delivery_outcome_sum"], 38)
        self.assertFalse(m["eligible_for_rollout"])
        self.assertEqual(plan["allocations_json"], [])

    def test_cap_shared_by_multiple_ads(self):
        b = fixture()
        s = b["scopes"][0]
        s["scope"]["max_spend_usd"] = 100
        s["current_ad_limits"][0]["max_spend_usd"] = 30
        s["deliveries"][1]["guardrail_report"]["numerator"] = 1
        plan = allocate(b)
        self.assertLessEqual(sum(a["allocation_usd"] for a in plan["allocations_json"]), 100)
        self.assertEqual(plan["unallocated_budget_usd"], 50)

    def test_indivisible_block_cannot_be_partially_funded(self):
        b = fixture()
        b["request"]["question"] = "Book one complete block. No partial blocks."
        b["request"]["budget_usd"] = "50"
        self.assertEqual(allocate(b)["allocations_json"], [])

    def test_secondary_floor_operator(self):
        b = fixture()
        b["request"].update(secondary_operator=">=", secondary_limit_pct="75")
        self.assertEqual(allocate(b)["allocations_json"], [])

    def test_test_fee_charged_once_and_full_days(self):
        test = {
            "cost_terms": {"media_per_arm_usd": 22, "one_time_fees_usd": 6},
            "timing": {
                "start_date": "2026-01-28",
                "recipients_per_arm": 15,
                "recipients_per_arm_per_day": 18,
                "available_recipients_per_arm": 34,
                "review_days": 2,
                "result_deadline": "2026-01-31",
            },
        }
        got = price_test(test, 51)
        self.assertEqual(got["estimated_cost_usd"], 50)
        self.assertTrue(got["fits_budget"])
        self.assertTrue(got["fits_deadline"])
        self.assertEqual(got["timing"]["earliest_result_date"], "2026-01-31")
        self.assertEqual(got["affordable_media_per_arm_usd"], 22.5)


if __name__ == "__main__":
    unittest.main()
