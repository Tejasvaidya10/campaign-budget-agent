"""Model response types: valid JSON alone is not a valid campaign plan."""

from __future__ import annotations

from typing import Any

import copy


def obj(properties: Any) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


STR = {"type": "string", "maxLength": 600}
NUM = {"type": ["number", "null"]}
STRINGS = {"type": "array", "items": STR}
CREATIVE = obj(
    {
        "ad_variant_id": {"type": ["string", "null"]},
        "element": {"type": "string", "maxLength": 100},
        "reference": {"type": "string", "maxLength": 300},
        "proposed_change": STR,
        "reason": {"type": "string", "maxLength": 400},
        "source_id": STR,
    }
)
COST = obj(
    {
        "media_per_arm_usd": NUM,
        "quoted_total_cost_usd": NUM,
        "one_time_fees_usd": NUM,
        "source_ids": STRINGS,
    }
)
TIMING = obj(
    {
        "start_date": {"type": ["string", "null"]},
        "recipients_per_arm": NUM,
        "available_recipients_per_arm": NUM,
        "recipients_per_arm_per_day": NUM,
        "review_days": NUM,
        "result_deadline": {"type": ["string", "null"]},
    }
)
TEST = obj(
    {
        "status": {"type": "string", "enum": ["proposed"]},
        "comparison_id": {"type": "null"},
        "slot_name": {"type": ["string", "null"]},
        "mutually_exclusive_group": {"type": ["string", "null"]},
        "arms": {"type": "array", "items": STR, "minItems": 2, "maxItems": 2},
        "varied": STRINGS,
        "held_fixed": STRINGS,
        "cost_terms": {"anyOf": [COST, {"type": "null"}]},
        "timing": {"anyOf": [TIMING, {"type": "null"}]},
    }
)
PLANNER_SCHEMA = obj(
    {
        "blocked": {
            "type": "array",
            "items": obj({"ad_id": STR, "scope_id": STR, "reason": STR, "source_ids": STRINGS}),
        },
        "creative_recommendations": {"type": "array", "items": CREATIVE},
        "proposed_tests": {"type": "array", "items": TEST},
        "peer_assessment": {"type": ["string", "null"], "maxLength": 600},
    }
)
RECOVERY_SCHEMA = obj(
    {
        "proposed_tests": {"type": "array", "items": TEST},
        "creative_recommendations": {"type": "array", "items": CREATIVE},
    }
)
SIMPLE_SCHEMA = obj({"blocked": PLANNER_SCHEMA["properties"]["blocked"], "rationale": STR})


def grounded_schema(schema: dict | None, bundle: dict) -> Any:
    """Constrain creative and quote citations to records actually retrieved for this request."""
    result = copy.deepcopy(schema)
    creative_ids = {d["ad"]["ad_id"] for s in bundle["scopes"] for d in s["deliveries"]}
    creative_ids.update(d["ad"]["ad_id"] for d in bundle["reference_extracts"])
    limits = {l["limit_id"] for s in bundle["scopes"] for l in s["current_ad_limits"]}
    segments = {
        r["segment_report_id"]
        for s in bundle["scopes"]
        for d in s["deliveries"]
        for r in d.get("segments", [])
    }
    creative_ids.update(limits | segments)
    if "creative_recommendations" in result["properties"]:
        # STR/STRINGS are shared schema fragments. Replace the complete property rather than
        # mutating a deep-copied alias used by unrelated free-text fields.
        result["properties"]["creative_recommendations"]["items"]["properties"]["source_id"] = {
            "type": "string",
            "enum": sorted(creative_ids),
        }
    if "proposed_tests" in result["properties"]:
        cost = result["properties"]["proposed_tests"]["items"]["properties"]["cost_terms"]["anyOf"][0]
        cost["properties"]["source_ids"] = {
            "type": "array",
            "items": {"type": "string", "enum": sorted(limits | {bundle["request"]["case_id"]})},
        }
    return result
