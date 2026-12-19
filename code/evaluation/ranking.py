"""Independently test whether a claimed extra booking could actually fit."""

import re
from planning import base_constraints


def verified_table(record: dict, request: dict) -> list[dict]:
    allocated = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
        for a in record["allocations_json"]
    }
    block = base_constraints(request)["allocation_mode"] == "single_block"
    table = []
    for m in record["decision_metrics_json"]:
        aid, sid = m["ad_variant_id"], m["scope"]["scope_id"]
        forecast = m.get("forecast", {})
        table.append(
            {
                "ad": aid,
                "scope": sid,
                "eligible": m["eligible_for_rollout"],
                "funded": allocated.get((aid, sid), 0),
                "remaining_room": m["remaining_bookable_spend_usd"],
                "cap_before_booking": m["max_additional_spend_usd"],
                "block_price": forecast.get("reservation_usd") if block else None,
                "projected_block_outcomes": forecast.get("qualifying_outcomes") if block else None,
                "projected_net_usd": forecast.get("net_value_usd"),
                "historical_primary": m["primary"]["value"],
                "secondary_rate": m["secondary"]["value"],
                "secondary_limit_pass": m["secondary"]["meets_limit"],
                "exclusions": m["exclusion_reasons"],
            }
        )
    return table


def gate_issues(answer: dict, record: dict, request: dict) -> dict:
    table = verified_table(record, request)
    accepted, rejected, unclear = [], [], []
    for claim in answer.get("claims", []):
        message = claim["text"]
        inferred = re.search(
            (
                "(?:omitted|left out|should (?:also )?(?:be funded|receive)|received no|went "
                "unfunded|eligible.{0,45}not (?:funded|allocated))"
            ),
            message,
            re.I,
        )
        if claim["kind"] != "omitted_eligible_ad" and not inferred:
            accepted.append(message)
            continue
        pair = next((x for x in table if (x["ad"], x["scope"]) == (claim["ad"], claim["scope"])), None)
        if not pair:
            unclear.append("Omission claim does not identify a verified ad/scope pair: " + message)
            continue
        room = min(record["unallocated_budget_usd"], pair["remaining_room"])
        fits = room > 0 and (
            not pair["block_price"] or (not record["allocations_json"] and pair["block_price"] <= room)
        )
        if pair["eligible"] and fits:
            accepted.append(message)
        else:
            rejected.append(
                (
                    f"{pair['ad']}"
                    "/"
                    f"{pair['scope']}"
                    ": eligible="
                    f"{pair['eligible']}"
                    ", remaining pair room $"
                    f"{pair['remaining_room']:.2f}"
                    ", remaining budget $"
                    f"{record['unallocated_budget_usd']:.2f}"
                    ", indivisible quote "
                    f"{pair['block_price']}"
                    "."
                )
            )
    label = answer["verdict"]
    if label != "PASS" and not accepted:
        label = "REVIEW" if unclear or not rejected else "PASS"
    return {"verdict": label, "issues": accepted + unclear, "dismissed_omission_claims": rejected}
