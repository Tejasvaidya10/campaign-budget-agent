"""Independent source-based assertions for the generated agent decisions."""

from __future__ import annotations

from typing import Any

import math
import re
from collections import defaultdict
from decision_checks import contradictory_claim
from datetime import date, timedelta
from decimal import Decimal


def equal(a: Any, b: Any, tolerance: Any = 1e-5) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tolerance


def verify(store: Any, request: dict, record: dict, trace: dict) -> dict:
    errors = []
    warnings = []
    notes = []
    checks = 0

    def check(condition: Any, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            errors.append(message)

    cutoff = request["as_of"]
    scopes = {s["scope_id"]: s for s in store.case_scopes[request["case_id"]]}
    metrics = {(m["scope"]["scope_id"], m["ad_variant_id"]): m for m in record["decision_metrics_json"]}
    refs = {r["source_id"] for r in record["evidence_refs_json"]}
    check(request["case_id"] == record["case_id"], "Case ID mismatch")
    budget = Decimal(request["budget_usd"])
    amounts = [Decimal(str(a["allocation_usd"])) for a in record["allocations_json"]]
    check(all(a >= 0 and a.is_finite() for a in amounts), "Invalid allocation amount")
    check(
        sum(amounts) + Decimal(str(record["unallocated_budget_usd"])) == budget,
        "Budget does not reconcile exactly",
    )
    check(Decimal(str(record["unallocated_budget_usd"])) >= 0, "Negative unallocated budget")
    scope_spend = defaultdict(Decimal)
    pairs = []
    for a in record["allocations_json"]:
        sid = a["scope"]["scope_id"]
        aid = a["ad_variant_id"]
        pairs.append((sid, aid))
        scope_spend[sid] += Decimal(str(a["allocation_usd"]))
        check(sid in scopes, "Funded scope does not belong to case")
        check(aid in store.ads, "Unknown funded ad")
        if sid not in scopes or aid not in store.ads:
            continue
        s = scopes[sid]
        ad = store.ads[aid]
        check(s["eligible"] == 1, "Funded ineligible audience/placement")
        check(
            ad["ad_source"] == "campaign" and ad["campaign_id"] == request["campaign_id"],
            "Funded peer/wrong-campaign ad",
        )
        m = metrics.get((sid, aid))
        check(m is not None, "Funded pair has no decision metric")
        if not m:
            continue
        check(m["eligible_for_rollout"], "Funded pair marked unsafe")
        check(m["primary"]["status"] == "confirmed", "Funded unresolved primary metric")
        check(
            m["qualifying_outcomes"] is not None and m["qualifying_outcomes"] > 0,
            "Funded zero/unresolved outcomes",
        )
        check(
            m["secondary"]["status"] == "confirmed" and m["secondary"]["meets_limit"] is True,
            "Funded unsafe secondary metric",
        )
        limit = store.current_limits(sid, cutoff).get(aid)
        if limit:
            check(limit["limit_id"] in refs, "Missing current ad-limit citation")
            if limit["max_spend_usd"] is not None:
                check(
                    Decimal(str(a["allocation_usd"])) <= Decimal(str(limit["max_spend_usd"])),
                    "Ad spend cap exceeded",
                )
            if limit["remaining_capacity"] is not None and m["qualifying_outcomes"] and m["spend_usd"]:
                projected = (
                    Decimal(str(a["allocation_usd"]))
                    * Decimal(m["qualifying_outcomes"])
                    / Decimal(str(m["spend_usd"]))
                )
                check(
                    projected <= Decimal(limit["remaining_capacity"]) + Decimal("0.0000001"),
                    "Fulfillment capacity exceeded",
                )
        if (
            "no partial blocks" in request["question"].lower()
            or "full-budget alternatives" in request["question"].lower()
        ):
            check(len(record["allocations_json"]) <= 1, "More than one indivisible reservation")
            check(
                limit is not None and equal(a["allocation_usd"], limit["max_spend_usd"]),
                "Partial indivisible reservation",
            )
        threshold = re.search(r"at least (\d+) confirmed outcomes", request["question"], re.I)
        if threshold:
            check(m["qualifying_outcomes"] >= int(threshold[1]), "Minimum confirmed count not met")
    check(len(set(pairs)) == len(pairs), "Duplicate funded pair")
    for section in re.split(r"\bthe shared cap covers\s+", request["question"], flags=re.I)[1:]:
        covered, _, rest = section.partition(".")
        ids = set(re.findall(r"\bad_\d+\b", covered))
        announcements = re.findall(
            r"shared cap published and effective on ([\d-]+) (?:is|was) \$([\d,]+(?:\.\d+)?)", rest, re.I
        )
        applicable = sorted(
            (day, Decimal(value.replace(",", ""))) for day, value in announcements if day <= cutoff
        )
        if applicable:
            total = sum(
                Decimal(str(a["allocation_usd"]))
                for a in record["allocations_json"]
                if a["ad_variant_id"] in ids
            )
            check(
                total <= applicable[-1][1],
                "Combined spend exceeds the latest effective shared cap in the request",
            )
    for sid, total in scope_spend.items():
        if sid in scopes and scopes[sid]["max_spend_usd"] is not None:
            check(total <= Decimal(str(scopes[sid]["max_spend_usd"])), "Combined scope cap exceeded")
    for creative in record["creative_recommendations_json"]:
        check(
            not contradictory_claim(creative, record["allocations_json"]),
            "Unfunded creative has a spend or rollout claim: " + str(creative.get("ad_variant_id")),
        )
    # Reconstruct measurements independently from the supplied SQLite rows.
    for pair, m in metrics.items():
        sid, aid = pair
        ds = []
        os = []
        ss = []
        for did in m["delivery_ids"]:
            d = store.deliveries.get(did)
            check(d is not None, "Metric references an unknown delivery")
            if not d:
                continue
            check((d["scope_id"], d["ad_id"]) == pair, "Metric pools the wrong ad/scope")
            check(d["delivery_date"] <= cutoff, "Metric uses a future delivery")
            ds.append(d)
            reports = [
                x
                for x in store.outcomes[did]
                if x["event"] == request["success_event"]
                and x["stage"] == "outcome"
                and x["reported_on"] <= cutoff
            ]
            o = max(reports, key=lambda x: x["reported_on"], default=None)
            reports = [
                x
                for x in store.secondary[did]
                if x["metric"] == request["secondary_metric"] and x["reported_on"] <= cutoff
            ]
            s = max(reports, key=lambda x: x["reported_on"], default=None)
            os.append(o)
            ss.append(s)
            if o:
                check(o["report_id"] in refs, "Missing qualifying-report citation")
            if s:
                check(s["report_id"] in refs, "Missing secondary-report citation")
        spend = sum(d["spend_usd"] for d in ds)
        count = (
            sum(o["count"] for o in os) if os and all(o and o["count"] is not None for o in os) else None
        )
        unpooled = m.get("pooling_supported") is False
        if unpooled:
            check(m.get("reported_delivery_outcome_sum") == count, "Unverified outcome sum mismatch")
            check(not m["eligible_for_rollout"], "Unsupported pooled cohort marked fundable")
            count = None
        check(equal(m["spend_usd"], spend), "Historical spend mismatch")
        check(m["qualifying_outcomes"] == count, "Wrong qualifying count or pending treated as zero")
        sec = m["secondary"]
        numerator = (
            sum(s["numerator"] for s in ss)
            if ss and all(s and s["numerator"] is not None for s in ss)
            else None
        )
        denominator = (
            sum(s["denominator"] for s in ss)
            if ss and all(s and s["denominator"] is not None for s in ss)
            else None
        )
        if unpooled:
            check(
                m.get("reported_delivery_secondary_sum")
                == {"numerator": numerator, "denominator": denominator},
                "Unverified secondary sum mismatch",
            )
            numerator = denominator = None
        pct = 100 * numerator / denominator if numerator is not None and denominator else None
        check(equal(sec["value"], pct), "Secondary metric computed from wrong counts")
        check(
            sec["numerator"] == numerator and sec["denominator"] == denominator,
            "Secondary denominator mismatch",
        )
        check(sec["name"] == request["secondary_metric"], "Wrong secondary metric")
        check(
            sec["operator"] == request["secondary_operator"]
            and equal(sec["limit"], request["secondary_limit_pct"]),
            "Secondary contract mismatch",
        )
        passing = (
            None
            if pct is None or sec["status"] != "confirmed"
            else pct <= float(request["secondary_limit_pct"]) + 1e-10
            if request["secondary_operator"] == "<="
            else pct >= float(request["secondary_limit_pct"]) - 1e-10
        )
        check(sec["meets_limit"] == passing, "Incorrect secondary limit verdict")
        if request["objective"] == "cost_per_outcome":
            check(
                equal(m["primary"]["value"], spend / count if count else None),
                "Wrong cost per qualifying outcome",
            )
        elif request["objective"] == "max_confirmed_outcomes":
            check(m["primary"]["value"] == count, "Primary metric does not count qualifying outcomes")
        elif request["objective"] == "net_value":
            value = m.get("contribution_per_qualifying_outcome_usd")
            incentive = float(request.get("incentive_cost_usd") or 0)
            if value is not None:
                # Independently establish the exact dollar amount from its cited record.
                source_id = m.get("contribution_source_id")
                source = store.records.get(source_id, {})
                text = (
                    request["question"] if source_id == request["case_id"] else source.get("reason", "")
                )
                quoted = [float(v.replace(",", "")) for v in re.findall(r"\$([\d,.]+)", text)]
                structured = (
                    float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
                )
                check(
                    equal(value, structured)
                    if structured is not None
                    else any(equal(value, v) for v in quoted),
                    "Contribution is not present in the cited finance terms",
                )
                check(source_id in refs, "Missing finance-term citation")
            expected = (
                count * (value - incentive) - spend if count is not None and value is not None else None
            )
            check(
                equal(m["primary"]["value"], expected),
                "Net contribution does not subtract media and per-outcome incentives",
            )
            check(
                equal(
                    m.get("historical_net_value_per_ad_dollar"),
                    expected / spend if expected is not None and spend else None,
                ),
                "Wrong contribution per ad dollar",
            )
        forecast = m.get("forecast")
        if forecast and count is not None and spend:
            projected = int(
                Decimal(str(forecast["reservation_usd"])) * Decimal(count) / Decimal(str(spend))
            )
            check(
                forecast["qualifying_outcomes"] == projected,
                "Forecast not rounded down from matching historical delivery",
            )
            check(forecast["status"] == "projected", "Forecast presented as confirmed")
            if "net_value_usd" in forecast:
                expected = Decimal(projected) * (
                    Decimal(str(m["contribution_per_qualifying_outcome_usd"]))
                    - Decimal(str(m["incentive_per_outcome_usd"]))
                ) - Decimal(str(forecast["reservation_usd"]))
                check(
                    equal(forecast["net_value_usd"], expected, 0.011),
                    "Forecast net contribution uses the wrong booking spend or unit economics",
                )
        for segment in m.get("derived_checks", {}).get("video_segments", []):
            start = segment["playbacks_at_start"]
            clicks = segment["cta_clicks"]
            calc = segment["calculated"]
            check(
                equal(
                    calc["cta_clicks_per_100_playbacks_at_start"],
                    100 * clicks / start if start and clicks is not None else None,
                ),
                "CTA rate uses the wrong playback denominator",
            )
            check(segment["reported_on"] <= cutoff, "Future video segment report")
    for source_id in refs:
        source = store.records.get(source_id)
        if source:
            check(source.get("reported_on", cutoff) <= cutoff, "Cites future report: " + source_id)
            check(
                source.get("effective_on", cutoff) <= cutoff,
                "Cites not-yet-effective approval: " + source_id,
            )
        else:
            check(
                source_id in store.tests
                or source_id == request["case_id"]
                or source_id in {b["source_id"] for b in store.briefs.values()},
                "Unknown citation: " + source_id,
            )
    query = next(
        (t["result"] for t in trace.get("tool_calls", []) if t["name"] == "query_case_evidence"), None
    )
    if query:
        check(
            {s["scope"]["scope_id"] for s in query["scopes"]} == set(scopes),
            "Retrieved scopes do not match request",
        )
        check(
            query["brief"] == store.get_campaign_brief(request["campaign_id"]),
            "Retrieved the wrong client brief",
        )
        expected_tests = {c["comparison_id"] for c in query["comparisons"]}
        analyzed = {
            c["comparison_id"] for c in record["comparisons_json"] if c.get("status") == "analyzed"
        }
        check(expected_tests <= analyzed, "Omitted available completed comparison")
    for test in record["comparisons_json"]:
        if test.get("status") == "analyzed":
            design = [
                r for r in store.tests.get(test["comparison_id"], []) if r["reported_on"] <= cutoff
            ]
            arms = defaultdict(set)
            for row in design:
                arms[row["arm_id"]].add(row["delivery_id"])
            check(set(test["arms"]) == set(arms), "Completed comparison omitted or added an arm")
            for arm in test.get("arm_metrics", []):
                ids = set(arm["delivery_ids"])
                check(ids == arms.get(arm["arm_id"]), "Comparison arm uses the wrong delivery records")
                deliveries = [store.deliveries[did] for did in ids]
                spend = sum(d["spend_usd"] for d in deliveries)
                check(equal(arm["spend_usd"], spend), "Comparison arm spend mismatch")
                counts = []
                numerators = []
                denominators = []
                for did in ids:
                    outcomes = [
                        r
                        for r in store.outcomes[did]
                        if r["event"] == request["success_event"]
                        and r["stage"] == "outcome"
                        and r["reported_on"] <= cutoff
                    ]
                    o = max(outcomes, key=lambda r: r["reported_on"], default={})
                    guards = [
                        r
                        for r in store.secondary[did]
                        if r["metric"] == request["secondary_metric"] and r["reported_on"] <= cutoff
                    ]
                    g = max(guards, key=lambda r: r["reported_on"], default={})
                    counts.append(o.get("count"))
                    numerators.append(g.get("numerator"))
                    denominators.append(g.get("denominator"))
                total = sum(counts) if counts and all(v is not None for v in counts) else None
                if arm.get("pooling_supported") is False:
                    check(
                        all(
                            arm.get(k) is None
                            for k in (
                                "qualifying_outcomes",
                                "cost_per_outcome_usd",
                                "secondary_pct",
                                "meets_limit",
                                "secondary_numerator",
                                "secondary_denominator",
                            )
                        ),
                        "Unsafe comparison pooling asserted as a unique outcome or guardrail",
                    )
                    check(
                        arm.get("reported_delivery_count_sum") == total,
                        "Unverified raw delivery sum mismatch",
                    )
                else:
                    check(arm["qualifying_outcomes"] == total, "Comparison qualifying count mismatch")
                    check(
                        equal(arm["cost_per_outcome_usd"], spend / total if total else None),
                        "Comparison cost per qualifying outcome mismatch",
                    )
                    num = (
                        sum(numerators)
                        if numerators and all(v is not None for v in numerators)
                        else None
                    )
                    den = (
                        sum(denominators)
                        if denominators and all(v is not None for v in denominators)
                        else None
                    )
                    check(
                        arm["secondary_numerator"] == num and arm["secondary_denominator"] == den,
                        "Comparison secondary counts mismatch",
                    )
                    check(
                        equal(
                            arm["secondary_pct"], 100 * num / den if num is not None and den else None
                        ),
                        "Comparison secondary percentage mismatch",
                    )
            if test.get("assignment_quality", {}).get("causal_comparison_supported") is False:
                check(
                    "do not establish a causal effect" in test.get("finding", ""),
                    "Missing causal-identification caveat",
                )
        if test.get("status") == "proposed":
            check(
                test.get("comparison_id") is None and len(test.get("arms", [])) == 2,
                "Malformed proposed test",
            )
            check(
                bool(test.get("held_fixed"))
                and bool(test.get("varied"))
                and bool(test.get("decision_rule")),
                "Missing test controls or decision rule",
            )
            terms = test.get("cost_terms")
            if terms and (
                terms.get("media_per_arm_usd") is not None
                or terms.get("quoted_total_cost_usd") is not None
            ):
                estimate = (
                    float(terms["quoted_total_cost_usd"])
                    if terms.get("quoted_total_cost_usd") is not None
                    else 2 * float(terms["media_per_arm_usd"])
                ) + float(terms.get("one_time_fees_usd") or 0)
                check(equal(test.get("estimated_cost_usd"), estimate, 0.011), "Wrong two-arm test cost")
                check(
                    equal(test.get("available_for_test_usd"), record["unallocated_budget_usd"]),
                    "Test balance double-counted",
                )
                check(
                    test.get("fits_budget") == (estimate <= record["unallocated_budget_usd"] + 1e-9),
                    "Wrong test budget feasibility",
                )
            timing = test.get("timing", {})
            if timing.get("earliest_result_date"):
                days = math.ceil(timing["recipients_per_arm"] / timing["recipients_per_arm_per_day"])
                expected = date.fromisoformat(timing["start_date"]) + timedelta(
                    days=days + (timing.get("review_days") or 0)
                )
                check(
                    timing["earliest_result_date"] == expected.isoformat(),
                    "Wrong full-day test reporting date",
                )
                capacity = timing.get("available_recipients_per_arm")
                if capacity is not None:
                    fits = timing["recipients_per_arm"] <= capacity
                    check(
                        test.get("fits_sample_capacity") == fits,
                        "Test exceeds its total unique-recipient roster",
                    )
                else:
                    fits = True
                if timing.get("result_deadline"):
                    check(
                        test.get("fits_deadline")
                        == (expected <= date.fromisoformat(timing["result_deadline"]) and fits),
                        "Wrong combined delivery, review and sample-capacity feasibility",
                    )
    if query and "fixed booking options" in request["question"].lower():
        from booking_options import source_booking

        try:
            reference = source_booking(query, list(metrics.values()))
        except (KeyError, ValueError):
            reference = None
        if reference is not None:
            signed_pairs = sorted((r[0], r[1], r[2]) for r in reference["legs"])
            actual = sorted(
                (a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"])
                for a in record["allocations_json"]
            )
            check(
                actual == signed_pairs,
                "Booking does not match the feasible signed projections at the combined secondary limit",
            )
    if query and (
        "creative_approval_checks" in trace or trace.get("execution_mode") == "claude_tool_loop"
    ):
        from creative_gate import missing_positive_checks

        missing = missing_positive_checks(query, record, trace)
        check(not missing, "Missing positive creative approval: " + ", ".join(missing))
    calls = {t["name"] for t in trace.get("tool_calls", [])}
    check(
        {"get_campaign_brief", "query_case_evidence", "inspect_creatives", "allocate_rollout"} <= calls,
        "Incomplete tool trajectory",
    )
    if trace.get("execution_mode") == "arithmetic_tools_only":
        check(
            trace.get("model_input") is None and not trace.get("usage"),
            "Arithmetic route falsely claims model inference",
        )
        check(
            bool(query) and not query["comparisons"] and not query["reference_extracts"],
            "Arithmetic route omitted comparison/reference reasoning",
        )
        check(
            not record["creative_recommendations_json"] and not record["comparisons_json"],
            "Arithmetic route includes unreviewed creative or test claims",
        )
    elif trace.get("execution_mode") == "claude_tool_loop":
        turns = trace.get("loop_turns", [])
        check(
            bool(turns) and len(turns) <= 8 and all(t.get("usage") for t in turns),
            "Missing bounded model/tool trajectory",
        )
        check(
            trace.get("loop_status") in {"finalized", "verified_fallback"}, "Missing final booking gate"
        )
    else:
        check(
            bool(trace.get("model_input")) and bool(trace.get("usage")),
            "Missing real model input/usage trace",
        )
    check(trace.get("output") == record, "CSV record differs from the actual agent run")
    rejected = trace.get("rejected_model_fields", [])
    for field in rejected:
        if field.get("type") in {"block_not_supported_by_current_approval", "unsupported_block"}:
            notes.append(
                (
                    "Focused approval audit rejected an unsupported block; numerical eligibility and quoted "
                    "current prelaunch requirements remain enforced."
                )
            )
        else:
            warnings.append(
                "Filtered model field requires completeness review: " + field.get("type", "unknown")
            )
    return {
        "case_id": request["case_id"],
        "verdict": "FAIL" if errors else "REVIEW" if warnings else "PASS",
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "notes": list(dict.fromkeys(notes)),
    }
