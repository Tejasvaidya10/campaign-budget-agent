"""Verifiable arithmetic and constrained rollout allocation, separate from model judgment."""

from __future__ import annotations

from typing import Any

import math
import re
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP

from evidence import meets


def money(value: Any) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def floor_money(value: Any) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_DOWN))


def number(text: str) -> float:
    return float(text.replace(",", ""))


def dollar_amounts(text: str) -> list:
    return [number(x) for x in re.findall(r"\$([\d,]+(?:\.\d+)?)", text)]


def shared_spend_caps(request: dict) -> Any:
    """Read the covered ads and the latest published, effective amount as of the request."""
    sections = re.split(r"\bthe shared cap covers\s+", request["question"], flags=re.I)[1:]
    caps = []
    for section in sections:
        covered, _, details = section.partition(".")
        ids = re.findall(r"\bad_\d+\b", covered)
        dated = re.findall(
            r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:is|was) \$([\d,]+(?:\.\d+)?)",
            details,
            re.I,
        )
        active = [(day, number(amount)) for day, amount in dated if day <= request["as_of"]]
        if ids and active:
            day, amount = max(active)
            caps.append({"ad_ids": ids, "effective_on": day, "cap_usd": amount})
    return caps


def current_economic_terms(
    request: dict, limit: Any, ad_id: str
) -> tuple[Any, Any] | tuple[None, None] | tuple[float, Any]:
    """Extract explicit signed dollar terms, retaining the source; never infer a missing value."""
    if request.get("outcome_value_usd"):
        return float(request["outcome_value_usd"]), request["case_id"]
    reason = limit.get("reason", "") if limit else ""
    # Official finance language is distinct from the reservation's own dollar price.
    match = re.search(r"contribution\s+(?:is\s*)?\$([\d,.]+)\s+(?:per|before)", reason, re.I)
    if match:
        return number(match[1]), limit["limit_id"]
    for match in re.finditer(
        r"\$([\d,.]+)(?:\s+per qualifying (?:unit|order))?\s+for\s+(ad_\d+)", request["question"], re.I
    ):
        if match[2] == ad_id:
            return number(match[1]), request["case_id"]
    return None, None


def base_constraints(request: dict) -> dict:
    question = request["question"]
    threshold = re.search(r"at least\s+(\d+)\s+confirmed outcomes", question, re.I)
    words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "fourteen": 14,
        "thirty": 30,
    }
    required_window = 0
    for value in re.findall(
        r"(\d+|one|two|three|four|five|six|seven|eight|fourteen|thirty)[-_ ]day",
        request["secondary_metric"],
        re.I,
    ):
        required_window = max(required_window, int(value) if value.isdigit() else words[value.lower()])
    mode = (
        "single_block"
        if (
            "no partial blocks" in question.lower()
            or "full-budget alternatives" in question.lower()
            or "one complete block" in question.lower()
        )
        else "continuous"
    )
    return {
        "minimum_confirmed_outcomes": int(threshold[1]) if threshold else 1,
        "required_secondary_window_days": required_window,
        "allocation_mode": mode,
        "blocked": [],
        "excluded_delivery_ids": [],
    }


def candidate_metrics(bundle: dict, constraints: dict | None = None) -> Any:
    request = bundle["request"]
    rules = {**base_constraints(request), **(constraints or {})}
    groups = defaultdict(list)
    scope_items = {x["scope"]["scope_id"]: x for x in bundle["scopes"]}
    excluded = set(rules.get("excluded_delivery_ids", []))
    for item in bundle["scopes"]:
        for d in item["deliveries"]:
            if d["delivery"]["delivery_id"] not in excluded:
                groups[(item["scope"]["scope_id"], d["ad"]["ad_id"])].append(d)
    blocked = {(b["scope_id"], b["ad_id"]): b for b in rules.get("blocked", [])}
    candidates = []
    for (scope_id, ad_id), rows in groups.items():
        metric = _measure_candidate(scope_items, scope_id, ad_id, rows, bundle, rules, request, blocked)
        candidates.append(metric)
    return candidates


def _summarize_primary_evidence(rows: list[dict], bundle: dict) -> tuple[Any, Any, Any, Any, Any]:
    spend = sum(r["delivery"]["spend_usd"] for r in rows)
    counts = [r["calculated"]["qualifying_outcomes"] for r in rows]
    out_status = (
        "confirmed"
        if all(x is not None for x in counts)
        else (
            "pending"
            if any(r["calculated"]["primary_status"] == "pending" for r in rows)
            else "unavailable"
        )
    )
    count = sum(counts) if out_status == "confirmed" else None
    reported_count_sum = count
    delivery_ids = {r["delivery"]["delivery_id"] for r in rows}
    unsupported_pool = []
    if len(rows) > 1:
        for comparison in bundle.get("comparisons", []):
            if comparison.get("assignment_audit_result", {}).get("pooling_supported") is not False:
                continue
            by_arm = defaultdict(set)
            for row in comparison["design"]:
                by_arm[row["arm_id"]].add(row["delivery_id"])
            if any(len(ids & delivery_ids) > 1 for ids in by_arm.values()):
                unsupported_pool.append(comparison["comparison_id"])
    if unsupported_pool:
        count = None
        if out_status == "confirmed":
            out_status = "unavailable"
    return spend, out_status, count, reported_count_sum, unsupported_pool


def _summarize_secondary_evidence(
    rows: list[dict], rules: dict, unsupported_pool: Any, request: dict
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    guardrails = [r["guardrail_report"] for r in rows]
    window = rules["required_secondary_window_days"]
    secondary_status = "confirmed"
    if any(not r for r in guardrails):
        secondary_status = "unavailable"
    elif any(r["numerator"] is None for r in guardrails):
        secondary_status = "pending" if any(r.get("settles_on") for r in guardrails) else "unavailable"
    elif any(not r["denominator"] for r in guardrails):
        secondary_status = "unavailable"
    elif any(r["window_days"] < window for r in guardrails):
        secondary_status = "partial_window"
    numerator = (
        sum(r["numerator"] for r in guardrails)
        if all(r and r["numerator"] is not None for r in guardrails)
        else None
    )
    denominator = (
        sum(r["denominator"] for r in guardrails)
        if all(r and r["denominator"] is not None for r in guardrails)
        else None
    )
    rate = 100 * numerator / denominator if numerator is not None and denominator else None
    raw_secondary_sum = {"numerator": numerator, "denominator": denominator}
    if unsupported_pool:
        numerator = denominator = rate = None
        secondary_status = "unavailable"
    passing = (
        meets(rate, request["secondary_operator"], float(request["secondary_limit_pct"]))
        if secondary_status == "confirmed"
        else None
    )
    return guardrails, secondary_status, numerator, denominator, rate, raw_secondary_sum, passing


def _candidate_economics(
    spend: float, count: int | None, request: dict, limit: Any, ad_id: str, scope: dict
) -> tuple[Any, Any, Any, Any, Any, Any]:
    cpo = spend / count if count else None
    value, value_source = current_economic_terms(request, limit, ad_id)
    incentive = float(request.get("incentive_cost_usd") or 0)
    net_value = count * (value - incentive) - spend if count is not None and value is not None else None
    cap = min(
        float(request["budget_usd"]),
        scope["max_spend_usd"] if scope["max_spend_usd"] is not None else float(request["budget_usd"]),
    )
    if limit and limit["max_spend_usd"] is not None:
        cap = min(cap, limit["max_spend_usd"])
    if limit and limit["remaining_capacity"] is not None:
        cap = min(cap, limit["remaining_capacity"] * cpo if cpo is not None else 0)
    return cpo, value, value_source, incentive, net_value, cap


def _candidate_exclusions(
    scope: dict,
    rows: list[dict],
    request: dict,
    cap: float,
    rules: dict,
    limit: Any,
    out_status: Any,
    count: int | None,
    secondary_status: Any,
    passing: bool | None,
    scope_id: str,
    ad_id: str,
    blocked: dict,
    unsupported_pool: Any,
    net_value: float | None,
) -> Any:
    reasons = []
    if scope["eligible"] != 1:
        reasons.append("scope is ineligible")
    if rows[0]["ad"]["ad_source"] != "campaign":
        reasons.append("peer creative is not approved client inventory")
    if rows[0]["ad"]["campaign_id"] != request["campaign_id"]:
        reasons.append("wrong campaign")
    if cap <= 0:
        reasons.append("no remaining approved spend or fulfillment capacity")
    if rules["allocation_mode"] == "single_block" and (
        not limit or limit["max_spend_usd"] is None or cap + 1e-8 < limit["max_spend_usd"]
    ):
        reasons.append("full signed reservation does not fit the remaining budget/capacity")
    if out_status != "confirmed":
        reasons.append("qualifying outcomes are " + out_status)
    elif count < rules["minimum_confirmed_outcomes"]:
        reasons.append("confirmed count is below the required minimum")
    if secondary_status != "confirmed":
        reasons.append("secondary result is " + secondary_status)
    elif not passing:
        reasons.append("secondary limit is violated")
    if (scope_id, ad_id) in blocked:
        reasons.append(blocked[(scope_id, ad_id)]["reason"])
    if unsupported_pool:
        reasons.append("unique eligible pooling is not established for the repeated deliveries")
    if request["objective"] == "net_value" and (net_value is None or net_value <= 0):
        reasons.append("positive contribution is not established")
    return reasons


def _base_candidate_metric(
    request: dict,
    spend: float,
    count: int | None,
    cpo: float | None,
    net_value: float | None,
    ad_id: str,
    scope_id: str,
    rows: list[dict],
    out_status: Any,
    rate: float | None,
    secondary_status: Any,
    numerator: Any,
    denominator: Any,
    guardrails: list,
    passing: bool | None,
    reasons: list[str],
    cap: float,
) -> Any:
    primary_value = (
        net_value
        if request["objective"] == "net_value"
        else count
        if request["objective"] == "max_confirmed_outcomes"
        else cpo
    )
    primary_unit = "USD" if request["objective"] != "max_confirmed_outcomes" else "outcomes"
    metric = {
        "ad_variant_id": ad_id,
        "scope": {"scope_id": scope_id},
        "delivery_ids": [r["delivery"]["delivery_id"] for r in rows],
        "spend_usd": round(spend, 6),
        "qualifying_outcomes": count,
        "primary": {
            "name": request["objective"],
            "value": round(primary_value, 6) if primary_value is not None else None,
            "unit": primary_unit,
            "status": out_status
            if primary_value is not None or out_status != "confirmed"
            else "unavailable",
        },
        "secondary": {
            "name": request["secondary_metric"],
            "value": round(rate, 6) if rate is not None else None,
            "unit": "percent",
            "status": secondary_status,
            "numerator": numerator,
            "denominator": denominator,
            "window_days": min((r["window_days"] for r in guardrails if r), default=None),
            "operator": request["secondary_operator"],
            "limit": float(request["secondary_limit_pct"]),
            "meets_limit": passing,
        },
        "eligible_for_rollout": not reasons,
        "exclusion_reasons": reasons,
        "max_additional_spend_usd": floor_money(cap),
    }
    return metric


def _apply_independent_safety_checks(
    request: dict,
    rows: list[dict],
    metric: Any,
    reasons: list[str],
    unsupported_pool: Any,
    reported_count_sum: Any,
    raw_secondary_sum: Any,
) -> None:
    if re.search(r"require zero live.mode misroutes", request["question"], re.I):
        reviews = [
            max(
                (r for r in row["secondary_reports"] if r["metric"] == "live_mode_misrouting_rate"),
                key=lambda r: r["reported_on"],
                default=None,
            )
            for row in rows
        ]
        ok = all(r and r["numerator"] == 0 and (r["denominator"] or 0) > 0 for r in reviews)
        metric["live_mode_checks"] = [r for r in reviews if r]
        if not ok:
            reasons.append("zero live-mode misroutes not established")
            metric["eligible_for_rollout"] = False
    if unsupported_pool:
        metric.update(
            {
                "pooling_supported": False,
                "pooling_assessment_source_ids": unsupported_pool,
                "reported_delivery_outcome_sum": reported_count_sum,
                "reported_delivery_secondary_sum": raw_secondary_sum,
            }
        )


def _derive_candidate_checks(
    metric: Any,
    count: int | None,
    spend: float,
    request: dict,
    rate: float | None,
    numerator: Any,
    denominator: Any,
    rows: list[dict],
) -> None:
    metric["derived_checks"] = {
        "qualifying_outcomes_per_100_usd": round(100 * count / spend, 6)
        if count is not None and spend
        else None,
        "secondary_cushion_percentage_points": round(
            float(request["secondary_limit_pct"]) - rate
            if request["secondary_operator"] == "<="
            else rate - float(request["secondary_limit_pct"]),
            6,
        )
        if rate is not None
        else None,
        "secondary_pct_with_one_additional_event": round(100 * (numerator + 1) / denominator, 6)
        if numerator is not None and denominator and numerator < denominator
        else None,
        "max_allowed_secondary_numerator": int(
            Decimal(str(request["secondary_limit_pct"])) * Decimal(denominator) / 100
        )
        if denominator and request["secondary_operator"] == "<="
        else None,
        "funnel_to_qualifying": [],
        "video_segments": [
            {"delivery_id": r["delivery"]["delivery_id"], **segment}
            for r in rows
            for segment in r.get("segments", [])
        ],
    }
    funnel = defaultdict(list)
    for row in rows:
        for report in row.get("outcomes", []):
            if report["stage"] == "funnel":
                funnel[report["event"]].append(report)
    for event, reports in funnel.items():
        total = (
            sum(r["count"] for r in reports) if all(r["count"] is not None for r in reports) else None
        )
        metric["derived_checks"]["funnel_to_qualifying"].append(
            {
                "funnel_event": event,
                "funnel_count": total,
                "qualifying_count": count,
                "conversion_pct": round(100 * count / total, 6) if count is not None and total else None,
                "report_ids": [r["report_id"] for r in reports],
            }
        )


def _attach_economics_and_projection(
    request: dict,
    metric: Any,
    value: Any,
    incentive: Any,
    value_source: Any,
    count: int | None,
    cpo: float | None,
    net_value: float | None,
    spend: float,
    rules: dict,
    cap: float,
    reasons: list[str],
) -> None:
    if request["objective"] == "net_value":
        metric.update(
            {
                "contribution_per_qualifying_outcome_usd": value,
                "contribution_source_id": value_source,
                "incentive_per_outcome_usd": incentive,
                "historical_net_value_per_ad_dollar": net_value / spend
                if net_value is not None and spend
                else None,
            }
        )
    if request["objective"] == "max_confirmed_outcomes" or rules["allocation_mode"] == "single_block":
        # Decimal avoids losing an exact whole outcome at a binary rounding boundary.
        projected = (
            int(Decimal(str(cap)) * Decimal(count) / Decimal(str(spend)))
            if count is not None and spend
            else None
        )
        metric["forecast"] = {
            "status": "projected",
            "reservation_usd": money(cap),
            "qualifying_outcomes": projected,
            "method": "floor(reservation_usd * historical_outcomes / historical_spend_usd)",
            "assumption": "historical efficiency continues; this is not a confirmed future count",
        }
        if value is not None and projected is not None:
            metric["forecast"]["net_value_usd"] = money(projected * (value - incentive) - cap)
            if metric["forecast"]["net_value_usd"] <= 0 and request["objective"] == "net_value":
                reasons.append("projected booking contribution is nonpositive")
                metric["eligible_for_rollout"] = False


def _measure_candidate(
    scope_items: dict[str, dict],
    scope_id: str,
    ad_id: str,
    rows: list[dict],
    bundle: dict,
    rules: dict,
    request: dict,
    blocked: dict,
) -> dict:
    item = scope_items[scope_id]
    scope = item["scope"]
    limit = next((x for x in item["current_ad_limits"] if x["ad_id"] == ad_id), None)
    spend, out_status, count, reported_count_sum, unsupported_pool = _summarize_primary_evidence(
        rows, bundle
    )
    guardrails, secondary_status, numerator, denominator, rate, raw_secondary_sum, passing = (
        _summarize_secondary_evidence(rows, rules, unsupported_pool, request)
    )
    cpo, value, value_source, incentive, net_value, cap = _candidate_economics(
        spend, count, request, limit, ad_id, scope
    )
    metric, reasons = _create_measured_metric(
        scope,
        rows,
        request,
        rules,
        limit,
        scope_id,
        ad_id,
        blocked,
        (spend, out_status, count, unsupported_pool),
        (guardrails, secondary_status, numerator, denominator, rate, passing),
        (cpo, net_value, cap),
    )
    _apply_independent_safety_checks(
        request, rows, metric, reasons, unsupported_pool, reported_count_sum, raw_secondary_sum
    )
    _derive_candidate_checks(metric, count, spend, request, rate, numerator, denominator, rows)
    _attach_economics_and_projection(
        request,
        metric,
        value,
        incentive,
        value_source,
        count,
        cpo,
        net_value,
        spend,
        rules,
        cap,
        reasons,
    )
    return metric


def _create_measured_metric(
    scope: dict,
    rows: list[dict],
    request: dict,
    rules: dict,
    limit: dict | None,
    scope_id: str,
    ad_id: str,
    blocked: dict,
    primary: tuple[float, str, int | None, list[str]],
    secondary: tuple[list, str, int | None, int | None, float | None, bool | None],
    economics: tuple[float | None, float | None, float],
) -> tuple[dict, list[str]]:
    spend, out_status, count, unsupported_pool = primary
    guardrails, secondary_status, numerator, denominator, rate, passing = secondary
    cpo, net_value, cap = economics
    reasons = _candidate_exclusions(
        scope,
        rows,
        request,
        cap,
        rules,
        limit,
        out_status,
        count,
        secondary_status,
        passing,
        scope_id,
        ad_id,
        blocked,
        unsupported_pool,
        net_value,
    )
    metric = _base_candidate_metric(
        request,
        spend,
        count,
        cpo,
        net_value,
        ad_id,
        scope_id,
        rows,
        out_status,
        rate,
        secondary_status,
        numerator,
        denominator,
        guardrails,
        passing,
        reasons,
        cap,
    )
    return metric, reasons


def allocate(bundle: dict, constraints: dict | None = None) -> dict:
    request = bundle["request"]
    rules = {**base_constraints(request), **(constraints or {})}
    metrics = candidate_metrics(bundle, rules)
    eligible = [m for m in metrics if m["eligible_for_rollout"]]
    remaining = money(request["budget_usd"])
    allocations = []
    scope_remaining = {
        x["scope"]["scope_id"]: float(x["scope"]["max_spend_usd"])
        if x["scope"]["max_spend_usd"] is not None
        else remaining
        for x in bundle["scopes"]
    }
    shared = shared_spend_caps(request)
    group_remaining = [cap["cap_usd"] for cap in shared]
    groups = defaultdict(list)
    for i, cap in enumerate(shared):
        for aid in cap["ad_ids"]:
            groups[aid].append(i)

    def shared_room(aid: str) -> Any:
        return min((group_remaining[i] for i in groups[aid]), default=math.inf)

    if rules["allocation_mode"] == "single_block":
        objective = request["objective"]

        def block_score(m: Any) -> Any:
            forecast = m.get("forecast", {})
            return (
                forecast.get("net_value_usd", float("-inf"))
                if objective == "net_value"
                else forecast.get("qualifying_outcomes", -1)
            )

        choices = [
            m
            for m in eligible
            if m["max_additional_spend_usd"] <= min(remaining, shared_room(m["ad_variant_id"]))
        ]
        choices.sort(key=lambda m: (-block_score(m), m["max_additional_spend_usd"], m["ad_variant_id"]))
        if choices and block_score(choices[0]) > 0:
            m = choices[0]
            amount = m["max_additional_spend_usd"]
            allocations.append(
                {"ad_variant_id": m["ad_variant_id"], "scope": m["scope"], "allocation_usd": amount}
            )
            remaining = money(remaining - amount)
            for i in groups[m["ad_variant_id"]]:
                group_remaining[i] = money(group_remaining[i] - amount)
    else:

        def score(m: Any) -> Any:
            if request["objective"] == "net_value":
                return m.get("historical_net_value_per_ad_dollar") or float("-inf")
            return m["qualifying_outcomes"] / m["spend_usd"] if m["spend_usd"] else float("-inf")

        tie = rules.get("creative_tiebreak", {})
        eligible.sort(
            key=lambda m: (
                -score(m),
                -tie.get(m["ad_variant_id"], 0),
                m["scope"]["scope_id"],
                m["ad_variant_id"],
            )
        )
        for m in eligible:
            sid = m["scope"]["scope_id"]
            amount = money(
                min(
                    remaining,
                    scope_remaining[sid],
                    m["max_additional_spend_usd"],
                    shared_room(m["ad_variant_id"]),
                )
            )
            if amount <= 0:
                continue
            allocations.append(
                {"ad_variant_id": m["ad_variant_id"], "scope": m["scope"], "allocation_usd": amount}
            )
            remaining = money(remaining - amount)
            scope_remaining[sid] = money(scope_remaining[sid] - amount)
            for i in groups[m["ad_variant_id"]]:
                group_remaining[i] = money(group_remaining[i] - amount)
    from booking_options import signed_booking

    booking = signed_booking(bundle, metrics)
    if booking is not None:
        allocations = [
            {"ad_variant_id": row[0], "scope": {"scope_id": row[1]}, "allocation_usd": row[2]}
            for row in booking["legs"]
        ]
        remaining = money(float(request["budget_usd"]) - booking["cost"])
        for m in metrics:
            m["signed_booking_decision"] = booking
            if booking.get("explicit_projections", True):
                m.pop("forecast", None)
    spent_by_scope = defaultdict(float)
    for a in allocations:
        spent_by_scope[a["scope"]["scope_id"]] += a["allocation_usd"]
    amount_by_pair = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in allocations
    }
    for m in metrics:
        sid = m["scope"]["scope_id"]
        original_cap = next(
            s["scope"]["max_spend_usd"] for s in bundle["scopes"] if s["scope"]["scope_id"] == sid
        )
        room = max(
            0,
            (original_cap if original_cap is not None else float(request["budget_usd"]))
            - spent_by_scope[sid],
        )
        pairroom = max(
            0, m["max_additional_spend_usd"] - amount_by_pair.get((sid, m["ad_variant_id"]), 0)
        )
        m["remaining_bookable_spend_usd"] = (
            money(min(room, pairroom, shared_room(m["ad_variant_id"])))
            if m["eligible_for_rollout"]
            else 0
        )
    if booking is not None:
        for m in metrics:
            m["remaining_bookable_spend_usd"] = 0.0
    return {
        "allocations_json": allocations,
        "unallocated_budget_usd": remaining,
        "decision_metrics_json": metrics,
    }


def explain_verified_plan(plan: dict, request: dict) -> str:
    by_pair = {(m["scope"]["scope_id"], m["ad_variant_id"]): m for m in plan["decision_metrics_json"]}
    chunks = []
    selected = []
    signed = next(
        (m["signed_booking_decision"] for m in by_pair.values() if "signed_booking_decision" in m), None
    )
    if signed is not None and signed.get("explicit_projections", True):
        legs = ", ".join(
            f"{r[0]} in {r[1]} for ${r[2]:.2f}, {r[3]} projected orders and {r[5]}/{r[4]} expected uninstalls"
            for r in signed["legs"]
        )
        rate = (100 * signed["uninstalls"] / signed["installs"]) if signed["installs"] else 0
        return (
            "Book "
            f"{', '.join(signed['labels']) or 'no quoted option'}"
            ". "
            f"{legs}"
            ". Combined projection: "
            f"{signed['orders']}"
            " orders, "
            f"{signed['uninstalls']}"
            "/"
            f"{signed['installs']}"
            " uninstalls ("
            f"{rate:g}"
            "%) versus the "
            f"{request['secondary_limit_pct']}"
            "% account ceiling. Quotes are indivisible and overlapping markets cannot be bought twice."
        )
    for cap in shared_spend_caps(request):
        spent = sum(
            a["allocation_usd"] for a in plan["allocations_json"] if a["ad_variant_id"] in cap["ad_ids"]
        )
        cap_amount = cap["cap_usd"]
        cap_variants = ", ".join(cap["ad_ids"])
        chunks.append(
            f"The shared cap effective {cap['effective_on']} in {request['case_id']} is "
            f"${cap_amount:.2f} across {cap_variants}. Together they receive ${spent:.2f}."
        )
    for allocation in plan["allocations_json"]:
        m = by_pair[(allocation["scope"]["scope_id"], allocation["ad_variant_id"])]
        selected.append(m)
        secondary = m["secondary"]
        value = m["primary"]["value"]
        score = (
            f"${value:.6g} per qualifying outcome"
            if request["objective"] == "cost_per_outcome"
            else f"historical {request['objective']}={value:.6g}"
        )
        chunks.append(
            (
                f"{m['ad_variant_id']}"
                " in "
                f"{m['scope']['scope_id']}"
                ": "
                f"{m['qualifying_outcomes']}"
                " qualifying outcomes from $"
                f"{m['spend_usd']:.2f}"
                ", "
                f"{score}"
                "; "
                f"{secondary['name']}"
                " "
                f"{secondary['numerator']}"
                "/"
                f"{secondary['denominator']}"
                " ("
                f"{secondary['value']:.6g}"
                "%) passes "
                f"{secondary['operator']}"
                " "
                f"{secondary['limit']:g}"
                "%. Remaining capacity for this ad in this scope is $"
                f"{m['remaining_bookable_spend_usd']:.2f}"
                ". The separate unallocated account balance is $"
                f"{plan['unallocated_budget_usd']:.2f}"
                "."
            )
        )
        if request["objective"] == "net_value":
            chunks.append(
                f"Signed contribution ${m['contribution_per_qualifying_outcome_usd']:.2f}/outcome, incentive "
                f"${m['incentive_per_outcome_usd']:.2f}/outcome; historical net contribution per ad dollar "
                f"${m['historical_net_value_per_ad_dollar']:.6g}."
            )
        if "forecast" in m:
            f = m["forecast"]
            chunks.append(
                (
                    "Full reservation $"
                    f"{f['reservation_usd']:.2f}"
                    " projects "
                    f"{f['qualifying_outcomes']}"
                    " whole qualifying outcomes "
                )
                + (f"and ${f['net_value_usd']:.2f} net contribution. " if "net_value_usd" in f else ". ")
                + "Future outcomes are projected, not confirmed."
            )
    excluded = [m for m in plan["decision_metrics_json"] if not m["eligible_for_rollout"]]
    for metric in plan["decision_metrics_json"]:
        guard = metric["secondary"]
        if metric.get("evidence_role") == "context only, scope not eligible":
            chunks.append(
                f"{metric['ad_variant_id']} in {metric['scope']['scope_id']} is context only, scope not eligible."
            )
        elif guard.get("denominator_basis") and guard["denominator"] != metric["qualifying_outcomes"]:
            chunks.append(
                f"{metric['ad_variant_id']} in {metric['scope']['scope_id']}: {guard['denominator_basis']}."
            )
        if metric.get("live_mode_checks"):
            detail = ", ".join(
                f"{r['numerator']}/{r['denominator']} in {r['report_id']}"
                for r in metric["live_mode_checks"]
            )
            chunks.append(
                f"{metric['ad_variant_id']}: first-attempt check {guard['numerator']}/{guard['denominator']} "
                f"against {guard['limit']:g}%, separate live-mode misroutes {detail}."
            )
    if excluded:
        chunks.append(
            "Excluded: "
            + "; ".join(
                f"{m['ad_variant_id']} in {m['scope']['scope_id']}: {', '.join(m['exclusion_reasons'])}"
                for m in excluded
            )
            + "."
        )
    if not selected:
        chunks.append(
            (
                "Current budget, evidence, eligibility and approvals support no new booking. Keep the "
                "unallocated balance and revisit the specific exclusions when evidence or inventory changes."
            )
        )
    if len(selected) > 1:
        spend = sum(m["spend_usd"] for m in selected)
        count = sum(m["qualifying_outcomes"] for m in selected)
        numerator = sum(m["secondary"]["numerator"] for m in selected)
        denominator = sum(m["secondary"]["denominator"] for m in selected)
        chunks.append(
            (
                "Booked historical cohorts total $"
                f"{spend:.2f}"
                ", "
                f"{count}"
                " qualifying outcomes, pooled cost $"
                f"{spend / count:.6g}"
                "/outcome and reviewed secondary "
                f"{numerator}"
                "/"
                f"{denominator}"
                " ("
                f"{100 * numerator / denominator:.6g}"
                "%). Each cohort must pass separately."
            )
        )
    if re.search(r"playback|CTA clicks|played|segment", request["question"], re.I):
        for metric in plan["decision_metrics_json"]:
            for segment in metric["derived_checks"]["video_segments"]:
                ratio = segment["calculated"]["cta_clicks_per_100_playbacks_at_start"]
                chunks.append(
                    (
                        f"{segment['segment_report_id']}"
                        " original window ["
                        f"{segment['segment_start_ms']}"
                        ","
                        f"{segment['segment_end_ms']}"
                        ") ms: "
                        f"{segment['cta_clicks']}"
                        " CTA clicks / "
                        f"{segment['playbacks_at_start']}"
                        " starting playbacks = "
                    )
                    + (f"{ratio:.6g} per 100" if ratio is not None else "undefined")
                    + ". Engagement is a test signal, not causal qualifying-outcome lift."
                )
    return " ".join(chunks)


def creative_design_audit(bundle: dict, comp: Any, visuals: Any = None) -> dict:
    """Compare actual catalog packages and cohorts; an added line preserves the original body."""
    visuals = visuals or {}
    arms = defaultdict(list)
    for row in comp["design"]:
        arms[row["arm_id"]].append(row["delivery_id"])
    if len(arms) != 2:
        return {
            "isolated_change": False,
            "changes": ["more than two assigned arms"],
            "description": "Interpret the complete assigned packages.",
        }
    scope_map = {s["scope"]["scope_id"]: s["scope"] for s in bundle["scopes"]}
    groups = [
        [d for d in comp["arm_deliveries"] if d and d["delivery"]["delivery_id"] in ids]
        for ids in arms.values()
    ]
    if not all(groups):
        return {
            "isolated_change": False,
            "changes": ["missing arm evidence"],
            "description": "Arm evidence is incomplete.",
        }
    values = lambda rows, key: {str(d["ad"].get(key, "")) for d in rows}
    copies = [values(g, "ad_copy") for g in groups]
    ctas = [{" ".join(v.casefold().split()) for v in values(g, "cta")} for g in groups]
    media = [
        {visuals.get(d["ad"]["ad_id"], {}).get("sha256") or d["ad"].get("media_path", "") for d in g}
        for g in groups
    ]
    changes = []
    for name, sets in (("ad copy", copies), ("CTA", ctas), ("associated asset", media)):
        if sets[0] != sets[1]:
            changes.append(name)
    fields = (
        "country",
        "region",
        "audience",
        "platform",
        "channel",
        "device",
        "os",
        "language",
        "age_band",
        "eligible",
    )
    cohort_changes = []
    for field in fields:
        vals = [
            {str(scope_map.get(d["delivery"]["scope_id"], {}).get(field, "unknown")) for d in g}
            for g in groups
        ]
        if vals[0] != vals[1]:
            cohort_changes.append(field)
    if cohort_changes:
        changes.append("cohort/delivery dimensions")

    def windows(rows: list[dict]) -> Any:
        intervals = sorted(
            {(s["segment_start_ms"], s["segment_end_ms"]) for d in rows for s in d.get("segments", [])}
        )
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(end, merged[-1][1])
            else:
                merged.append([start, end])
        return merged

    played = [windows(g) for g in groups]
    if all(played) and played[0] != played[1]:
        changes.append("played original-video window")
    prefix = None
    if len(copies[0]) == len(copies[1]) == 1:
        original = next(iter(copies[0]))
        treatment = next(iter(copies[1]))
        if original and treatment != original and treatment.endswith(original):
            prefix = treatment[: -len(original)].strip()
    isolated = (
        len(changes) == 1 and not cohort_changes and all(len(v) == 1 for v in copies + ctas + media)
    )
    if isolated and prefix:
        description = (
            "The treatment adds exactly this opening line: "
            + prefix
            + (
                " The original body copy, CTA, associated asset and compared cohort dimensions remain "
                "unchanged. Adding a line does not contradict retaining the original body."
            )
        )
    elif isolated:
        description = (
            "The recorded packages differ in one component: "
            + changes[0]
            + "; the other compared catalog and cohort fields match."
        )
    else:
        description = (
            "Compare the complete assigned packages. Differences include: "
            + (", ".join(changes) or "no independently verified single component")
            + ". Do not credit an individual element from this contrast alone."
        )
    return {
        "isolated_change": isolated,
        "changes": changes,
        "cohort_fields_differ": cohort_changes,
        "added_opening_line": prefix,
        "original_body_unchanged": bool(prefix),
        "played_window_unions_ms": played,
        "description": description,
    }


def comparison_results(bundle: dict, visuals: Any = None) -> list:
    request = bundle["request"]
    results = []
    for comp in bundle["comparisons"]:
        assignment_quality = comp.get("assignment_audit_result", {})
        arms = defaultdict(list)
        design = {}
        for row in comp["design"]:
            arms[row["arm_id"]].append(row["delivery_id"])
            design[row["arm_id"]] = row
        summaries = []
        arm_metrics = []
        for arm_id, dids in arms.items():
            rows = [r for r in comp["arm_deliveries"] if r and r["delivery"]["delivery_id"] in dids]
            # One record per delivery even if the source design accidentally repeats it.
            rows = list({r["delivery"]["delivery_id"]: r for r in rows}.values())
            spend = sum(r["delivery"]["spend_usd"] for r in rows)
            counts = [r["calculated"]["qualifying_outcomes"] for r in rows]
            count = sum(counts) if all(x is not None for x in counts) else None
            guards = [r["guardrail_report"] for r in rows]
            num = (
                sum(r["numerator"] for r in guards)
                if all(r and r["numerator"] is not None for r in guards)
                else None
            )
            den = (
                sum(r["denominator"] for r in guards)
                if all(r and r["denominator"] is not None for r in guards)
                else None
            )
            pct = 100 * num / den if num is not None and den else None
            secondary_confirmed = all(r["calculated"]["secondary_status"] == "confirmed" for r in rows)
            passing = (
                meets(pct, request["secondary_operator"], float(request["secondary_limit_pct"]))
                if secondary_confirmed
                else None
            )
            record = {
                "arm_id": arm_id,
                "delivery_ids": dids,
                "spend_usd": round(spend, 6),
                "qualifying_outcomes": count,
                "cost_per_outcome_usd": round(spend / count, 6) if count else None,
                "secondary_numerator": num,
                "secondary_denominator": den,
                "secondary_pct": round(pct, 6) if pct is not None else None,
                "meets_limit": passing,
                "status": "confirmed"
                if count is not None and pct is not None and secondary_confirmed
                else "pending",
            }
            if len(rows) > 1 and assignment_quality and not assignment_quality["pooling_supported"]:
                record.update(
                    {
                        "qualifying_outcomes": None,
                        "cost_per_outcome_usd": None,
                        "secondary_pct": None,
                        "meets_limit": None,
                        "secondary_numerator": None,
                        "secondary_denominator": None,
                        "reported_delivery_secondary_numerator_sum": num,
                        "reported_delivery_secondary_denominator_sum": den,
                        "status": "unavailable",
                        "pooling_supported": False,
                        "reported_delivery_count_sum": count,
                        "component_results": [
                            {
                                "delivery_id": r["delivery"]["delivery_id"],
                                "scope_id": r["delivery"]["scope_id"],
                                **r["calculated"],
                            }
                            for r in rows
                        ],
                    }
                )
            arm_metrics.append(record)
            if record.get("pooling_supported") is False:
                detail = "; ".join(
                    f"{r['delivery']['delivery_id']} in {r['delivery']['scope_id']}: "
                    f"spend ${r['delivery']['spend_usd']:.2f}, outcomes {r['calculated']['qualifying_outcomes']}, "
                    f"cost/outcome {r['calculated']['cost_per_outcome']}, secondary {r['calculated']['secondary_pct']}%"
                    for r in rows
                )
                summaries.append(
                    (
                        f"{arm_id}"
                        ": "
                        f"{detail}"
                        ". Recorded delivery outcomes sum to "
                        f"{count}"
                        ", but unique eligible pooling is not established; no pooled CPO or guardrail verdict "
                        "is asserted."
                    )
                )
            else:
                summaries.append(
                    f"{arm_id}: spend ${spend:.2f}, qualifying outcomes {count}, cost/outcome "
                    + (f"${spend / count:.6g}" if count else "undefined")
                    + f", {request['secondary_metric']} "
                    + (f"{num}/{den} = {pct:.6g}%" if pct is not None else "pending/unavailable")
                    + f", meets limit={passing}."
                )
        design_audit = creative_design_audit(bundle, comp, visuals)
        interpretation = design_audit["description"]
        if (
            assignment_quality.get("causal_comparison_supported")
            and design_audit["isolated_change"]
            and all(a["status"] == "confirmed" for a in arm_metrics)
        ):
            interpretation += (
                " With the recorded random assignment and qualifying-unit definition, this supports "
                "attribution to the assigned variant within the tested cohort. It does not prove a "
                "psychological mechanism or guarantee the same lift in untested markets."
            )
        elif any(a["status"] != "confirmed" for a in arm_metrics):
            interpretation += " Wait for complete qualifying outcomes and secondary review before concluding an effect."
        results.append(
            {
                "status": "analyzed",
                "comparison_id": comp["comparison_id"],
                "arms": list(arms),
                "assignment_quality": assignment_quality,
                "creative_design_audit": design_audit,
                "varied": list(dict.fromkeys(x["changed_element"] for x in design.values())),
                "held_fixed": list(dict.fromkeys(x["held_fixed"] for x in design.values())),
                "assignment_audit": list(dict.fromkeys(x["assignment_method"] for x in design.values())),
                "arm_metrics": arm_metrics,
                "finding": " ".join(summaries) + " " + interpretation,
            }
        )
    return results


def price_test(test: dict, unallocated: Any, request: dict | None = None) -> Any:
    """Compute two-arm cost and earliest readout. Delivery start is day zero."""
    test = dict(test)
    terms = test.get("cost_terms") or {}
    per_arm = terms.get("media_per_arm_usd")
    quoted_total = terms.get("quoted_total_cost_usd")
    setup = terms.get("one_time_fees_usd") or 0
    if per_arm is not None or quoted_total is not None:
        total = money(
            (float(quoted_total) if quoted_total is not None else 2 * float(per_arm)) + float(setup)
        )
        test.update(
            {
                "estimated_cost_usd": total,
                "available_for_test_usd": unallocated,
                "fits_budget": total <= unallocated + 1e-9,
                "budget_surplus_usd": round(unallocated - total, 2),
                "shortfall_usd": round(max(0, total - unallocated), 2),
                "affordable_media_per_arm_usd": money(max(0, unallocated - float(setup)) / 2),
            }
        )
    timing = dict(test.get("timing") or {})
    if timing and not timing.get("result_deadline"):
        timing["result_deadline"] = (request or {}).get("decision_deadline")
    if (
        timing.get("start_date")
        and timing.get("recipients_per_arm") is not None
        and timing.get("recipients_per_arm_per_day")
    ):
        days = math.ceil(timing["recipients_per_arm"] / timing["recipients_per_arm_per_day"])
        report = date.fromisoformat(timing["start_date"]) + timedelta(
            days=days + (timing.get("review_days") or 0)
        )
        test["timing"] = {**timing, "delivery_days": days, "earliest_result_date": report.isoformat()}
        capacity = timing.get("available_recipients_per_arm")
        test["fits_sample_capacity"] = capacity is None or timing["recipients_per_arm"] <= capacity
        if timing.get("result_deadline"):
            test["fits_deadline"] = (
                report <= date.fromisoformat(timing["result_deadline"]) and test["fits_sample_capacity"]
            )
    test["eligible_for_future_test"] = (
        (
            test.get("fits_budget")
            and test.get("fits_sample_capacity", True)
            and test.get("fits_deadline", True)
        )
        if "fits_budget" in test
        else None
    )
    return test


def test_verdicts(tests: list, request: dict) -> list[str]:
    groups = defaultdict(list)
    for i, test in enumerate(tests):
        if "estimated_cost_usd" in test:
            groups[test.get("mutually_exclusive_group") or str(i)].append(test)
    answers = []
    for slots in groups.values():

        def label(slot: Any) -> Any:
            return slot.get("slot_name") or "Proposed test"

        feasible = [s for s in slots if s.get("eligible_for_future_test") is True]
        details = []
        for slot in slots:
            timing = slot.get("timing") or {}
            gaps = []
            if slot["shortfall_usd"] > 0:
                gaps.append(f"needs ${slot['shortfall_usd']:.2f} more")
            if slot.get("fits_sample_capacity") is False:
                shortfall = timing["recipients_per_arm"] - timing["available_recipients_per_arm"]
                gaps.append(f"needs {shortfall} more approved recipients per arm")
            if timing.get("earliest_result_date") and timing.get("result_deadline"):
                late = (
                    date.fromisoformat(timing["earliest_result_date"])
                    - date.fromisoformat(timing["result_deadline"])
                ).days
                if late > 0:
                    gaps.append(f"needs {late} more day{'s' if late != 1 else ''} before the deadline")
            details.append(
                f"{label(slot)} costs ${slot['estimated_cost_usd']:.2f}"
                + (
                    f" for {timing['recipients_per_arm']} per arm"
                    if timing.get("recipients_per_arm")
                    else ""
                )
                + (
                    f", result {timing['earliest_result_date']}"
                    if timing.get("earliest_result_date")
                    else ""
                )
                + (", " + " and ".join(gaps) if gaps else "")
            )
        if feasible:
            chosen = max(feasible, key=lambda s: (s.get("timing") or {}).get("recipients_per_arm") or 0)
            answer = f"Choose {label(chosen)} within the quoted constraints. "
        else:
            answer = "No feasible test. "
        answer += ". ".join(details) + "."
        for slot in slots:
            slot["test_verdict"] = answer
        answers.append(answer)
    return answers


def reconcile_test_prices(test: dict, source_text: Any) -> Any:
    """Use explicit quoted prices only; never reinterpret a rollout cap as a per-arm fee."""
    terms = test.get("cost_terms")
    if not terms:
        return []
    changes = []
    per_arm = []
    for pattern in (
        r"\$([\d,.]+)(?:\s+(?:of|in)\s+media)?\s+(?:per|for\s+each|for\s+each\s+test)\s+arm",
        r"\$([\d,.]+)[- ]per[- ]arm",
        r"each\s+(?:test\s+)?arm.{0,20}?\$([\d,.]+)",
    ):
        per_arm.extend(number(x) for x in re.findall(pattern, source_text, re.I))
    total = [number(x) for x in re.findall(r"\$([\d,.]+)\s+(?:total|for both arms)", source_text, re.I)]
    fees = [
        number(x)
        for x in re.findall(
            r"(?:setup|one.time fee|readout setup).{0,20}?\$([\d,.]+)", source_text, re.I
        )
    ]
    for field, values in (("media_per_arm_usd", per_arm), ("quoted_total_cost_usd", total)):
        value = terms.get(field)
        if value is not None and not any(abs(value - v) < 1e-8 for v in values):
            distinct = set(values)
            if len(distinct) == 1:
                terms[field] = next(iter(distinct))
                changes.append("Reconciled " + field + " to the unique signed quote")
            else:
                terms[field] = None
                changes.append("Removed unsupported " + field)
    if len(set(fees)) == 1:
        terms["one_time_fees_usd"] = fees[0]
    elif terms.get("one_time_fees_usd") and not any(
        abs(terms["one_time_fees_usd"] - v) < 1e-8 for v in fees
    ):
        terms["one_time_fees_usd"] = None
        changes.append("Removed unsupported setup fee")
    if terms.get("media_per_arm_usd") is None and terms.get("quoted_total_cost_usd") is None:
        test.pop("cost_terms", None)
    return changes
