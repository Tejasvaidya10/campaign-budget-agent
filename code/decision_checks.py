"""Final-decision consistency and source-grounded descriptions."""

import re

MONEY = re.compile(r"\$\s*\d|\b\d+(?:\.\d+)?\s*USD\b", re.I)
ROLLOUT = re.compile(
    r"\b(?:rollout|roll out|allocate|fund|book|apply the (?:full )?budget|keep for launch)\b", re.I
)


def contradictory_claim(creative: dict, allocations: list) -> bool:
    sid = (creative.get("scope") or {}).get("scope_id")
    aid = creative.get("ad_variant_id")
    funded = {a["ad_variant_id"] for a in allocations if not sid or a["scope"]["scope_id"] == sid}
    for field in ("proposed_change", "reason"):
        for sentence in re.split(r"(?<=[.!?])\s+|;\s*", creative.get(field) or ""):
            targets = set(re.findall(r"\bad_\d+\b", sentence)) or ({aid} if aid else set())
            if not targets - funded:
                continue
            if re.search(
                r"\b(?:do not|never|cannot|avoid|exclude|hold back|no rollout|not funded|not approved for rollout)\b",
                sentence,
                re.I,
            ):
                continue
            if ROLLOUT.search(sentence) or MONEY.search(sentence):
                return True
    return bool(aid and aid not in funded and creative.get("timing") == "current_rollout")


def reconcile_creative(creative: dict, plan: dict) -> dict:
    if not contradictory_claim(creative, plan["allocations_json"]):
        return creative
    aid = creative.get("ad_variant_id")
    scope = (creative.get("scope") or {}).get("scope_id")
    affected = [
        m
        for m in plan["decision_metrics_json"]
        if m["ad_variant_id"] == aid and (not scope or m["scope"]["scope_id"] == scope)
    ]
    reasons = list(dict.fromkeys(reason for m in affected for reason in m["exclusion_reasons"]))
    return {
        **creative,
        "timing": "not_funded",
        "proposed_change": "Defer this proposed change.",
        "reason": "Verified booking decision: "
        + (
            ", ".join(
                re.sub(r"\$\s*\d+(?:[.,]\d+)*", "the advertised price", reason) for reason in reasons
            )
            if reasons
            else "the available budget went to the selected inventory"
        )
        + ".",
    }


def describe_case(record: dict) -> str:
    allocations = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
        for a in record["allocations_json"]
    }
    parts = []
    for m in record["decision_metrics_json"]:
        pair = m["ad_variant_id"], m["scope"]["scope_id"]
        amount = allocations.get(pair, 0)
        guard = m["secondary"]
        decision = (
            f"funded ${amount:.2f}"
            if amount
            else "excluded ("
            + ", ".join(m["exclusion_reasons"] or ["ranked below funded inventory or exhausted budget"])
            + ")"
        )
        parts.append(
            f"{'/'.join(pair)} {decision}, {m['primary']['name']} {m['primary']['value']} ({m['primary']['status']}), "
            f"{guard['name']} {guard['numerator']}/{guard['denominator']} vs {guard['operator']} {guard['limit']}%, "
            + ", ".join(m["delivery_ids"])
        )
    parts.append(f"Unallocated ${record['unallocated_budget_usd']:.2f}.")
    parts.extend(
        dict.fromkeys(c["test_verdict"] for c in record["comparisons_json"] if c.get("test_verdict"))
    )
    return ". ".join(parts).replace("..", ".")


def explain_unfunded_and_guardrails(record: dict, request: dict, trace: dict) -> str:
    from planning import base_constraints

    pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in record["allocations_json"]}
    metrics = record["decision_metrics_json"]
    chosen = [m for m in metrics if (m["ad_variant_id"], m["scope"]["scope_id"]) in pairs]
    chunks = []
    tool = next((item for item in trace["tool_calls"] if item["name"] == "allocate_rollout"), {})
    cue_scores = tool.get("arguments", {}).get("creative_tiebreak", {})
    proofs = {(p["ad_id"], p["scope_id"]): p for p in trace.get("creative_approval_checks", [])}
    rules = base_constraints(request)
    if rules["minimum_confirmed_outcomes"] > 1:
        chunks.append(
            (
                "Booking required at least "
                f"{rules['minimum_confirmed_outcomes']}"
                " confirmed qualifying outcomes per candidate."
            )
        )
    market = re.search(r"([\d.]+)% [\w-]+ cap in every funded market", request["question"], re.I)
    if market:
        cap = float(market[1])
        chunks.append(f"Each funded market must independently meet the {cap:g}% secondary cap.")
        for label, num, den in re.findall(
            r"([^.:]+): spend [^.]+? from (\d+) installs with (\d+) expected uninstall",
            request["question"],
            re.I,
        ):
            # Catalog quotes state installs before uninstalls.
            installs, uninstalls = int(num), int(den)
            if installs and 100 * uninstalls > cap * installs:
                chunks.append(
                    (
                        f"{label.strip()}"
                        " fails that market cap at "
                        f"{uninstalls}"
                        "/"
                        f"{installs}"
                        " ("
                        f"{100 * uninstalls / installs:g}"
                        "%)."
                    )
                )
        signed = next(
            (m.get("signed_booking_decision") for m in chosen if m.get("signed_booking_decision")), None
        )
        if signed:
            for aid, sid, _, _, den, num in signed["legs"]:
                if den:
                    chunks.append(
                        f"{aid} in {sid} meets the market cap at {num}/{den} ({100 * num / den:g}%)."
                    )
    for m in metrics:
        aid, sid = m["ad_variant_id"], m["scope"]["scope_id"]
        if not m["eligible_for_rollout"] or (aid, sid) in pairs:
            continue
        value = m["primary"]["value"]
        room = m["remaining_bookable_spend_usd"]
        if m.get("signed_booking_decision"):
            detail = "the chosen signed package uses the eligible inventory under the overlap and rate constraints"
        elif rules["allocation_mode"] == "single_block" and chosen:
            f = m.get("forecast", {})
            detail = (
                "its only allowable block costs $"
                f"{m['max_additional_spend_usd']:.2f}"
                " and projects "
                f"{f.get('qualifying_outcomes', 'unconfirmed')}"
                " qualifying outcomes, and the request permits one block"
            )
        elif any(
            b["scope"]["scope_id"] == sid
            and b["primary"]["value"] == value
            and cue_scores.get(b["ad_variant_id"], 0) > cue_scores.get(aid, 0)
            for b in chosen
        ):
            winner = next(
                b
                for b in chosen
                if b["scope"]["scope_id"] == sid
                and b["primary"]["value"] == value
                and cue_scores.get(b["ad_variant_id"], 0) > cue_scores.get(aid, 0)
            )
            selected_id = winner["ad_variant_id"]
            observed = [
                c["observed_evidence"]
                for c in proofs.get((selected_id, sid), {}).get("checks", [])
                if c["status"] == "pass"
            ]
            detail = (
                f"it tied {selected_id} on {m['primary']['name']}, and "
                f"{selected_id} had stronger evidence for the named placement cue"
            )
            if observed:
                detail += f" ({observed[0].rstrip('.')})"
        elif not room:
            detail = (
                f"its {m['primary']['name']} was {value} and the selected bookings left no capacity "
                "under the applicable placement or shared cap"
            )
        elif not record["unallocated_budget_usd"]:
            detail = (
                f"its {m['primary']['name']} was {value} and higher-ranked or tied bookings used "
                "the account budget"
            )
        else:
            available = record["unallocated_budget_usd"]
            detail = (
                f"its {m['primary']['name']} was {value} and the remaining ${available:.2f} did not "
                "support an additional verified booking"
            )
        chunks.append(f"{aid} in {sid} was eligible and received no funding because {detail}.")
    return " ".join(chunks)
