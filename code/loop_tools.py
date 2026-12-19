"""Case-bound tool definitions and dispatch for campaign planning."""

from __future__ import annotations

from typing import Any

import json
from jsonschema import Draft202012Validator
from planning import allocate, base_constraints, price_test
from audits import audit_assignments, review_block
from contracts import obj
from pixel_review import recheck_frame


def definition(
    name: str, description: str, fields: dict | None = None, required: tuple[str, ...] | list[str] = ()
) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": fields or {},
            "required": list(required),
            "additionalProperties": False,
        },
    }


TEXT = {"type": "string"}
NUMBER = {"type": "number", "minimum": 0}
TOOLS = [
    definition(
        "get_campaign_brief",
        "Read this campaign's client brief, goal and audience before interpreting creative cues.",
    ),
    definition(
        "query_case_evidence",
        (
            "Read as-of scoped inventory, latest approval clauses, delivery and report IDs, and comparison "
            "references. Other cases and future evidence are inaccessible."
        ),
    ),
    definition(
        "compute_metrics",
        (
            "Calculate objective, secondary numerator/denominator, status and spend room for each scoped "
            "candidate. Missing evidence remains unresolved."
        ),
    ),
    definition(
        "audit_assignments",
        (
            "Get the assignment and uniqueness assessment for observed comparisons. An empty list means no "
            "visible comparison."
        ),
    ),
    definition(
        "inspect_creatives",
        (
            "Inspect a supplied ad's actual visual evidence. For a targeted reading provide a video window "
            "[start,end] in milliseconds or an approved top crop percentage. Unknown ads, unserved windows and "
            "unapproved crops return errors."
        ),
        {
            "ad_id": TEXT,
            "window_ms": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
                "minItems": 2,
                "maxItems": 2,
            },
            "crop_top_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
        },
        ["ad_id"],
    ),
    definition(
        "review_approval_block",
        (
            "Test a literal current clause for one supplied ad and scope. Returns the quoted clause, booked "
            "surface and exact observed evidence. An accepted block constrains the next allocation."
        ),
        {"ad_id": TEXT, "scope_id": TEXT, "clause": TEXT},
        ["ad_id", "scope_id", "clause"],
    ),
    definition(
        "recheck_frame",
        (
            "Reread original pixels for a previously grounded block. Returns fresh observations and hashes "
            "from the booked crop or played window. Conflicting pixels can release the block."
        ),
        {"ad_id": TEXT, "scope_id": TEXT},
        ["ad_id", "scope_id"],
    ),
    definition(
        "allocate_rollout",
        (
            "Build the source-verified booking and explanations under current approval findings. Returns "
            "immutable amounts, excluded pairs and future test options. Use before finalize_plan."
        ),
    ),
    definition(
        "price_test",
        (
            "Recompute a proposed two-arm test against available funds, roster and inclusive deadline. Returns "
            "constraints and any funding or timing gap. Choose an index from allocate_rollout."
        ),
        {"test_index": {"type": "integer", "minimum": 0}},
        ["test_index"],
    ),
    definition(
        "finalize_plan",
        (
            "Authorize the verified booking. Supply exactly the proposed funded pairs and balance. Cite "
            "observed IDs and an optional short decision explanation. Numeric or unsupported claims return a "
            "correction request."
        ),
        {
            "allocations": {
                "type": "array",
                "items": obj({"ad_id": TEXT, "scope_id": TEXT, "usd": NUMBER}),
            },
            "unallocated_usd": NUMBER,
            "evidence_ids": {"type": "array", "items": TEXT},
            "decision": TEXT,
        },
        ["allocations", "unallocated_usd", "evidence_ids", "decision"],
    ),
]
TOOLS.extend(
    [
        definition(
            "extract_booking_options",
            (
                "Extract signed standalone and bundle alternatives with quoted numeric evidence. Use for "
                "indivisible or explicitly projected booking requests."
            ),
        ),
        definition(
            "choose_booking_options",
            (
                "Enumerate non-overlapping subsets of the extracted quotes under budget, local caps and the "
                "combined secondary limit. Returns chosen legs and projected populations."
            ),
        ),
    ]
)
SCHEMAS = {t["name"]: Draft202012Validator(t["input_schema"]) for t in TOOLS}


class CaseTools:
    def __init__(self, agent: Any, request: dict) -> None:
        self.agent, self.request = agent, request
        self.rules = base_constraints(request)
        self.bundle = agent.store.query_case_evidence(
            request, self.rules["required_secondary_window_days"]
        )
        self.draft = None
        self.trace = None
        self.blocks = {}
        self.visuals = None
        self.rechecks = []
        self.extra_reviews = []
        self.approved = False
        self.creative_checks = {}
        self.assignment_reviews = None

    def group(self, sid: str, aid: str) -> dict:
        for group in self.bundle["scopes"]:
            if group["scope"]["scope_id"] == sid and any(
                d["ad"]["ad_id"] == aid for d in group["deliveries"]
            ):
                return group
        raise ValueError("Pair outside request")

    def inspect(self) -> dict:
        if self.visuals is None:
            self.visuals = self.agent.retrieve_creatives(self.bundle)
        return self.visuals

    def option_sheet(self) -> dict:
        from option_extraction import extract_booking_options

        if "booking_extraction" not in self.bundle:
            self.bundle["booking_extraction"] = extract_booking_options(self.bundle, self.agent.model)
        result = self.bundle["booking_extraction"]
        return {k: v for k, v in result.items() if k not in {"raw", "usage"}}

    def ensure_plan(self) -> dict:
        if self.draft is None:
            self.option_sheet()
            self.agent.loop_extraction = self.bundle["booking_extraction"]
            self.agent.loop_blocks = self.blocks
            self.agent.loop_creative_checks = self.creative_checks
            self.agent.loop_assignment_reviews = self.assignment_reviews
            self.draft, self.trace = self.agent.run(self.request)
        return self.draft

    def booking(self) -> dict:
        r = self.ensure_plan()
        return {
            "allocations": [
                {
                    "ad_id": a["ad_variant_id"],
                    "scope_id": a["scope"]["scope_id"],
                    "usd": a["allocation_usd"],
                }
                for a in r["allocations_json"]
            ],
            "unallocated_usd": r["unallocated_budget_usd"],
            "tests": [
                {"index": i, "slot": t.get("slot_name"), "verdict": t.get("test_verdict")}
                for i, t in enumerate(r["comparisons_json"])
                if t["status"] == "proposed"
            ],
            "evidence_ids": [ref["source_id"] for ref in r["evidence_refs_json"]][:20],
            "basis": r["rationale"][:650],
        }

    def inspect_creative(self, name: str, args: dict) -> dict:
        report = self.inspect().get(args["ad_id"])
        if not report:
            raise ValueError("No visual evidence for the supplied ID")
        if "crop_top_pct" in args:
            cropped = report.get("approved_crop_inspection", {})
            if cropped.get("crop_top_pct") != args["crop_top_pct"]:
                raise ValueError("Crop not approved")
            report = cropped
        if "window_ms" in args:
            start, end = args["window_ms"]
            allowed = [
                s
                for g in self.bundle["scopes"]
                for d in g["deliveries"]
                if d["ad"]["ad_id"] == args["ad_id"]
                for s in d["segments"]
            ]
            if not any(s["segment_start_ms"] <= start < end <= s["segment_end_ms"] for s in allowed):
                raise ValueError("Window must be within a served segment")
            report = self.agent.inspector.inspect(
                report["media_path"], focus_ms=[start, (start + end) // 2], focus_only=True
            )
        return {k: report[k] for k in ("media_path", "summary", "observations", "sha256") if k in report}

    def check_approval(self, name: str, args: dict) -> dict:
        aid, sid = args["ad_id"], args["scope_id"]
        g = self.group(sid, aid)
        if name == "review_approval_block":
            clause = args["clause"]
            if not clause or not any(
                clause in x
                for x in [
                    self.request["question"],
                    *[l["reason"] for l in g["current_ad_limits"] if l["ad_id"] == aid],
                ]
            ):
                raise ValueError("Clause does not occur in the scoped request or approval")
            from creative_gate import verify_creative

            if (sid, aid) not in self.creative_checks:
                self.creative_checks[sid, aid] = verify_creative(
                    self.agent.inspector,
                    self.request,
                    g,
                    aid,
                    self.agent.model,
                    self.agent.inspector.model,
                )
            result = self.creative_checks[sid, aid]
            self.extra_reviews.append({"ad_id": aid, "scope_id": sid, **result})
            violations = [
                c
                for c in result["checks"]
                if c["status"] == "violation"
                and c["observed_evidence"].strip()
                and any(q["clause"] == c["clause"] for q in result["conditions"])
            ]
            if violations:
                cue = violations[0]
                self.blocks[sid, aid] = {
                    "ad_id": aid,
                    "scope_id": sid,
                    "surface": "artwork",
                    "violated_clause": cue["clause"],
                    "observed_evidence": cue["observed_evidence"],
                    "reason": cue["observed_evidence"],
                }
            return {k: v for k, v in result.items() if k != "usage"}
        block = self.blocks.get((sid, aid))
        if not block:
            raise ValueError("Review a specific block first")
        result = recheck_frame(self.agent.inspector, g, block, self.agent.inspector.model)
        self.rechecks.append(result)
        if not result["confirmed"] and block["surface"] in {"artwork", "played window"}:
            self.blocks.pop((sid, aid), None)
            self.draft = None
        return {
            "confirmed": result["confirmed"],
            "frames": [{"sha256": f["sha256"], "answer": f["answer"]} for f in result["frames"]],
        }

    def finalize(self, name: str, args: dict) -> dict:
        if self.draft is None:
            raise ValueError("Call allocate_rollout after gathering the evidence")
        basis = self.booking()
        key = lambda a: (a["ad_id"], a["scope_id"], a["usd"])
        if (
            sorted(map(key, args["allocations"])) != sorted(map(key, basis["allocations"]))
            or args["unallocated_usd"] != basis["unallocated_usd"]
        ):
            raise ValueError("Copy the amounts and balance returned by allocate_rollout")
        refs = {r["source_id"] for r in self.draft["evidence_refs_json"]}
        if not args["evidence_ids"] or set(args["evidence_ids"]) - refs:
            raise ValueError("Cite IDs in the case evidence")
        from creative_gate import missing_positive_checks

        missing = missing_positive_checks(self.bundle, self.draft, self.trace)
        if missing:
            raise ValueError("Positive creative approval missing: " + ", ".join(missing))
        from evaluation.verifier import verify

        audit = verify(self.agent.store, self.request, self.draft, self.trace)
        if audit["errors"]:
            raise ValueError("Source verification failed: " + ", ".join(audit["errors"]))
        self.approved = True
        # Deterministic prose already incorporates amounts, exclusions, outcome, guardrails and future-test verdict.
        self.draft["rationale"] += (
            " Decision sources: " + ", ".join(dict.fromkeys(args["evidence_ids"])) + "."
        )
        return {"approved": True}

    def call(self, name: str, args: dict) -> dict | list:
        if name not in SCHEMAS or not SCHEMAS[name].is_valid(args):
            raise ValueError("Unknown tool or invalid arguments")
        if name == "extract_booking_options":
            return self.option_sheet()
        if name == "choose_booking_options":
            self.option_sheet()
            plan = allocate(self.bundle, self.rules)
            return next(
                (
                    m["signed_booking_decision"]
                    for m in plan["decision_metrics_json"]
                    if "signed_booking_decision" in m
                ),
                {
                    "status": "no validated explicit package",
                    "verified_allocations": plan["allocations_json"],
                },
            )
        if name == "get_campaign_brief":
            return self.agent.store.get_campaign_brief(self.request["campaign_id"])
        if name == "query_case_evidence":
            return [
                {
                    "scope": {
                        k: g["scope"][k]
                        for k in ("scope_id", "region", "channel", "eligible", "max_spend_usd")
                    },
                    "approvals": [
                        {k: l[k] for k in ("limit_id", "ad_id", "reason", "max_spend_usd")}
                        for l in g["current_ad_limits"]
                    ],
                    "ads": [
                        {
                            "id": d["ad"]["ad_id"],
                            "delivery": d["delivery"]["delivery_id"],
                            "primary": (d["qualifying_report"] or {}).get("report_id"),
                            "secondary": (d["guardrail_report"] or {}).get("report_id"),
                        }
                        for d in g["deliveries"]
                    ],
                }
                for g in self.bundle["scopes"]
            ]
        if name == "compute_metrics":
            source = self.draft or allocate(self.bundle, self.rules)
            return [
                {
                    k: m[k]
                    for k in (
                        "ad_variant_id",
                        "scope",
                        "primary",
                        "secondary",
                        "exclusion_reasons",
                        "delivery_ids",
                    )
                }
                for m in source["decision_metrics_json"]
            ]
        if name == "audit_assignments":
            if self.assignment_reviews is None:
                self.assignment_reviews = audit_assignments(self.bundle, self.agent.model)
            return [
                {
                    "comparison_id": r["comparison_id"],
                    "causal": r["result"]["causal_comparison_supported"],
                    "summary": r["result"]["summary"][:400],
                }
                for r in self.assignment_reviews
            ]
        if name == "allocate_rollout":
            return self.booking()
        if name == "inspect_creatives":
            return self.inspect_creative(name, args)
        if name in {"review_approval_block", "recheck_frame"}:
            return self.check_approval(name, args)
        if name == "price_test":
            record = self.ensure_plan()
            i = args["test_index"]
            if (
                i >= len(record["comparisons_json"])
                or record["comparisons_json"][i]["status"] != "proposed"
            ):
                raise ValueError("Index must identify a proposed test")
            return price_test(
                record["comparisons_json"][i], record["unallocated_budget_usd"], self.request
            )
        if name == "finalize_plan":
            return self.finalize(name, args)
