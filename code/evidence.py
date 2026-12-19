"""Read-only evidence tools. Reports become visible on reported_on, never earlier."""

from __future__ import annotations

from typing import Any

import csv
import hashlib
import json
import math
import re
from contextlib import closing
import sqlite3
from collections import defaultdict
from pathlib import Path
from security_controls import bounded_dataset_file


TABLES = (
    "ads",
    "case_scopes",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "ad_limits",
    "ab_tests",
    "video_segment_metrics",
)


def latest(rows: list[dict], keys: Any, cutoff: Any) -> list:
    """Select a single latest visible snapshot per key, not cumulative snapshots."""
    found = {}
    for row in rows:
        if row.get("reported_on", "") > cutoff:
            continue
        key = tuple(row[k] for k in keys)
        if key not in found or row["reported_on"] > found[key]["reported_on"]:
            found[key] = row
    return list(found.values())


def status(report: dict, field: str = "count", required_window: Any = 0) -> Any:
    if not report:
        return "unavailable"
    if report.get(field) is None:
        return "pending" if report.get("settles_on") else "unavailable"
    if field == "numerator" and not report.get("denominator"):
        return "unavailable"
    if report.get("window_days", required_window) < required_window:
        return "partial_window"
    return "confirmed"


def meets(value: Any, operator: Any, limit: Any) -> bool | None:
    if value is None:
        return None
    return {
        "<=": value <= limit + 1e-10,
        ">=": value >= limit - 1e-10,
        "<": value < limit,
        ">": value > limit,
    }.get(operator)


def index(rows: list[dict], key: str) -> dict:
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def segment_view(row: dict) -> dict:
    start = row["playbacks_at_start"]
    clicks = row["cta_clicks"]
    return {
        **row,
        "calculated": {
            "duration_ms": row["segment_end_ms"] - row["segment_start_ms"],
            "retention_pct": 100 * row["playbacks_at_end"] / start if start else None,
            "cta_clicks_per_100_playbacks_at_start": 100 * clicks / start
            if clicks is not None and start
            else None,
            "cta_rate_status": "confirmed" if clicks is not None and start else "unavailable",
        },
    }


class EvidenceStore:
    def __init__(self, dataset: str | Path) -> None:
        self.root = Path(dataset).resolve()
        self.tables = {}
        self.fingerprints = {}
        for table in TABLES:
            path = bounded_dataset_file(self.root, self.root / f"{table}.sqlite")
            self.fingerprints[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                self.tables[table] = [dict(x) for x in conn.execute(f'SELECT * FROM "{table}"')]
        self.ads = {x["ad_id"]: x for x in self.tables["ads"]}
        self.scopes = {x["scope_id"]: x for x in self.tables["case_scopes"]}
        self.deliveries = {x["delivery_id"]: x for x in self.tables["delivery_report"]}
        self.case_scopes = index(self.tables["case_scopes"], "case_id")
        self.scope_deliveries = index(self.tables["delivery_report"], "scope_id")
        self.scope_limits = index(self.tables["ad_limits"], "scope_id")
        self.outcomes = index(self.tables["outcome_reports"], "delivery_id")
        self.secondary = index(self.tables["secondary_reports"], "delivery_id")
        self.segments = index(self.tables["video_segment_metrics"], "delivery_id")
        self.tests = index(self.tables["ab_tests"], "comparison_id")
        self.briefs = {}
        for path in (self.root / "campaign_briefs").glob("*.md"):
            path = bounded_dataset_file(self.root, path)
            text = path.read_text(encoding="utf-8")
            campaign = re.search(r"campaign_\d+", text)
            if campaign:
                self.briefs[campaign.group()] = {"source_id": path.name, "text": text}
        self.records = {}
        for table, rows in self.tables.items():
            for row in rows:
                for key in (
                    "ad_id",
                    "scope_id",
                    "delivery_id",
                    "report_id",
                    "limit_id",
                    "segment_report_id",
                ):
                    if key in row and key == next(iter(row)):
                        self.records[row[key]] = row
                        break

    def get_campaign_brief(self, campaign_id: str) -> dict:
        return self.briefs[campaign_id]

    def current_limits(self, scope_id: str, cutoff: Any) -> dict:
        current = {}
        for row in self.scope_limits[scope_id]:
            if max(row["reported_on"], row["effective_on"]) > cutoff:
                continue
            prior = current.get(row["ad_id"])
            if prior is None or (row["effective_on"], row["reported_on"], row["limit_id"]) > (
                prior["effective_on"],
                prior["reported_on"],
                prior["limit_id"],
            ):
                current[row["ad_id"]] = row
        return current

    def delivery_evidence(
        self, delivery_id: str, request: dict, required_window: Any = 0
    ) -> None | dict:
        delivery = self.deliveries[delivery_id]
        cutoff = request["as_of"]
        if delivery["delivery_date"] > cutoff:
            return None
        outcomes = latest(self.outcomes[delivery_id], ("event",), cutoff)
        secondaries = latest(self.secondary[delivery_id], ("metric",), cutoff)
        outcome = next(
            (r for r in outcomes if r["event"] == request["success_event"] and r["stage"] == "outcome"),
            None,
        )
        secondary = next((r for r in secondaries if r["metric"] == request["secondary_metric"]), None)
        ost = status(outcome)
        sst = status(secondary, "numerator", required_window)
        count = outcome["count"] if ost == "confirmed" else None
        rate = (
            100 * secondary["numerator"] / secondary["denominator"]
            if secondary and secondary["numerator"] is not None and secondary["denominator"]
            else None
        )
        cpo = delivery["spend_usd"] / count if count else None
        ad = self.ads[delivery["ad_id"]]
        return {
            "delivery": delivery,
            "ad": ad,
            "outcomes": outcomes,
            "secondary_reports": secondaries,
            "qualifying_report": outcome,
            "guardrail_report": secondary,
            "segments": [
                segment_view(r) for r in self.segments[delivery_id] if r["reported_on"] <= cutoff
            ],
            "calculated": {
                "qualifying_outcomes": count,
                "primary_status": ost,
                "cost_per_outcome": cpo,
                "outcomes_per_usd": count / delivery["spend_usd"]
                if count is not None and delivery["spend_usd"]
                else None,
                "secondary_pct": rate,
                "secondary_status": sst,
                "meets_limit": meets(
                    rate, request["secondary_operator"], float(request["secondary_limit_pct"])
                )
                if sst == "confirmed"
                else None,
            },
        }

    def query_case_evidence(self, request: dict, required_window: Any = 0) -> dict:
        scopes = self.case_scopes[request["case_id"]]
        cutoff = request["as_of"]
        bundles = []
        delivery_ids = set()
        for scope in scopes:
            deliveries = []
            for delivery in self.scope_deliveries[scope["scope_id"]]:
                row = self.delivery_evidence(delivery["delivery_id"], request, required_window)
                if row:
                    deliveries.append(row)
                    delivery_ids.add(delivery["delivery_id"])
            bundles.append(
                {
                    "scope": scope,
                    "current_ad_limits": list(self.current_limits(scope["scope_id"], cutoff).values()),
                    "deliveries": deliveries,
                }
            )
        comparisons = []
        for comparison_id, arms in self.tests.items():
            visible = [a for a in arms if a["reported_on"] <= cutoff]
            if any(a["delivery_id"] in delivery_ids for a in visible):
                comparisons.append(
                    {
                        "comparison_id": comparison_id,
                        "design": visible,
                        "arm_deliveries": [
                            self.delivery_evidence(a["delivery_id"], request, required_window)
                            for a in visible
                        ],
                    }
                )
        # Explicit reference extracts can belong to a peer scope outside the client case.
        references = []
        for did in dict.fromkeys(re.findall(r"\bdelivery_\d+\b", request["question"])):
            if did in self.deliveries and did not in delivery_ids:
                item = self.delivery_evidence(did, request, required_window)
                if item:
                    item["scope"] = self.scopes[item["delivery"]["scope_id"]]
                    references.append(item)
        return {
            "request": request,
            "brief": self.get_campaign_brief(request["campaign_id"]),
            "scopes": bundles,
            "comparisons": comparisons,
            "reference_extracts": references,
        }

    def compact_case(self, bundle: dict) -> Any:
        """A bounded model-facing view; the trace keeps full tool results separately."""
        result = {
            "request": bundle["request"],
            "brief": bundle["brief"],
            "scopes": [],
            "comparisons": [],
            "reference_extracts": bundle["reference_extracts"],
        }
        for item in bundle["scopes"]:
            dlist = []
            for d in item["deliveries"]:
                dlist.append(
                    {
                        **d["delivery"],
                        "creative": d["ad"],
                        "calculated": d["calculated"],
                        "outcomes": d["outcomes"],
                        "secondary_reports": d["secondary_reports"],
                        "segments": d["segments"],
                    }
                )
            result["scopes"].append(
                {
                    "scope": item["scope"],
                    "current_ad_limits": item["current_ad_limits"],
                    "deliveries": dlist,
                }
            )
        for comp in bundle["comparisons"]:
            result["comparisons"].append(
                {"comparison_id": comp["comparison_id"], "design": comp["design"]}
            )
        return result


def read_requests(path: str | Path, root: str | Path | None = None) -> list[dict]:
    if root is not None:
        path = bounded_dataset_file(root, path)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate case IDs in request input")
    if any(not re.fullmatch(r"case_\d+", r["case_id"]) for r in rows):
        raise ValueError("Case IDs must be the published numeric case identifiers, not file paths")
    return rows
