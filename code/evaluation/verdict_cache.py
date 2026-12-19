"""Semantic verdict lookups tied to exact CSV row bytes and source fingerprints."""

from __future__ import annotations

from typing import Any

import csv
import hashlib
import json
from pathlib import Path


def row_hashes(path: Path) -> dict:
    with path.open("rb") as handle:

        class Lines:
            def __iter__(self) -> Any:
                return self

            def __next__(self) -> Any:
                line = next(handle)
                self.raw.extend(line)
                return line.decode("utf-8")

        lines = Lines()
        lines.raw = bytearray()
        reader = csv.reader(lines)
        header = next(reader)
        position = header.index("case_id")
        result = {}
        while True:
            lines.raw.clear()
            row = next(reader, None)
            if row is None:
                break
            result[row[position]] = hashlib.sha256(lines.raw).hexdigest()
        return result


def index_verdicts(path: Path, records: list, evidence: dict) -> dict:
    hashes = row_hashes(path)
    return {
        "evidence": evidence,
        "verdicts": {
            hashes[r["case_id"]]: r["review_stages"]
            for r in records
            if r.get("review_stages") and r["case_id"] in hashes
        },
    }


def compact_evidence(raw: dict, visuals: dict, record: dict) -> dict:
    cited = {r["source_id"] for r in record["evidence_refs_json"]}
    result = {}

    def add(row: dict, key: str, fields: Any = None) -> None:
        if row and row.get(key) in cited:
            result[row[key]] = {k: row[k] for k in fields if k in row} if fields else row

    add(raw["brief"], "source_id")
    for group in raw["scopes"]:
        add(group["scope"], "scope_id")
        for limit in group["current_ad_limits"]:
            add(limit, "limit_id")
    deliveries = [d for s in raw["scopes"] for d in s["deliveries"]] + list(raw["reference_extracts"])
    for d in deliveries:
        add(d["delivery"], "delivery_id")
        add(d["ad"], "ad_id", ("ad_id", "ad_copy", "cta", "ad_source"))
        aid = d["ad"]["ad_id"]
        if aid in cited and aid in visuals:
            report = visuals[aid]
            item = result[aid]
            item["visual_summary"] = report.get("summary")
            item["booked_observations"] = [
                {"window": w.get("sources"), "description": w["inspection"].get("summary")}
                for w in report.get("played_window_inspections", [])
            ]
            if report.get("approved_crop_inspection"):
                item["approved_crop_summary"] = report["approved_crop_inspection"].get("summary")
        for row in d["outcomes"] + d["secondary_reports"]:
            add(row, "report_id")
        for row in d.get("segments", []):
            add(row, "segment_report_id")
    for comp in raw["comparisons"]:
        add(comp, "comparison_id", ("comparison_id", "design"))
    return result
