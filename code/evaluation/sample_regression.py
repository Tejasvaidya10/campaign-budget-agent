"""Run worked requests through the public agent CLI, then compare published expectations."""

from __future__ import annotations

from typing import Any

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def read_rows(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        result = {}
        for row in csv.DictReader(handle):
            case = row["case_id"]
            if case in result:
                raise ValueError(f"Duplicate sample {case}")
            result[case] = {k: json.loads(v) if k.endswith("_json") else v for k, v in row.items()}
    return result


def signals(row: dict) -> dict:
    def pair(item: Any) -> Any:
        return item["ad_variant_id"] + "/" + item["scope"]["scope_id"]

    return {
        "allocations": sorted(
            (pair(x), str(Decimal(str(x["allocation_usd"])).normalize()))
            for x in row["allocations_json"]
        ),
        "unallocated": str(Decimal(row["unallocated_budget_usd"]).normalize()),
        **{
            key + "_status": {pair(m): m[key]["status"] for m in row["decision_metrics_json"]}
            for key in ("primary", "secondary")
        },
        "has_creatives": bool(row["creative_recommendations_json"]),
        "has_comparisons": bool(row["comparisons_json"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--provider", default="claude")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    output = args.run_dir / "sample.csv"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "code/main.py"),
            "--provider",
            args.provider,
            "--dataset",
            str(args.dataset),
            "--requests",
            str(args.dataset / "sample_marketing_requests.csv"),
            "--output",
            str(output),
            "--run-dir",
            str(args.run_dir / "traces"),
            "--workers",
            str(args.workers),
        ],
        check=True,
    )
    expected, actual = read_rows(args.dataset / "sample_output.csv"), read_rows(output)
    if expected.keys() != actual.keys():
        raise ValueError("Sample case coverage differs")
    diffs = {}
    for case in expected:
        target, result = signals(expected[case]), signals(actual[case])
        diffs[case] = {
            k: {"expected": v, "actual": result[k]} for k, v in target.items() if v != result[k]
        }
    signal_count = len(signals(next(iter(actual.values()))))
    score = {
        "cases": len(actual),
        "exact_cases": sum(not x for x in diffs.values()),
        "signals_matched": signal_count * len(actual) - sum(map(len, diffs.values())),
        "signals_total": signal_count * len(actual),
        "per_case_diffs": diffs,
    }
    (args.run_dir / "sample_regression.json").write_text(json.dumps(score, indent=2) + "\n")
    summary = (
        f"{score['exact_cases']}"
        "/"
        f"{len(actual)}"
        " exact cases and "
        f"{score['signals_matched']}"
        "/"
        f"{score['signals_total']}"
        " matching signals."
    )
    if args.report:
        marker = "\n## Worked sample regression\n"
        prior = args.report.read_text() if args.report.exists() else ""
        args.report.write_text(
            prior.partition(marker)[0]
            + marker
            + "\n"
            + summary
            + "\n\n"
            + "\n".join(f"- {c} differs on {', '.join(d)}." for c, d in diffs.items() if d)
            + "\n"
        )
    print(summary)


if __name__ == "__main__":
    main()
