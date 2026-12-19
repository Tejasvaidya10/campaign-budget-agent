"""Generate output.csv through the agent API; never patch output records by hand."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import argparse
import csv
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import CampaignAgent
from evidence import EvidenceStore, read_requests
from runtime import LocalModel, HostedTextModel, RoutedModel


HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, records: Iterable[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    k: json.dumps(record[k], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    if k.endswith("_json")
                    else record[k]
                    for k in HEADER
                }
            )
    temporary.replace(path)


def run_requests(
    requests: list,
    agent_factory: Any,
    run_dir: str | Path | None,
    *,
    workers: int = 1,
    fresh: bool = False,
    progress: Callable[..., None] | None = None,
) -> Any:
    """Isolate model state per worker, checkpoint immediately, and preserve CSV request order."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    state = threading.local()

    def one(index: int, request: dict) -> tuple[Any, Any] | tuple[Any, dict]:
        if not hasattr(state, "agent"):
            state.agent = agent_factory()
        agent = state.agent
        path = run_dir / (request["case_id"] + ".json")
        if path.exists() and not fresh:
            trace = json.loads(path.read_text())
            if trace["request"] != request:
                raise RuntimeError("Resume request mismatch; use a fresh run directory")
            if trace.get("code_version") == agent.code_version:
                return index, trace["output"]
        from claude_model import ACTIVE_CASE

        token = ACTIVE_CASE.set(request["case_id"])
        try:
            record, trace = agent.run(request)
        finally:
            ACTIVE_CASE.reset(token)
        trace["worker_thread"] = threading.current_thread().name
        atomic_json(path, trace)
        return index, record

    records = [None] * len(requests)
    completed = 0

    def accept(result: Any) -> None:
        nonlocal completed
        index, record = result
        records[index] = record
        completed += 1
        if progress:
            progress(requests[index], record, completed, len(requests))

    if workers == 1:
        for i, request in enumerate(requests):
            accept(one(i, request))
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="contest") as pool:
            futures = [pool.submit(one, i, request) for i, request in enumerate(requests)]
            try:
                for future in as_completed(futures):
                    accept(future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    return records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    p.add_argument("--requests", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "output.csv")
    p.add_argument("--run-dir", type=Path, default=Path(__file__).parent / "traces" / "scored")
    p.add_argument("--cases", nargs="*")
    p.add_argument("--limit", type=int)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--model", default=None)
    p.add_argument("--provider", choices=("local", "groq", "hybrid", "claude"), default="local")
    p.add_argument("--hosted-token-budget", type=int, default=180000)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if not 1 <= args.workers <= 16:
        raise SystemExit("Choose 1 to 16 bounded workers")
    requests = read_requests(args.requests or args.dataset / "marketing_requests.csv", root=args.dataset)
    if args.cases:
        requests = [r for r in requests if r["case_id"] in args.cases]
    if args.limit:
        requests = requests[: args.limit]
    if not requests:
        raise SystemExit("No requests selected")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    store = EvidenceStore(args.dataset)

    def make_agent() -> Any:
        local = LocalModel(model=args.model)
        model = local
        if args.provider in ("groq", "hybrid", "claude"):
            hosted = HostedTextModel(token_budget=args.hosted_token_budget)
            model = RoutedModel(local, hosted) if args.provider != "groq" else hosted
        vision = LocalModel(model=args.model)
        if args.provider == "claude":
            from claude_model import ClaudeRouter

            model = ClaudeRouter(model)
            vision = ClaudeRouter(vision)
        agent = CampaignAgent(store, model, ROOT / "work", vision_model=vision)
        if args.provider == "claude":
            from agent_loop import CampaignLoop

            return CampaignLoop(agent)
        return agent

    def report(request: dict, record: dict, completed: int, total: Any) -> None:
        print(
            json.dumps(
                {
                    "case_id": request["case_id"],
                    "completed": completed,
                    "total": total,
                    "allocations": record["allocations_json"],
                    "unallocated": record["unallocated_budget_usd"],
                }
            ),
            flush=True,
        )

    records = run_requests(
        requests, make_agent, args.run_dir, workers=args.workers, fresh=args.fresh, progress=report
    )
    write_csv(args.output, records)
    agent = make_agent()
    manifest = {
        "cases": [r["case_id"] for r in requests],
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "code_version": agent.code_version,
        "dataset_fingerprints": store.fingerprints,
        "model": agent.model.model,
        "workers": args.workers,
        "output_path": str(args.output.resolve()),
        "trace_dir": str(args.run_dir.resolve()),
    }
    atomic_json(args.run_dir / "manifest.json", manifest)
    print(f"Wrote {len(records)} records to {args.output}", flush=True)


if __name__ == "__main__":
    main()
