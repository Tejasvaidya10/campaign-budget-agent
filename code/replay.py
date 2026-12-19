"""Rerun the agent with its recorded model/tool observations and the original contest inputs."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import tempfile

from agent import CampaignAgent, code_fingerprint
from evidence import EvidenceStore, read_requests
from main import write_csv


class RecordedModel:
    def __init__(self, trace: dict) -> None:
        self.usage = []
        self.calls = defaultdict(deque)

        def remember(category: str, call: Any, answer: Any, usage: Any = None) -> None:
            self.calls[(category, call["system"], call["user"])].append((answer, usage or {}))

        if trace["model_input"] is not None:
            remember("semantic_planner", trace["model_input"], trace["raw_model_review"])
        for call in trace["assignment_reviews"]:
            remember("assignment_audit", call["model_input"], call["raw_model_result"], call["usage"])
        for call in trace["approval_reviews"]:
            remember(
                "approval_verification",
                call["model_input"],
                call.get("raw_model_result", call["result"]),
                call["usage"],
            )
        for check in trace.get("pixel_reviews", []):
            for frame in check["frames"]:
                remember("creative_vision", frame, frame["answer"], frame["usage"])
        for call in trace["supplemental_model_calls"]:
            remember(
                call.get("category", "test_design_recovery"), call, call["response"], call.get("usage")
            )

    def json(self, system: str, prompt: str, *, category: str, **options: Any) -> tuple[dict, dict]:
        answers = self.calls.get((category, system, prompt))
        if not answers:
            raise ValueError(f"No recorded response for the exact {category} input")
        answer, original = answers.popleft()
        usage = {"category": category, "provider": "recorded observation", **original, "cache_hit": True}
        self.usage.append(usage)
        return answer, usage


class ReplayAgent(CampaignAgent):
    def retrieve_creatives(self, bundle: dict) -> dict:
        for aid, report in self.observations.items():
            path = self.store.ads[aid]["media_path"]
            if path != report["media_path"] or self.inspector.fingerprint(path) != report["sha256"]:
                raise ValueError(f"Creative asset changed for {aid}")
        return self.observations


def recorded_pixel_model(records: Iterable[dict]) -> Any:
    from call_recording import PlaybackModel, call_key

    class RecordedPixels(PlaybackModel):
        def json(self, system: str, prompt: str, **options: Any) -> tuple[dict, dict]:
            if options.get("category") == "creative_vision":
                payload = json.loads(prompt) if prompt.startswith("{") else {}
                if "local_ocr" in payload:
                    payload.pop("local_ocr")
                    for row in records:
                        if row["system"] != system or not row["user"].startswith("{"):
                            continue
                        target = json.loads(row["user"])
                        if "local_ocr" not in target:
                            continue
                        target.pop("local_ocr")
                        key = call_key(system, row["user"], options)
                        if target == payload and key == row["key"] and self.answers[key]:
                            return super().json(system, row["user"], **options)
                    raise ValueError(
                        "No exact recorded OCR observation for this creative and rendered pixels"
                    )
            return super().json(system, prompt, **options)

    return RecordedPixels(records)


def reproduce(
    store: Any, requests: list, traces: Path, work: Path, *, migrate: bool = False
) -> Iterator[dict | tuple[dict, dict]]:
    version = code_fingerprint()
    for request in requests:
        case_id = request["case_id"]
        trace = json.loads((traces / (case_id + ".json")).read_text(encoding="utf-8"))
        if trace["request"] != request or trace["dataset_fingerprints"] != store.fingerprints:
            raise ValueError(f"Source inputs changed for {case_id}")
        if not migrate and trace["code_version"] != version:
            raise ValueError(f"Agent code changed for {case_id}")
        from agent_loop import CampaignLoop

        loop = trace.get("loop_turns")
        model = recorded_pixel_model(trace["nested_inference"]) if loop else RecordedModel(trace)
        agent = ReplayAgent(store, model, work, creative_index=work / "unused-index.json")
        agent.observations = next(
            call["result"] for call in trace["tool_calls"] if call["name"] == "inspect_creatives"
        )
        if loop:
            agent.inspector.local_ocr = lambda _image: {"lines": []}
            agent.observations.update(trace.get("loop_visuals") or {})
            focused = {}
            for event in loop:
                for call in event["tools"]:
                    args = call["arguments"]
                    if call["name"] == "inspect_creatives" and "window_ms" in args and not call["error"]:
                        asset = store.ads[args["ad_id"]]["media_path"]
                        start, end = args["window_ms"]
                        result = call["result"]
                        if result.get("sha256") != agent.inspector.fingerprint(asset):
                            raise ValueError("Original focused inspection asset changed")
                        focused[asset, (start, (start + end) // 2)] = result

            def recorded_inspection(
                media_path: str | Path | None, *, focus_ms: Sequence[int], focus_only: bool
            ) -> Any:
                if not focus_only or (media_path, tuple(focus_ms)) not in focused:
                    raise ValueError("Unrecorded targeted inspection")
                return focused[media_path, tuple(focus_ms)]

            agent.inspector.inspect = recorded_inspection
            output, recomputed = CampaignLoop(agent, recorded=loop).run(request)
        else:
            output, recomputed = agent.run(request)
        if not loop and any(model.calls.values()):
            raise ValueError(f"Unused recorded model responses for {case_id}")
        if migrate:
            if loop:
                recomputed["nested_inference"] = trace["nested_inference"]
                recomputed["usage"] = trace["usage"]
                recomputed["upstream_vision_usage"] = trace["upstream_vision_usage"]
            yield output, recomputed
        else:
            yield output


def main() -> None:
    code = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=code.parent / "dataset")
    parser.add_argument("--traces", type=Path, default=code / "traces" / "scored")
    parser.add_argument("--output", type=Path, default=code.parent / "output.csv")
    args = parser.parse_args()
    store = EvidenceStore(args.dataset)
    requests = read_requests(args.dataset / "marketing_requests.csv", root=args.dataset)
    manifest = json.loads((args.traces / "manifest.json").read_text())
    if manifest["cases"] != [r["case_id"] for r in requests]:
        raise ValueError("Request order or coverage differs from the scored run")
    with tempfile.TemporaryDirectory(prefix="contest-replay-") as directory:
        work = Path(directory)
        candidate = work / "reproduced.csv"
        write_csv(candidate, reproduce(store, requests, args.traces, work))
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != manifest["output_sha256"]:
            raise ValueError("Recomputed CSV differs from the scored run")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as saved:
            saved.write(candidate.read_bytes())
        Path(saved.name).replace(args.output)
    print(f"Recomputed {len(requests)} rows from the dataset and recorded observations.")


if __name__ == "__main__":
    main()
