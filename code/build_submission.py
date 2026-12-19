"""Build the three December artifacts, exporting only the selected development session.

The final transcript may wait for the active Codex turn's explicit completion event.
No account configuration, browser state, internal reasoning, or unrelated session is exported.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import argparse
import collections
import csv
import hashlib
import io
import json
import re
import time
import uuid
import zipfile
from pathlib import Path

from agent import code_fingerprint
from evidence import read_requests
from main import HEADER
from security_controls import SECRET_PATTERN, PRIVATE_KEY_PATTERN, read_private_key
from submission_safety import build_code_zip, check_artifact_bytes


ROOT = Path(__file__).resolve().parents[1]


def redact(text: str, key: str | None = None) -> str:
    if key:
        text = text.replace(key, "[REDACTED API KEY]")
    text = SECRET_PATTERN.sub("[REDACTED CREDENTIAL]", text)
    text = re.sub(
        r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z]+ )?PRIVATE KEY-----",
        "[REDACTED PRIVATE KEY]",
        text,
    )
    text = PRIVATE_KEY_PATTERN.sub("[REDACTED PRIVATE KEY]", text)
    text = re.sub(
        r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,63}\b",
        "[REDACTED EMAIL]",
        text,
    )
    text = re.sub(
        r"https?://(?:myaccount|accounts)\.google\.com[^\s\"<>\\]*", "[REDACTED ACCOUNT URL]", text
    )
    text = text.replace(str(ROOT), "[CONTEST WORKSPACE]")
    text = text.replace(str(Path.home()), "[HOME]")
    return text


def sanitize_value(value: Any, key: str | None = None) -> Any:
    if isinstance(value, str):
        return redact(value, key)
    if isinstance(value, list):
        return [sanitize_value(v, key) for v in value]
    if isinstance(value, dict):
        return {
            k: sanitize_value(v, key)
            for k, v in value.items()
            if k
            not in {
                "internal_chat_message_metadata_passthrough",
                "encrypted_content",
                "encrypted_reasoning_content",
            }
        }
    return value


def session_records(path: str | Path) -> Any:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                raise RuntimeError(
                    "Selected session contains an incomplete JSONL record; wait for its writer"
                ) from None
    return records


def latest_turn(records: Iterable[dict]) -> Any:
    starts = [
        r["payload"]["turn_id"]
        for r in records
        if r.get("type") == "event_msg" and r.get("payload", {}).get("type") == "task_started"
    ]
    if not starts:
        raise RuntimeError("No explicit Codex task-start event in selected session")
    return starts[-1]


def turn_finished(records: Iterable[dict], turn_id: str) -> Any:
    return any(
        r.get("type") == "event_msg"
        and r.get("payload", {}).get("type") == "task_complete"
        and r["payload"].get("turn_id") == turn_id
        for r in records
    )


def export_session(records: Iterable[dict], key: str | None = None) -> tuple[Any, Any]:
    """Preserve structured visible records; replace excluded records with explicit markers."""
    browser_calls = {
        r["payload"].get("call_id")
        for r in records
        if r.get("type") == "response_item"
        and (
            r.get("payload", {}).get("namespace") == "mcp__cua_repl"
            or r.get("payload", {}).get("name") == "js"
        )
    }
    private_account_calls = {
        r["payload"].get("call_id")
        for r in records
        if r.get("type") == "response_item"
        and r.get("payload", {}).get("type") in {"function_call", "custom_tool_call"}
        and "get_usage_limits" in str(r["payload"].get("input", r["payload"].get("arguments", "")))
    }
    omissions = collections.Counter()
    export = []
    models = set()
    for r in records:
        t = r.get("type")
        v = r.get("payload", {})
        reason = None
        out = r
        if t == "response_item":
            kind = v.get("type")
            if kind == "reasoning" or (
                kind == "message"
                and (
                    v.get("role") in {"system", "developer"}
                    or v.get("channel") in {"analysis", "summary"}
                )
            ):
                reason = "Protected reasoning or harness instruction omitted"
            elif v.get("call_id") in browser_calls:
                reason = (
                    "Browser interaction omitted to protect personal account state; contest requirements "
                    "retained in source documents"
                )
            elif v.get("call_id") in private_account_calls:
                reason = "Personal account usage, account identifiers and reset-credit details omitted"
            elif kind not in {
                "message",
                "function_call",
                "custom_tool_call",
                "function_call_output",
                "custom_tool_call_output",
            }:
                reason = "Nonvisible harness metadata omitted"
        elif t == "turn_context":
            if v.get("model"):
                models.add(v["model"])
            out = {
                "timestamp": r.get("timestamp"),
                "type": t,
                "payload": {k: v[k] for k in ("turn_id", "model", "timestamp") if k in v},
            }
        elif t == "session_meta":
            out = {
                "timestamp": r.get("timestamp"),
                "type": t,
                "payload": {
                    k: v[k]
                    for k in ("id", "timestamp", "cwd", "originator", "cli_version", "source")
                    if k in v
                },
            }
        elif t == "event_msg" and v.get("type") in {"task_started", "task_complete"}:
            out = {
                "timestamp": r.get("timestamp"),
                "type": t,
                "payload": {
                    k: v[k]
                    for k in (
                        "type",
                        "turn_id",
                        "root_turn_id",
                        "started_at",
                        "completed_at",
                        "last_agent_message",
                    )
                    if k in v
                },
            }
        else:
            reason = "Duplicate event, compacted internal context, or private surface metadata omitted"
        if reason:
            omissions[reason] += 1
            out = {
                "timestamp": r.get("timestamp"),
                "type": "export_omission",
                "payload": {"original_type": t, "reason": reason},
            }
        export.append(sanitize_value(out, key))
    raw = (
        "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in export) + "\n"
    ).encode()
    check_artifact_bytes(raw, key.encode() if key else None)
    manifest = {
        "format": "sanitized structured Codex JSONL",
        "records": len(export),
        "models": sorted(models),
        "omissions": dict(omissions),
        "redactions": [
            "credential patterns and actual configured key",
            "personal email addresses",
            "Google account URLs",
            "home/workspace prefixes",
        ],
        "source_sha256": hashlib.sha256(
            ("\n".join(json.dumps(r, sort_keys=True) for r in records)).encode()
        ).hexdigest(),
    }
    return raw, manifest


def atomic_zip(path: str | Path, members: Any, key: str | None = None) -> None:
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, raw in members:
            check_artifact_bytes(raw, key.encode() if key else None)
            archive.writestr(name, raw)
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip():
            raise RuntimeError("ZIP integrity failure")
    temp.replace(path)


def build_transcript(session: Any, destination: Any, key: str | None = None, wait: bool = False) -> Any:
    records = session_records(session)
    turn_id = latest_turn(records)
    if wait:
        print(
            "Waiting for the selected active development turn to finish before transcript export.",
            flush=True,
        )
        while not turn_finished(records, turn_id):
            time.sleep(5)
            try:
                records = session_records(session)
            except RuntimeError:
                continue
        time.sleep(2)
        records = session_records(session)
    if not turn_finished(records, turn_id):
        raise RuntimeError("Finish the selected development turn before exporting its transcript")
    finish = max(
        i
        for i, r in enumerate(records)
        if r.get("type") == "event_msg"
        and r.get("payload", {}).get("type") == "task_complete"
        and r["payload"].get("turn_id") == turn_id
    )
    records = records[: finish + 1]
    raw, manifest = export_session(records, key)
    manifest.update({"completed_turn_id": turn_id, "development_turn_complete": True})
    note = (
        "\n\nExport note: structured visible messages and tool records are preserved in the selected Codex "
        "session export. Browser records, protected internal reasoning, system/developer instructions, "
        "duplicate events and private surface metadata are explicitly omitted. Personal email/account "
        "URLs, local home/workspace prefixes and credential patterns are redacted. The export was taken "
        "after the selected development turn emitted its completion event. Exact runtime model metadata is "
        "included in export_manifest.json.\n"
    )
    log = (redact((ROOT / "log.txt").read_text(), key) + note).encode()
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("agent-trace/codex/" + Path(session).name, raw)
        archive.writestr(
            "agent-trace/codex/export_manifest.json", json.dumps(manifest, indent=2).encode()
        )
    inner_raw = inner.getvalue()
    with zipfile.ZipFile(io.BytesIO(inner_raw)) as archive:
        if archive.testzip():
            raise RuntimeError("Inner transcript archive failed integrity verification")
        for name in archive.namelist():
            check_artifact_bytes(archive.read(name), key.encode() if key else None)
    atomic_zip(
        destination / "chat_transcript.zip", [("log.txt", log), ("agent-trace.zip", inner_raw)], key
    )
    return manifest


def validate_run() -> list:
    requests = read_requests(ROOT / "dataset/marketing_requests.csv", root=ROOT / "dataset")
    with (ROOT / "output.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADER:
            raise RuntimeError("Output header mismatch")
        rows = list(reader)
    if len(rows) != len(requests) or {r["case_id"] for r in rows} != {r["case_id"] for r in requests}:
        raise RuntimeError("Final output coverage mismatch")
    version = code_fingerprint()
    for row in rows:
        trace = json.loads((ROOT / "code/traces/scored" / (row["case_id"] + ".json")).read_text())
        if trace.get("code_version") != version:
            raise RuntimeError("A scored trace uses an older source version; rerun the agent")
        parsed = {
            k: json.loads(v) if k.endswith("_json") else float(v) if k == "unallocated_budget_usd" else v
            for k, v in row.items()
        }
        if trace["output"] != parsed:
            raise RuntimeError("Generated CSV differs from its agent trace")
    verdicts = json.loads((ROOT / "code/evaluation/verdicts.json").read_text())
    if (
        {v["case_id"] for v in verdicts} != {r["case_id"] for r in rows}
        or len(verdicts) != len(rows)
        or any(v["errors"] for v in verdicts)
    ):
        raise RuntimeError("Full evaluation is incomplete or has source verification errors")
    for name in ("evaluation.md", "usage_report.md"):
        if not (ROOT / "code/evaluation" / name).is_file():
            raise RuntimeError("Missing required evaluation report")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--trace-session", type=Path)
    parser.add_argument("--wait-for-turn", action="store_true")
    parser.add_argument("--transcript-only", action="store_true")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    key_path = ROOT / "work/.env"
    key = read_private_key(key_path) if key_path.exists() else None
    report_path = args.destination / "submission_check.json"
    report = json.loads(report_path.read_text()) if args.transcript_only and report_path.exists() else {}
    if not args.transcript_only:
        rows = validate_run()
        temp = args.destination / ("code." + uuid.uuid4().hex + ".zip")
        report["code"] = build_code_zip(ROOT / "code", temp, key.encode() if key else None)
        temp.replace(args.destination / "code.zip")
        raw = (ROOT / "output.csv").read_bytes()
        check_artifact_bytes(raw, key.encode() if key else None)
        (args.destination / "output.csv").write_bytes(raw)
        report["cases"] = len(rows)
        report["output_sha256"] = hashlib.sha256(raw).hexdigest()
        verdicts = json.loads((ROOT / "code/evaluation/verdicts.json").read_text())
        report["local_verdicts"] = dict(collections.Counter(v["verdict"] for v in verdicts))
        report["flagged_by_semantic_reviewer"] = [
            v["case_id"] for v in verdicts if v["verdict"] == "FAIL"
        ]
    if args.trace_session:
        report["transcript"] = build_transcript(
            args.trace_session, args.destination, key, args.wait_for_turn
        )
    for path in args.destination.glob("*.zip"):
        with zipfile.ZipFile(path) as archive:
            if archive.testzip():
                raise RuntimeError("Final archive integrity failure")
    report["files"] = {
        p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in args.destination.iterdir()
        if p.name in {"code.zip", "output.csv", "chat_transcript.zip"}
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
