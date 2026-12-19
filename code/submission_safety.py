"""Whitelist packaging and fail closed if secrets or private paths enter an archive."""

from __future__ import annotations

from typing import Any

import json
import re
import zipfile
from pathlib import Path, PurePosixPath

from security_controls import SECRET_PATTERN, PRIVATE_KEY_PATTERN, PolicyViolation


EXCLUDED_PARTS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "work",
    "dataset",
    "agent-trace",
}
EXCLUDED_NAMES = {
    "auth.json",
    "config.toml",
    "groq.key",
    "groq_usage_ledger.json",
    "groq_egress_log.jsonl",
}
ROOT_SOURCE = {
    "booking_options.py",
    "creative_gate.py",
    "option_extraction.py",
    "agent_loop.py",
    "loop_tools.py",
    "tool_transport.py",
    "call_recording.py",
    "pixel_review.py",
    "decision_checks.py",
    "claude_model.py",
    "claude_credentials.py",
    "agent.py",
    "audits.py",
    "contracts.py",
    "evidence.py",
    "main.py",
    "media.py",
    "planning.py",
    "runtime.py",
    "security_controls.py",
    "submission_safety.py",
    "build_submission.py",
    "replay.py",
    "configure_groq.py",
    "ocr.swift",
    "README.md",
    "requirements.txt",
}


def allowed_code_file(relative: str | PurePosixPath) -> bool:
    relative = PurePosixPath(relative)
    if relative.is_absolute() or ".." in relative.parts:
        return False
    if any(part in EXCLUDED_PARTS or part.startswith(".env") for part in relative.parts):
        return False
    if relative.name in EXCLUDED_NAMES or relative.suffix in {
        ".key",
        ".pem",
        ".p12",
        ".pfx",
        ".zip",
        ".pyc",
        ".lock",
    }:
        return False
    if len(relative.parts) == 1 and relative.name in ROOT_SOURCE:
        return True
    if relative.parts[:1] == ("prompts",) and relative.suffix == ".txt":
        return True
    if (
        relative.parts[:1] == ("tests",)
        and relative.suffix == ".py"
        and relative.name.startswith("test_")
    ):
        return True
    if relative.parts[:1] == ("evaluation",) and relative.name in {
        "main.py",
        "routing_stats.py",
        "ranking.py",
        "verdict_cache.py",
        "verifier.py",
        "sample_regression.py",
        "sample_regression.json",
        "evaluation.md",
        "usage_report.md",
    }:
        return True
    if (
        relative.parts[:2] == ("traces", "scored")
        and relative.suffix == ".json"
        and (relative.name == "manifest.json" or re.fullmatch(r"case_\d+\.json", relative.name))
    ):
        return True
    if relative.parts[:1] == ("evaluation",) and relative.name == "verdicts.json":
        return True
    return False


def check_artifact_bytes(raw: bytes, private_key: bytes | None = None) -> None:
    if private_key and private_key in raw:
        raise PolicyViolation("Actual API key detected in a submission artifact")
    text = raw.decode("utf-8", errors="replace")
    if SECRET_PATTERN.search(text) or PRIVATE_KEY_PATTERN.search(text):
        raise PolicyViolation("Credential-like material detected in a submission artifact")


def collect_code_files(
    code_root: str | Path, private_key: bytes | None = None
) -> list[tuple[str, bytes]]:
    code_root = Path(code_root).resolve()
    selected = []
    for path in sorted(code_root.rglob("*")):
        if path.is_symlink():
            raise PolicyViolation("Submission symlinks are not allowed")
        if not path.is_file():
            continue
        relative = path.relative_to(code_root).as_posix()
        if not allowed_code_file(relative):
            continue
        raw = path.read_bytes()
        check_artifact_bytes(raw, private_key)
        if relative == "traces/scored/manifest.json":
            manifest = json.loads(raw)
            manifest["output_path"] = "output.csv"
            manifest["trace_dir"] = "code/traces/scored"
            raw = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
        selected.append((relative, raw))
    return selected


def build_code_zip(
    code_root: str | Path, destination: str | Path, private_key: bytes | None = None
) -> dict:
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Use a fresh archive path; do not append to an old submission")
    members = collect_code_files(code_root, private_key)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative, raw in members:
            archive.writestr(relative, raw)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise PolicyViolation("Archive failed integrity verification")
        for member in archive.infolist():
            if not allowed_code_file(member.filename):
                raise PolicyViolation("Unexpected archive member")
            check_artifact_bytes(archive.read(member), private_key)
    return {"members": len(members), "size_bytes": destination.stat().st_size, "secret_scan": "PASS"}
