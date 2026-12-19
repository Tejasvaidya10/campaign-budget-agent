"""Explicit network/credential boundaries. Model responses never receive local capabilities."""

from __future__ import annotations

from typing import Any

import json
import os
import re
import ssl
import stat
import urllib.parse
import urllib.request
from pathlib import Path


class PolicyViolation(ValueError):
    pass


GROQ_BASE = "https://api.groq.com/openai/v1"
ALLOWED_MODEL = "openai/gpt-oss-120b"
ALLOWED_PAYLOAD_KEYS = {
    "model",
    "messages",
    "temperature",
    "max_completion_tokens",
    "response_format",
    "reasoning_effort",
}
ALLOWED_CATEGORIES = {
    "semantic_planner",
    "assignment_audit",
    "approval_verification",
    "test_design_recovery",
    "independent_evaluator",
    "connection_benchmark",
}
SECRET_PATTERN = re.compile(
    r"\b(?:sk-ant-[A-Za-z0-9_.=+/~-]{16,}|gsk_[A-Za-z0-9_-]{20,}|sk-proj-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})\b"
)
PRIVATE_KEY_PATTERN = re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")


def groq_endpoint(endpoint: str | None) -> Any:
    value = endpoint.rstrip("/")
    if value != GROQ_BASE:
        raise PolicyViolation(
            "Hosted endpoint must be the official Groq HTTPS API; alternate destinations are blocked"
        )
    return value


def local_endpoint(endpoint: str | None) -> str:
    value = endpoint.rstrip("/")
    if not value.startswith(("http://", "https://")):
        value = "http://" + value
    parsed = urllib.parse.urlsplit(value)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username
        or parsed.password
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise PolicyViolation("Local inference is restricted to a loopback HTTP endpoint")
    if parsed.port not in {11434, 11435}:
        raise PolicyViolation("Local inference is restricted to the configured Ollama ports")
    host = "[::1]" if parsed.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:{parsed.port}"


class NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: Any, msg: Any, headers: Any, newurl: Any
    ) -> None:
        # Never forward Authorization to a redirected host or turn a POST into an unexpected GET.
        return None


def secure_opener() -> urllib.request.OpenerDirector:
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), NoRedirects(), urllib.request.HTTPSHandler(context=context)
    )


def read_private_key(path: str | Path) -> str | None:
    path = Path(path)
    if path.is_symlink():
        raise PolicyViolation("Credential symlinks are not allowed")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077
        ):
            raise PolicyViolation("Credential must be an owner-only regular file")
        if info.st_nlink != 1:
            raise PolicyViolation("Credential hard links are not allowed")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = None
            value = handle.read(8193).strip()
            if len(value) > 8192:
                raise PolicyViolation("Credential file exceeds the size limit")
            if path.name == ".env":
                entries = [
                    line.split("=", 1)[1].strip()
                    for line in value.splitlines()
                    if line.startswith("GROQ_API_KEY=")
                ]
                if not entries:
                    return None
                if len(entries) != 1:
                    raise PolicyViolation("Duplicate Groq credential")
                value = entries[0]
        if not value.startswith("gsk_") or len(value) < 20 or any(c.isspace() for c in value):
            raise PolicyViolation("Invalid local Groq credential format")
        return value
    finally:
        if fd is not None:
            os.close(fd)


def bounded_dataset_file(root: str | Path | None, path: str | Path) -> Path:
    root = Path(root).resolve()
    path = Path(path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise PolicyViolation("Dataset files may not resolve outside the supplied dataset directory")
    return path


def validate_hosted_payload(payload: dict, credential: Any, category: str) -> bytes:
    if set(payload) - ALLOWED_PAYLOAD_KEYS or payload.get("model") != ALLOWED_MODEL:
        raise PolicyViolation("Unsupported hosted capabilities or model")
    if category not in ALLOWED_CATEGORIES:
        raise PolicyViolation("Unapproved hosted request category")
    messages = payload.get("messages", [])
    if len(messages) != 2 or [m.get("role") for m in messages] != ["system", "user"]:
        raise PolicyViolation("Only the explicit application prompt and selected case data may be sent")
    if any(set(m) != {"role", "content"} or not isinstance(m["content"], str) for m in messages):
        raise PolicyViolation("Attachments, images and tool access are not allowed in hosted requests")
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    if len(raw) > 150000:
        raise PolicyViolation("Hosted payload exceeds the permitted size")
    if credential and credential.encode() in raw:
        raise PolicyViolation("Refused to send a credential in model content")
    if SECRET_PATTERN.search(raw.decode()):
        raise PolicyViolation("Refused to send credential-like text in model content")
    if any(
        marker in raw
        for marker in (b"/Users/", b"/home/", b".codex/auth.json", b".ssh/id_", b"BEGIN PRIVATE KEY")
    ):
        raise PolicyViolation("Refused to send private-machine paths or credential material")
    return raw


def validate_result_for_storage(result: Any, credential: Any = None) -> None:
    raw = json.dumps(result, ensure_ascii=False).encode()
    if (credential and credential.encode() in raw) or SECRET_PATTERN.search(raw.decode()):
        raise PolicyViolation("Refused to store a response containing credential material")


def private_json_write(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
    os.replace(temp, path)
