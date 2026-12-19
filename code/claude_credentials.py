"""Read one contest credential without sourcing shell commands or loading the environment."""

from __future__ import annotations

from typing import Any

import os
from pathlib import Path
import re
import stat

from security_controls import PolicyViolation


def normalize_key(value: Any) -> Any:
    value = value.strip()
    if value.startswith("export "):
        value = value[7:].lstrip()
    if value.startswith("ANTHROPIC_API_KEY="):
        value = value.partition("=")[2].strip()
    if len(value) >= 2 and (value[0], value[-1]) in {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")}:
        value = value[1:-1].strip()
    if not value:
        raise PolicyViolation("The Claude key field is empty.")
    if any(marker in value for marker in ("...", "…", "•", "*")):
        raise PolicyViolation(
            "This looks like a masked key. Use the full secret from the creation dialog."
        )
    if value.startswith(("sk-ant-admin", "sk-ant-oat")):
        raise PolicyViolation("Use a developer API key from the Claude Console API keys page.")
    if not re.fullmatch(r"sk-ant-[A-Za-z0-9_.=+/~-]{16,2048}", value, flags=re.ASCII):
        raise PolicyViolation(
            "The entry is not a single Claude secret. Copy the full value from Developer API keys."
        )
    return value


def read_key(path: str | Path) -> Any:
    path = Path(path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), encoding="utf-8-sig") as handle:
        info = os.fstat(handle.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
        ):
            raise PolicyViolation("Expected an owner-only Claude credential file.")
        if info.st_size > 8192:
            raise PolicyViolation("The credential file exceeds the expected size.")
        text = handle.read()
    if path.name == ".env":
        values = [
            line.strip()
            for line in text.splitlines()
            if re.match(r"^(?:export\s+)?ANTHROPIC_API_KEY=", line.strip())
        ]
        if len(values) != 1:
            raise PolicyViolation(
                "Include exactly one ANTHROPIC_API_KEY= line in the contest .env file."
            )
        text = values[0]
    return normalize_key(text)


def contest_key(directory: Path) -> str:
    return read_key(directory / ".env")


def save_contest_key(directory: Path, name: str, value: Any) -> None:
    import tempfile

    if name not in {"ANTHROPIC_API_KEY", "GROQ_API_KEY"} or any(c.isspace() for c in value):
        raise PolicyViolation("Invalid credential entry")
    path = directory / ".env"
    existing = ""
    if path.exists():
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW)) as handle:
            info = os.fstat(handle.fileno())
            if (
                info.st_mode & 0o077
                or info.st_nlink != 1
                or info.st_uid != os.getuid()
                or not stat.S_ISREG(info.st_mode)
            ):
                raise PolicyViolation("Expected an owner-only regular credential file")
            existing = handle.read()
    lines = [
        line
        for line in existing.splitlines()
        if not re.match(r"^(?:export\s+)?" + name + "=", line.strip())
    ]
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as dest:
        dest.write("\n".join([*lines, name + "=" + value]) + "\n")
    os.replace(dest.name, path)
