"""Interactive local-only secret entry. The key is never echoed or put in a command."""

from __future__ import annotations

import getpass
import os
import sys
import warnings
from pathlib import Path


def main() -> None:
    if not sys.stdin.isatty():
        raise SystemExit("Run this script in your own terminal so the key can be entered privately.")
    path = Path(__file__).resolve().parents[1] / "work" / ".env"
    print("Paste your Groq API key at the hidden prompt, then press Enter.")
    print(
        "The key is stored privately and sent only to Groq's HTTPS API for authentication, never in model prompts."
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        key = getpass.getpass("Groq API key (hidden): ").strip()
    if not key.startswith("gsk_") or any(ch.isspace() for ch in key) or len(key) < 20:
        raise SystemExit("That does not look like a Groq key. Nothing was saved.")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    from claude_credentials import save_contest_key

    save_contest_key(path.parent, "GROQ_API_KEY", key)
    print("Groq key configured locally. Return to Codex and say: configured")


if __name__ == "__main__":
    main()
