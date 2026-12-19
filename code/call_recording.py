"""Bind nested inference to exact prompts and pixel hashes, including discarded drafts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import copy
import hashlib
import json
from pathlib import Path


def call_key(system: str, prompt: str, options: Any) -> Any:
    descriptor = {k: v for k, v in options.items() if k != "images"}
    descriptor["image_sha256"] = [
        hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in options.get("images", ())
    ]
    return hashlib.sha256(
        json.dumps([system, prompt, descriptor], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


class CaptureModel:
    def __init__(self, base: dict, history: Any) -> None:
        self.base = base
        self.history = history

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    @property
    def prefer_hosted(self) -> Any:
        return getattr(self.base, "prefer_hosted", False)

    @prefer_hosted.setter
    def prefer_hosted(self, value: Any) -> None:
        self.base.prefer_hosted = value

    def json(self, system: str, prompt: str, **options: Any) -> tuple[dict, dict]:
        answer, usage = self.base.json(system, prompt, **options)
        self.history.append(
            {
                "key": call_key(system, prompt, options),
                "category": options.get("category"),
                "system": system,
                "user": prompt,
                "raw": copy.deepcopy(answer),
                "usage": usage,
            }
        )
        return answer, usage


class PlaybackModel:
    def __init__(self, records: Iterable[dict]) -> None:
        from collections import defaultdict, deque
        import threading

        self.answers = defaultdict(deque)
        self.usage = []
        self.lock = threading.RLock()
        self.prefer_hosted = False
        for r in records:
            self.answers[r["key"]].append(r)

    def json(self, system: str, prompt: str, **options: Any) -> tuple[dict, dict]:
        key = call_key(system, prompt, options)
        if not self.answers[key]:
            raise ValueError("Missing recorded response for the exact tool arguments and pixels")
        row = self.answers[key].popleft()
        self.usage.append(row["usage"])
        return copy.deepcopy(row["raw"]), row["usage"]
