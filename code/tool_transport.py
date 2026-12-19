"""Scoped Anthropic Messages transport for the contest tool-use loop."""

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request

from claude_credentials import contest_key
from claude_model import ClaudeModel, URL
from runtime import cache_lock, HostedUnavailableError
from security_controls import (
    PolicyViolation,
    SECRET_PATTERN,
    private_json_write,
    validate_result_for_storage,
)


def turn(
    model: ClaudeModel, system: str, tools: list, messages: list, forced: bool
) -> tuple[list, dict]:
    payload = {
        "model": model.model,
        "max_tokens": 750,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "tools": tools,
        "messages": messages,
        "tool_choice": {"type": "tool", "name": "finalize_plan"} if forced else {"type": "any"},
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    file = model.cache_dir / (digest + ".json")
    if (
        len(raw) > 180000
        or SECRET_PATTERN.search(raw.decode())
        or any(
            mark in raw for mark in (b"/Users/", b"/home/", b".ssh/", b".codex/", b"PRIVATE KEY-----")
        )
    ):
        raise PolicyViolation("Tool call exceeds the allowed contest payload")
    with cache_lock(file.with_suffix(".lock")):
        if file.is_file():
            entry = json.loads(file.read_text())
            return entry["content"], {**entry["usage"], "cache_hit": True}
        if os.environ.get("CAMPAIGN_CACHE_ONLY") == "1":
            raise HostedUnavailableError("Missing recorded Claude tool turn")
        key = contest_key(model.directory)
        headers = {
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": key,
        }
        request = urllib.request.Request(URL, data=raw, headers=headers)
        for attempt in range(4):
            bound = math.ceil((len(raw) + 2048) * model.input_rate * 1.25 + 750 * model.output_rate)
            ticket = model.ledger.reserve(bound, False, model.model, "campaign_tool_loop")
            try:
                with model.opener.open(request, timeout=120) as response:
                    result = json.load(response)
                break
            except urllib.error.HTTPError as error:
                status = error.code
                delay = error.headers.get("retry-after") or "3"
                error.close()
                if status in (400, 401, 403, 404, 413, 429):
                    model.ledger.settle(ticket, 0)
                if status != 429 or attempt == 3:
                    raise HostedUnavailableError(f"Claude returned HTTP {status}") from None
                time.sleep(min(60, max(1, float(delay))))
        counts = result["usage"]
        read = counts.get("cache_read_input_tokens", 0)
        write = counts.get("cache_creation_input_tokens", 0)
        spend = math.ceil(
            model.input_rate * (counts["input_tokens"] + read * 0.1 + write * 1.25)
            + model.output_rate * counts["output_tokens"]
        )
        model.ledger.settle(ticket, spend)
        content = [block for block in result["content"] if block["type"] in {"text", "tool_use"}]
        usage = {
            "cache_key": digest,
            "provider": "Anthropic",
            "model": model.model,
            "category": "campaign_tool_loop",
            "input_tokens": counts["input_tokens"],
            "output_tokens": counts["output_tokens"],
            "cache_read_input_tokens": read,
            "cache_creation_input_tokens": write,
            "estimated_api_cost_usd": spend / 1000000,
            "cache_hit": False,
        }
        entry = {"content": content, "usage": usage}
        validate_result_for_storage(entry, key)
        private_json_write(file, entry)
        return content, usage
