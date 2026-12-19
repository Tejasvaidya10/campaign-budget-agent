"""Contest Sonnet client. One persisted spending ledger covers the pilot and full run."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from contextvars import ContextVar
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid
from PIL import Image

from jsonschema import Draft202012Validator
from claude_credentials import contest_key
from runtime import CACHE_PROBE, cache_lock, HostedUnavailableError
from security_controls import (
    ALLOWED_CATEGORIES,
    PolicyViolation,
    SECRET_PATTERN,
    private_json_write,
    secure_opener,
    validate_result_for_storage,
)

MODEL = "claude-sonnet-4-6"
REVIEW_MODEL = "claude-haiku-4-5-20251001"
URL = "https://api.anthropic.com/v1/messages"
# Microdollars per token at the standard rate, without caching or optional services.
INPUT_RATE, OUTPUT_RATE = 3, 15
TOTAL_LIMIT, PILOT_LIMIT = 85_000_000, 500_000
SECRET = re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}")


ACTIVE_CASE = ContextVar("contest_case_id", default=None)


class InvalidClaudeOutput(HostedUnavailableError):
    pass


def output_schema(schema: dict | None, *, named_arms: bool = True) -> Any:
    """Carry supported constraints into Claude's JSON grammar; keep the full schema for local checks."""
    if isinstance(schema, list):
        return [output_schema(item, named_arms=named_arms) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if (
        named_arms
        and schema.get("type") == "array"
        and schema.get("minItems") == schema.get("maxItems") == 2
    ):
        item = output_schema(schema["items"])
        return {
            "type": "object",
            "properties": {"arm_a": item, "arm_b": item},
            "required": ["arm_a", "arm_b"],
            "additionalProperties": False,
        }
    return {
        key: output_schema(value, named_arms=named_arms)
        for key, value in schema.items()
        if key not in {"minLength", "maxLength", "minItems", "maxItems"}
    }


class SpendLedger:
    def __init__(self, directory: Path) -> None:
        self.file = directory / "claude_spend.json"

    def _rows(self) -> Any:
        return json.loads(self.file.read_text()) if self.file.exists() else {}

    def remaining(self) -> Any:
        with cache_lock(self.file.with_suffix(".lock")):
            return TOTAL_LIMIT - sum(row["amount"] for row in self._rows().values())

    def reserve(
        self, amount: int | float, pilot: bool, model: Any = None, category: str | None = None
    ) -> Any:
        with cache_lock(self.file.with_suffix(".lock")):
            rows = self._rows()
            ceiling = min(TOTAL_LIMIT, int(os.getenv("CONTEST_STEP_CEILING_MICROUSD", str(TOTAL_LIMIT))))
            if sum(r["amount"] for r in rows.values()) + amount > ceiling:
                raise HostedUnavailableError("Claude contest budget reached")
            if pilot and sum(r["amount"] for r in rows.values() if r["pilot"]) + amount > PILOT_LIMIT:
                raise HostedUnavailableError("Claude pilot budget reached")
            ticket = uuid.uuid4().hex
            rows[ticket] = {
                "amount": amount,
                "pilot": pilot,
                "state": "reserved",
                "case_id": ACTIVE_CASE.get(),
                "model": model,
                "category": category,
            }
            private_json_write(self.file, rows)
            return ticket

    def settle(self, ticket: Any, amount: int | float) -> None:
        with cache_lock(self.file.with_suffix(".lock")):
            rows = self._rows()
            rows[ticket].update(amount=amount, state="measured")
            private_json_write(self.file, rows)


def contest_jpeg(path: str | Path, directory: Path) -> Any:
    """Only derived contest media under the renderer's private directory may leave the machine."""
    path = Path(path)
    if (
        path.is_symlink()
        or path.resolve().parent != (directory / "media").resolve()
        or not re.fullmatch(
            r"(?:image_[a-f0-9]{20}(?:_top[0-9.]+)?|video_[a-f0-9]{20}|carousel_[a-f0-9]{20})\.jpg",
            path.name,
        )
    ):
        raise PolicyViolation("Unapproved contest media path")
    if not 0 < path.stat().st_size <= 4_000_000 or path.stat().st_nlink != 1:
        raise PolicyViolation("Unexpected contest image size or link")
    with Image.open(path) as image:
        if image.format != "JPEG" or max(image.size) > 4096 or image.width * image.height > 8_000_000:
            raise PolicyViolation("Unexpected contest image format or dimensions")
        image.verify()
    return base64.b64encode(path.read_bytes()).decode("ascii")


class ClaudeModel:
    model = MODEL

    def __init__(
        self,
        *,
        pilot: bool = True,
        directory: Path = None,
        cache_dir: str | Path | None = None,
        review_haiku: bool = False,
    ) -> None:
        root = Path(__file__).resolve().parents[1]
        self.directory = directory or root / "work"
        self.cache_dir = cache_dir or root / "code/model_cache"
        self.ledger = SpendLedger(self.directory)
        self.pilot = pilot
        self.model = REVIEW_MODEL if review_haiku else MODEL
        self.input_rate, self.output_rate = (1, 5) if review_haiku else (INPUT_RATE, OUTPUT_RATE)
        self.usage = []
        self.opener = secure_opener()

    def json(
        self,
        system: str,
        prompt: str,
        *,
        category: str,
        schema: dict | None,
        max_tokens: int = 2400,
        images: Sequence[str | Path] = (),
        think: bool = False,
        concise: bool = False,
        structured: Any = False,
    ) -> tuple[dict, dict]:
        raw, token_bound = self._build_payload(
            category, think, images, max_tokens, system, prompt, schema, concise, structured
        )
        digest = hashlib.sha256(URL.encode() + raw).hexdigest()
        file = self.cache_dir / (digest + ".json")
        with cache_lock(file.with_suffix(".lock")):
            hit = file.exists()
            if hit:
                result = json.loads(file.read_text())
            else:
                result = self._fetch_cached_result(
                    raw, token_bound, max_tokens, schema, structured, category, digest, file
                )
            usage = {**result["usage"], "cache_hit": hit, "category": category}
            self.usage.append(usage)
            return result["answer"], usage

    def _validate_call_scope(
        self,
        category: str,
        think: bool,
        images: Sequence[str | Path],
        max_tokens: int,
        system: str,
        prompt: str,
    ) -> Any:
        visual = category == "creative_vision"
        if self.model == REVIEW_MODEL and category != "independent_evaluator":
            raise PolicyViolation("Haiku is scoped to independent evaluation")
        if (
            think
            or (not visual and category not in ALLOWED_CATEGORIES and category != "booking_extraction")
            or (visual and len(images) != 1)
            or (not visual and images)
            or not 1 <= max_tokens <= 4096
        ):
            raise PolicyViolation("Claude accepts only scoped contest requests")
        if not isinstance(system, str) or not isinstance(prompt, str):
            raise PolicyViolation("Claude expects plain text")
        return visual

    def _build_payload(
        self,
        category: str,
        think: bool,
        images: Sequence[str | Path],
        max_tokens: int,
        system: str,
        prompt: str,
        schema: dict | None,
        concise: bool,
        structured: Any,
    ) -> tuple[Any, Any]:
        visual = self._validate_call_scope(category, think, images, max_tokens, system, prompt)
        # The contest schemas include length and array constraints. Validate their original
        # form locally so unsupported API schema keywords cannot silently weaken the checks.
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system
            + "\nReturn only one JSON object matching this schema:\n"
            + json.dumps(schema),
            "messages": [{"role": "user", "content": prompt}],
        }
        if concise:
            payload["system"] += (
                " Keep every free-text value under 160 characters. Use exactly the named fields, "
                "allowed types, citation IDs and array lengths. Use JSON null for unknown terms. "
                "Return a brief but concrete recommendation and finish the object."
            )
        if structured:
            named_arms = structured != "legacy"
            payload["output_config"] = {
                "format": {"type": "json_schema", "schema": output_schema(schema, named_arms=named_arms)}
            }
            if named_arms and category in {"semantic_planner", "test_design_recovery"}:
                payload["system"] += (
                    " Encode the two test arms in the response as arm_a and arm_b, one description each."
                )
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        self._validate_text_payload(raw)
        token_bound = len(raw) + 2048
        if visual:
            pixels = contest_jpeg(images[0], self.directory)
            payload["messages"][0]["content"] = [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": pixels},
                },
                {"type": "text", "text": prompt},
            ]
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
            token_bound += 32768
        return raw, token_bound

    def _validate_text_payload(self, raw: bytes) -> None:
        if (
            len(raw) > 150000
            or SECRET_PATTERN.search(raw.decode())
            or SECRET.search(raw.decode())
            or any(
                marker in raw
                for marker in (b"/Users/", b"/home/", b".ssh/", b".codex/", b"PRIVATE KEY-----")
            )
        ):
            raise PolicyViolation("Claude request failed the contest data check")

    def _request_with_reservations(
        self, request: dict, token_bound: Any, max_tokens: int, category: str
    ) -> tuple[dict, Any, Any]:
        for attempt in range(5):
            ticket = self.ledger.reserve(
                token_bound * self.input_rate + max_tokens * self.output_rate,
                self.pilot,
                self.model,
                category,
            )
            started = time.monotonic()
            try:
                with self.opener.open(request, timeout=180) as response:
                    answer = json.load(response)
                break
            except (ssl.SSLError, TimeoutError, ConnectionError) as exc:
                # Billing is unknown when a connection breaks after dispatch.
                # Keep the reservation and retry under a separate reservation.
                if attempt == 4:
                    raise HostedUnavailableError("Claude connection interrupted") from exc
                time.sleep(2**attempt)
            except urllib.error.HTTPError as exc:
                status = exc.code
                try:
                    delay = float(exc.headers.get("retry-after", "5"))
                except ValueError:
                    delay = 60
                exc.close()
                if status in (400, 401, 403, 404, 413, 429):
                    self.ledger.settle(ticket, 0)
                if status == 429 and attempt < 4:
                    time.sleep(max(1, delay, 2**attempt))
                    continue
                raise HostedUnavailableError(f"Claude returned HTTP {status}") from None
        return answer, ticket, started

    def _decode_model_answer(
        self, answer: Any, structured: Any, category: str, schema: dict | None
    ) -> Any:
        content = "".join(b["text"] for b in answer["content"] if b.get("type") == "text").strip()
        content = re.sub(
            r"^" + chr(96) * 3 + r"(?:json)?\s*(.*?)\s*" + chr(96) * 3 + r"$",
            r"\1",
            content,
            flags=re.S,
        )
        if answer.get("stop_reason") != "end_turn":
            raise InvalidClaudeOutput("Claude returned an incomplete response")
        try:
            parsed = json.loads(content)
        except ValueError:
            raise InvalidClaudeOutput("Claude returned malformed JSON") from None
        if structured and isinstance(parsed, dict):
            for test in parsed.get("proposed_tests") or []:
                arms = test.get("arms") if isinstance(test, dict) else None
                if isinstance(arms, dict) and set(arms) == {"arm_a", "arm_b"}:
                    test["arms"] = [arms["arm_a"], arms["arm_b"]]
        # Length hints concern concision, not the contest output contract. Preserve
        # complete evidence quotations; enforce all structural and citation constraints.
        hints = {"maxLength"}
        if category in {"creative_vision", "independent_evaluator"}:
            hints.add("maxItems")
        invalid = next(
            (
                err
                for err in Draft202012Validator(schema).iter_errors(parsed)
                if err.validator not in hints
            ),
            None,
        )
        if invalid is not None:
            raise InvalidClaudeOutput(f"{category} failed {invalid.validator} at {invalid.json_path}")
        return parsed

    def _fetch_cached_result(
        self,
        raw: bytes,
        token_bound: Any,
        max_tokens: int,
        schema: dict | None,
        structured: Any,
        category: str,
        digest: str,
        file: Any,
    ) -> Any:
        if CACHE_PROBE.get() or os.environ.get("CAMPAIGN_CACHE_ONLY") == "1":
            raise HostedUnavailableError("Missing cached Claude response")
        key = contest_key(self.directory)
        request = urllib.request.Request(
            URL,
            data=raw,
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
                "x-api-key": key,
            },
        )
        # Reserve one input token per UTF-8 request byte plus protocol overhead,
        # and the entire allowed output. Interrupted requests keep their reservation.
        answer, ticket, started = self._request_with_reservations(
            request, token_bound, max_tokens, category
        )
        counted = answer["usage"]
        spend = counted["input_tokens"] * self.input_rate + counted["output_tokens"] * self.output_rate
        self.ledger.settle(ticket, spend)
        parsed = self._decode_model_answer(answer, structured, category, schema)
        result = {
            "answer": parsed,
            "usage": {
                "model": self.model,
                "provider": "Anthropic",
                "cache_key": digest,
                "category": category,
                "input_tokens": counted["input_tokens"],
                "output_tokens": counted["output_tokens"],
                "estimated_api_cost_usd": spend / 1_000_000,
                "duration_seconds": time.monotonic() - started,
            },
        }
        validate_result_for_storage(result, key)
        if SECRET.search(json.dumps(result)):
            raise PolicyViolation("Credential-like data in provider response")
        private_json_write(file, result)
        return result


class ClaudeRouter:
    """Reuse prior responses; every cache miss requiring inference goes to Claude."""

    def __init__(self, fallback: Any, *, review_haiku: bool = False) -> None:
        self.fallback = fallback
        self.claude = ClaudeModel(pilot=False, review_haiku=review_haiku)
        self.model = f"{fallback.model} + {self.claude.model}"
        self.prefer_hosted = False
        self.usage = []
        self.lock = threading.RLock()
        self.context = getattr(fallback, "context", 16384)

    def json(self, system: str, prompt: str, **options: Any) -> tuple[dict, dict]:
        if hasattr(self.fallback, "prefer_hosted"):
            self.fallback.prefer_hosted = self.prefer_hosted
        result = self._planned(system, prompt, options)
        self.usage.append(result[1])
        return result

    def _planned(self, system: str, prompt: str, options: Any) -> Any:
        # Also recognize the initial pilot's original and concise prompt variants.
        structured = {"concise": True, "structured": True}
        retry = {**structured, "max_tokens": min(4096, 2 * options.get("max_tokens", 2400))}
        flag = CACHE_PROBE.set(True)
        try:
            legacy = [
                (self.claude, {**settings, "structured": "legacy"})
                for settings in (structured, retry)
                if options.get("category") in {"semantic_planner", "test_design_recovery"}
            ]
            for model, extra in [
                (self.claude, {"concise": True}),
                (self.claude, {}),
                (self.fallback, {}),
                *legacy,
                (self.claude, structured),
                (self.claude, retry),
            ]:
                try:
                    return model.json(system, prompt, **{**options, **extra})
                except HostedUnavailableError:
                    continue
            if options.get("category") == "independent_evaluator":
                alternate = ClaudeModel(pilot=False, review_haiku=self.claude.model != REVIEW_MODEL)
                for settings in (structured, retry):
                    try:
                        return alternate.json(system, prompt, **{**options, **settings})
                    except HostedUnavailableError:
                        continue
        finally:
            CACHE_PROBE.reset(flag)
        try:
            return self.claude.json(system, prompt, **{**options, **structured})
        except InvalidClaudeOutput:
            # A longer response may be needed to finish a multi-arm plan. The ledger
            # reserves the increased completion allowance before sending the retry.
            return self.claude.json(system, prompt, **{**options, **retry})
