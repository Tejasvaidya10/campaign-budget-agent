"""Local multimodal inference with content-addressed caches and honest usage accounting."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
import fcntl
import uuid
from contextvars import ContextVar
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from security_controls import (
    groq_endpoint,
    local_endpoint,
    secure_opener,
    read_private_key,
    validate_hosted_payload,
    validate_result_for_storage,
    private_json_write,
    PolicyViolation,
    ALLOWED_MODEL,
)


CACHE_PROBE = ContextVar("contest_cache_probe", default=False)


class ModelError(RuntimeError):
    pass


class HostedUnavailableError(ModelError):
    pass


class HostedGenerationError(HostedUnavailableError):
    """The provider could not produce the required structured response."""

    pass


_CACHE_MUTEX = threading.Lock()
_CACHE_LOCKS = {}


@contextmanager
def cache_lock(path: str | Path) -> Iterator[Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_MUTEX:
        thread_lock = _CACHE_LOCKS.setdefault(str(path.resolve()), threading.RLock())
    with thread_lock:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield


def locked_model_call(function: Any) -> Any:
    @wraps(function)
    def wrapped(self, system: str, prompt: str, **kwargs: Any) -> Any:
        hosted = self.endpoint.startswith("https://api.groq.com/")
        images = kwargs.get("images") or ()
        if hosted and images:
            return function(self, system, prompt, **kwargs)
        signature = {
            "system": system,
            "prompt": prompt,
            "model": self.model,
            "endpoint": self.endpoint,
            "max_tokens": kwargs.get("max_tokens", 1800 if hosted else 2400),
            "schema": kwargs.get("schema") or None,
            "context": None if hosted else self.context,
            "think": None if hosted else kwargs.get("think", False),
            "image_hashes": [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in images],
        }
        key = hashlib.sha256(
            json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        with cache_lock(self.cache_dir / ("call_" + key + ".lock")):
            return function(self, system, prompt, **kwargs)

    return wrapped


class LocalModel:
    def __init__(
        self,
        model: Any = None,
        endpoint: str | None = None,
        cache_dir: str | Path | None = None,
        context: int = 16384,
    ) -> None:
        self.model = model or os.environ.get("CAMPAIGN_MODEL", "qwen3.5:9b-q4_K_M")
        self._validate_model(self.model)
        self.endpoint = self._validate_endpoint(
            endpoint or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11435")
        )
        self._opener = secure_opener()
        self.cache_dir = Path(cache_dir or Path(__file__).parent / "model_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.context = context
        self.usage = []
        self.lock = threading.Lock()
        self._calls_since_release = 0

    def _validate_endpoint(self, endpoint: str | None) -> Any:
        return local_endpoint(endpoint)

    def _validate_model(self, model: Any) -> None:
        if model not in {"qwen3.5:9b", "qwen3.5:4b", "qwen3.5:9b-q4_K_M"}:
            raise PolicyViolation(
                "Only the approved local model names are enabled; cloud model forwarding is blocked"
            )

    def _release_task_model(self) -> None:
        # The task-owned server is isolated from the user's normal Ollama server. Periodic unloading
        # bounds the local vision/prefix cache on a 16-GB Mac; it does not generate any model tokens.
        if self.endpoint != "http://127.0.0.1:11435":
            return
        data = json.dumps(
            {"model": self.model, "messages": [], "keep_alive": 0, "stream": False}
        ).encode()
        req = urllib.request.Request(
            self.endpoint + "/api/chat", data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with self._opener.open(req, timeout=30) as response:
                response.read()
        except (urllib.error.URLError, TimeoutError):
            pass

    @locked_model_call
    def json(
        self,
        system: str,
        prompt: str,
        *,
        images: Sequence[str | Path] = (),
        max_tokens: int = 2400,
        category: str = "planner",
        schema: dict | None = None,
        think: bool = False,
    ) -> tuple[dict, dict]:
        user = {"role": "user", "content": prompt}
        if images:
            user["images"] = [base64.b64encode(Path(p).read_bytes()).decode() for p in images]
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, user],
            "stream": False,
            "format": schema or "json",
            "think": think,
            "options": {
                "temperature": 0,
                "seed": 41,
                "num_ctx": self.context,
                "num_predict": max_tokens,
            },
            "keep_alive": "30m",
        }
        result, cache_hit, key = self._load_local_response(payload)
        usage = {
            "provider": "Ollama (local)",
            "model": result.get("model", self.model),
            "cache_key": key,
            "category": category,
            "cache_hit": cache_hit,
            "input_tokens": result.get("prompt_eval_count", 0),
            "output_tokens": result.get("eval_count", 0),
            "duration_seconds": result.get("total_duration", 0) / 1e9,
            "estimated_api_cost_usd": 0.0,
        }
        with self.lock:
            self.usage.append(usage)
        return self._parse_local_response(
            result, key, max_tokens, system, prompt, images, category, schema, think, usage, cache_hit
        )

    def _load_local_response(self, payload: dict) -> tuple[Any, Any, Any]:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        key = hashlib.sha256(raw).hexdigest()
        cache = self.cache_dir / (key + ".json")
        cache_hit = cache.exists()
        if cache_hit:
            result = json.loads(cache.read_text())
        else:
            if CACHE_PROBE.get() or os.environ.get("CAMPAIGN_CACHE_ONLY") == "1":
                raise HostedUnavailableError("Cache-only reproduction is missing a local model response")
            req = urllib.request.Request(
                self.endpoint + "/api/chat", data=raw, headers={"Content-Type": "application/json"}
            )
            for attempt in range(3):
                try:
                    with self._opener.open(req, timeout=1200) as response:
                        result = json.load(response)
                    break
                except (urllib.error.URLError, TimeoutError) as exc:
                    if attempt == 2:
                        raise ModelError(f"Local model request failed: {type(exc).__name__}") from exc
                    time.sleep(2**attempt)
            if "error" in result:
                raise ModelError(result["error"])
            temporary = cache.with_name(cache.name + "." + uuid.uuid4().hex + ".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(cache)
        return result, cache_hit, key

    def _parse_local_response(
        self,
        result: Any,
        key: str,
        max_tokens: int,
        system: str,
        prompt: str,
        images: Sequence[str | Path],
        category: str,
        schema: dict | None,
        think: bool,
        usage: Any,
        cache_hit: bool,
    ) -> Any:
        content = result.get("message", {}).get("content", "")
        try:
            answer = json.loads(content)
        except json.JSONDecodeError as exc:
            if result.get("done_reason") == "length" and max_tokens < 4096:
                return self.json(
                    system,
                    prompt,
                    images=images,
                    max_tokens=min(4096, max_tokens * 2),
                    category=category,
                    schema=schema,
                    think=think,
                )
            raise ModelError(
                f"Model returned malformed JSON (cache {key}, finish={result.get('done_reason')})"
            ) from exc
        if not isinstance(answer, dict):
            raise ModelError(f"Expected JSON object (cache {key})")
        if not cache_hit:
            self._calls_since_release += 1
            if self.model != "qwen3.5:9b-q4_K_M" and self._calls_since_release >= (3 if images else 10):
                self._release_task_model()
                self._calls_since_release = 0
        return answer, usage


class HostedTextModel(LocalModel):
    """Optional OpenAI-compatible text endpoint. Keys are never cached or logged."""

    _network_gate = threading.Lock()
    _next_network_at = 0.0

    def __init__(
        self,
        model: Any = "openai/gpt-oss-120b",
        endpoint: str | None = "https://api.groq.com/openai/v1",
        key_env: str = "GROQ_API_KEY",
        token_budget: Any = 180000,
        secret_file: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, endpoint=endpoint, **kwargs)
        if self.model != ALLOWED_MODEL:
            raise PolicyViolation("Only the approved GPT-OSS model is enabled for hosted inference")
        self.key_env = key_env
        self.token_budget = token_budget
        self.used_tokens = 0
        self.secret_file = (
            Path(secret_file) if secret_file else Path(__file__).resolve().parents[1] / "work" / ".env"
        )
        self.ledger_file = self.secret_file.with_name("groq_usage_ledger.json")

    def _ledger(self) -> Any:
        return json.loads(self.ledger_file.read_text()) if self.ledger_file.exists() else []

    def _validate_endpoint(self, endpoint: str | None) -> Any:
        return groq_endpoint(endpoint)

    def _validate_model(self, model: Any) -> None:
        if model != ALLOWED_MODEL:
            raise PolicyViolation("Only the approved hosted model is enabled")

    def _reserve(self, key: str, estimate: Any) -> Any:
        lockpath = self.ledger_file.with_suffix(".lock")
        lockpath.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with lockpath.open("a") as handle:
            os.chmod(lockpath, 0o600)
            fcntl.flock(handle, fcntl.LOCK_EX)
            ledger = self._ledger()
            spent = sum(
                u.get("input_tokens", 0) + u.get("output_tokens", 0) + u.get("reserved_tokens", 0)
                for u in ledger
            )
            if spent + estimate > self.token_budget:
                raise ModelError("Configured hosted token budget would be exceeded")
            reservation = uuid.uuid4().hex
            ledger.append(
                {
                    "reservation_id": reservation,
                    "cache_key": key,
                    "reserved_tokens": estimate,
                    "status": "reserved",
                }
            )
            private_json_write(self.ledger_file, ledger)
            return reservation

    def _commit(self, reservation: Any, usage: Any) -> None:
        with self.ledger_file.with_suffix(".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            ledger = self._ledger()
            for i, entry in enumerate(ledger):
                if entry.get("reservation_id") == reservation:
                    ledger[i] = {
                        **usage,
                        "reservation_id": reservation,
                        "status": "complete",
                        "reserved_tokens": 0,
                    }
                    break
            private_json_write(self.ledger_file, ledger)

    @locked_model_call
    def json(
        self,
        system: str,
        prompt: str,
        *,
        images: Sequence[str | Path] = (),
        max_tokens: int = 1800,
        category: str = "planner",
        schema: dict | None = None,
        think: bool = False,
    ) -> tuple[dict, dict]:
        if images:
            raise ModelError("HostedTextModel accepts text only; use the local VLM for media")
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0,
            "max_completion_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "reasoning_effort": "medium",
        }
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "campaign_response", "strict": True, "schema": schema},
            }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        key = hashlib.sha256((self.endpoint + "\n").encode() + raw).hexdigest()
        cache = self.cache_dir / (key + ".json")
        hit = cache.exists()
        reservation = None
        if hit:
            result = json.loads(cache.read_text())
            validate_result_for_storage(result)
        else:
            result, reservation = self._fetch_hosted_response(payload, category, key, max_tokens, cache)
        return self._finish_hosted_response(result, category, key, hit, reservation)

    def _prepare_hosted_request(
        self, payload: dict, category: str, key: str, max_tokens: int
    ) -> tuple[Any, Any, Any]:
        delay = HostedTextModel._next_network_at - time.monotonic()
        if delay > 60:
            raise HostedUnavailableError("Hosted retry window is still active; use local inference")
        if delay > 0:
            time.sleep(delay)
        credential = os.environ.get(self.key_env)
        if not credential and self.secret_file.is_file():
            credential = read_private_key(self.secret_file)
        if not credential:
            raise HostedUnavailableError(f"Set {self.key_env} locally to enable the hosted model")
        raw = validate_hosted_payload(payload, credential, category)
        # Byte count is deliberately conservative for multilingual/structured prompts.
        estimate = len(raw) + max_tokens
        reservation = self._reserve(key, estimate)
        egress = {
            "category": category,
            "model": self.model,
            "host": "api.groq.com",
            "path": "/openai/v1/chat/completions",
            "payload_bytes": len(raw),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
            "tools_enabled": False,
            "file_uploads": False,
            "image_uploads": False,
            "browser_cookies_sent": False,
        }
        egress_path = self.secret_file.with_name("groq_egress_log.jsonl")
        fd = os.open(
            egress_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(egress) + "\n")
        req = urllib.request.Request(
            self.endpoint + "/chat/completions",
            data=raw,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "CampaignPlanner/1.0",
                "Authorization": "Bearer " + credential,
            },
        )
        return req, credential, reservation

    def _send_hosted_request(self, req: Any, reservation: Any, credential: Any) -> Any:
        for attempt in range(1):
            try:
                with self._opener.open(req, timeout=180) as response:
                    result = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    try:
                        wait = max(1, float(exc.headers.get("retry-after", "60")))
                    except ValueError:
                        wait = 60
                    HostedTextModel._next_network_at = time.monotonic() + wait
                    exc.close()
                    raise HostedUnavailableError(
                        "Hosted free-tier rate limit; respect retry window and use local inference"
                    ) from None
                # Error bodies can echo prompts or generated text. Keep only a known public error code.
                error_code = None
                try:
                    body = json.loads(exc.read(65536))
                    candidate = body.get("error", {}).get("code")
                    if candidate in {
                        "json_validate_failed",
                        "context_length_exceeded",
                        "rate_limit_exceeded",
                        "invalid_api_key",
                    }:
                        error_code = candidate
                except (ValueError, AttributeError):
                    pass
                finally:
                    exc.close()
                if exc.code == 400 and error_code == "json_validate_failed":
                    raise HostedGenerationError(
                        "Hosted structured response failed validation; raw response omitted"
                    ) from None
                if exc.code == 413 or (exc.code == 400 and error_code == "context_length_exceeded"):
                    raise HostedUnavailableError(
                        "Hosted request exceeds its input or rate size; use the local runtime"
                    ) from None
                raise ModelError(
                    (
                        "Hosted model HTTP "
                        f"{exc.code}"
                        "; code="
                        f"{error_code or 'omitted'}"
                        "; credentials and response body omitted"
                    )
                ) from None
        validate_result_for_storage(result, credential)
        return result

    def _fetch_hosted_response(
        self, payload: dict, category: str, key: str, max_tokens: int, cache: Any
    ) -> tuple[Any, Any]:
        if CACHE_PROBE.get() or os.environ.get("CAMPAIGN_CACHE_ONLY") == "1":
            raise HostedUnavailableError(
                "Cache-only reproduction is missing a hosted response; trying local cache"
            )
        with HostedTextModel._network_gate:
            req, credential, reservation = self._prepare_hosted_request(
                payload, category, key, max_tokens
            )
            result = self._send_hosted_request(req, reservation, credential)
            temp = cache.with_suffix(".tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False))
            temp.replace(cache)
            counted = result.get("usage", {})
            tokens = counted.get("prompt_tokens", 0) + counted.get("completion_tokens", 0)
            HostedTextModel._next_network_at = time.monotonic() + tokens * 60 / 8000
        return result, reservation

    def _finish_hosted_response(
        self, result: Any, category: str, key: str, hit: bool, reservation: Any
    ) -> tuple[dict, dict]:
        measured = result.get("usage", {})
        usage = {
            "provider": "Groq",
            "model": result.get("model", self.model),
            "cache_key": key,
            "category": category,
            "cache_hit": hit,
            "input_tokens": measured.get("prompt_tokens", 0),
            "output_tokens": measured.get("completion_tokens", 0),
            "estimated_api_cost_usd": 0.0,
            "cost_basis": "free-tier quota; no paid usage authorized",
        }
        if not hit:
            self.used_tokens += usage["input_tokens"] + usage["output_tokens"]
        if not hit:
            self._commit(reservation, usage)
        self.usage.append(usage)
        try:
            answer = json.loads(result["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ModelError("Hosted model returned invalid JSON") from exc
        if not isinstance(answer, dict):
            raise ModelError("Hosted model must return a JSON object")
        return answer, usage


class RoutedModel:
    """Reserve the finite hosted quota for high-risk semantic decisions; use local inference otherwise."""

    def __init__(self, local: Any, hosted: Any) -> None:
        self.local = local
        self.hosted = hosted
        self.model = f"{local.model} + {hosted.model}"
        self.usage = []
        self.prefer_hosted = False

    def json(self, system: str, prompt: str, **kwargs: Any) -> tuple[dict, dict]:
        selected = self.hosted if self.prefer_hosted and not kwargs.get("images") else self.local
        start = len(selected.usage)
        try:
            answer, usage = selected.json(system, prompt, **kwargs)
        except ModelError as exc:
            if selected is self.hosted and (
                isinstance(exc, HostedUnavailableError)
                or "token budget" in str(exc)
                or "HTTP 429" in str(exc)
            ):
                selected = self.local
                start = len(selected.usage)
                answer, usage = selected.json(system, prompt, **kwargs)
                usage["routing_note"] = "Hosted response unavailable: " + str(exc) + "; used local model"
            else:
                raise
        self.usage.extend(selected.usage[start:])
        return answer, usage
