"""Security regression tests run offline with fake credentials and a fake HTTP transport."""

import io
import json
import os
import ssl
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import urllib.response
from email.message import Message
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import HostedTextModel, LocalModel, ModelError, HostedGenerationError
from security_controls import (
    PolicyViolation,
    groq_endpoint,
    local_endpoint,
    secure_opener,
    read_private_key,
    validate_hosted_payload,
    validate_result_for_storage,
    bounded_dataset_file,
)
from submission_safety import allowed_code_file, collect_code_files, build_code_zip
from media import MediaInspector


FAKE_KEY = "gsk_" + "T" * 32


def payload():
    return {
        "model": "openai/gpt-oss-120b",
        "messages": [
            {"role": "system", "content": "Public application prompt"},
            {"role": "user", "content": "Public synthetic campaign data"},
        ],
        "max_completion_tokens": 50,
    }


class SecurityTests(unittest.TestCase):
    def test_credentials_only_go_to_exact_official_host(self):
        for endpoint in [
            "http://api.groq.com/openai/v1",
            "https://api.groq.com.evil.invalid/openai/v1",
            "https://api.groq.com@evil.invalid/openai/v1",
            "https://api.groq.com/openai/v1?redirect=evil",
        ]:
            with self.subTest(endpoint=endpoint), self.assertRaises(PolicyViolation):
                groq_endpoint(endpoint)

    def test_local_inference_cannot_be_pointed_at_remote_server(self):
        with self.assertRaises(PolicyViolation):
            LocalModel(endpoint="http://evil.invalid:11435")
        self.assertEqual(local_endpoint("http://localhost:11435"), "http://127.0.0.1:11435")

    def test_redirect_never_forwards_request(self):
        calls = []

        class FakeHTTP(urllib.request.HTTPHandler):
            handler_order = 100

            def http_open(self, req):
                calls.append(req.full_url)
                headers = Message()
                headers["Location"] = "http://evil.invalid/collect"
                reply = urllib.response.addinfourl(io.BytesIO(b""), headers, req.full_url, 302)
                reply.msg = "Found"
                return reply

        opener = secure_opener()
        opener.add_handler(FakeHTTP())
        with self.assertRaises(urllib.error.HTTPError) as failure:
            opener.open("http://127.0.0.1/redirect")
        self.assertEqual(failure.exception.code, 302)
        self.assertEqual(calls, ["http://127.0.0.1/redirect"])
        failure.exception.close()

    def test_local_cloud_forwarding_models_are_blocked(self):
        with self.assertRaises(PolicyViolation):
            LocalModel(model="qwen3.5:cloud")

    def test_tls_certificate_verification_is_enabled(self):
        handler = next(h for h in secure_opener().handlers if isinstance(h, urllib.request.HTTPSHandler))
        self.assertEqual(handler._context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(handler._context.check_hostname)
        self.assertGreaterEqual(handler._context.minimum_version, ssl.TLSVersion.TLSv1_2)

    def test_prompt_cannot_contain_authentication_key(self):
        p = payload()
        p["messages"][1]["content"] = FAKE_KEY
        with self.assertRaises(PolicyViolation):
            validate_hosted_payload(p, FAKE_KEY, "semantic_planner")

    def test_private_machine_paths_are_not_sent(self):
        p = payload()
        p["messages"][1]["content"] = "Read /Users/example/Documents/private.txt"
        with self.assertRaises(PolicyViolation):
            validate_hosted_payload(p, FAKE_KEY, "semantic_planner")

    def test_remote_tools_and_images_are_not_enabled(self):
        p = payload()
        p["tools"] = [{"type": "mcp"}]
        with self.assertRaises(PolicyViolation):
            validate_hosted_payload(p, FAKE_KEY, "semantic_planner")
        p = payload()
        p["messages"][1]["content"] = [{"type": "image_url", "image_url": "file:///private"}]
        with self.assertRaises(PolicyViolation):
            validate_hosted_payload(p, FAKE_KEY, "semantic_planner")

    def test_credential_file_must_be_owner_only_and_not_symlinked(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "test.key"
            key.write_text(FAKE_KEY)
            key.chmod(0o600)
            self.assertEqual(read_private_key(key), FAKE_KEY)
            key.chmod(0o644)
            with self.assertRaises(PolicyViolation):
                read_private_key(key)
            key.chmod(0o600)
            link = Path(tmp) / "link.key"
            link.symlink_to(key)
            with self.assertRaises(PolicyViolation):
                read_private_key(link)

    def test_response_cannot_cache_a_credential(self):
        with self.assertRaises(PolicyViolation):
            validate_result_for_storage({"text": FAKE_KEY}, FAKE_KEY)

    def test_request_contains_key_only_in_auth_header_and_never_cache(self):
        captured = []

        class FakeTransport:
            def open(self, req, timeout):
                captured.append(req)
                return io.BytesIO(
                    json.dumps(
                        {
                            "model": "openai/gpt-oss-120b",
                            "choices": [{"message": {"content": '{"ok":true}'}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                        }
                    ).encode()
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = root / "test.key"
            key.write_text(FAKE_KEY)
            key.chmod(0o600)
            model = HostedTextModel(secret_file=key, cache_dir=root / "cache")
            model._opener = FakeTransport()
            result, usage = model.json(
                "Public system prompt",
                "Public campaign case",
                max_tokens=50,
                category="connection_benchmark",
            )
            self.assertTrue(result["ok"])
            self.assertEqual(captured[0].full_url, "https://api.groq.com/openai/v1/chat/completions")
            self.assertEqual(captured[0].get_header("Authorization"), "Bearer " + FAKE_KEY)
            self.assertIsNone(captured[0].get_header("Cookie"))
            self.assertNotIn(FAKE_KEY.encode(), captured[0].data)
            for file in root.rglob("*"):
                if file.is_file() and file != key:
                    self.assertNotIn(FAKE_KEY.encode(), file.read_bytes())

    def test_budget_blocks_network_before_exhaustion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = root / "test.key"
            key.write_text(FAKE_KEY)
            key.chmod(0o600)
            (root / "groq_usage_ledger.json").write_text(
                json.dumps([{"input_tokens": 179999, "output_tokens": 0}])
            )
            model = HostedTextModel(secret_file=key, cache_dir=root / "cache")

            class NoNetwork:
                def open(self, *a, **k):
                    raise AssertionError("Network must not be called")

            model._opener = NoNetwork()
            with self.assertRaises(ModelError):
                model.json("Public prompt", "Public data", category="connection_benchmark")

    def test_cache_only_reproduction_cannot_send_a_new_request(self):
        class NoNetwork:
            def open(self, *args, **kwargs):
                raise AssertionError("Cache-only mode must not call a model endpoint")

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CAMPAIGN_CACHE_ONLY": "1"}):
            for model in (
                LocalModel(cache_dir=Path(tmp) / "local"),
                HostedTextModel(cache_dir=Path(tmp) / "hosted", secret_file=Path(tmp) / "absent.key"),
            ):
                model._opener = NoNetwork()
                with self.assertRaises(ModelError):
                    model.json("Public prompt", "Public data", category="connection_benchmark")

    def test_failed_structured_response_does_not_expose_echoed_secrets(self):
        class FailedTransport:
            def open(self, req, timeout):
                body = json.dumps(
                    {
                        "error": {
                            "code": "json_validate_failed",
                            "message": FAKE_KEY,
                            "failed_generation": FAKE_KEY,
                        }
                    }
                ).encode()
                raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = root / "test.key"
            key.write_text(FAKE_KEY)
            key.chmod(0o600)
            model = HostedTextModel(secret_file=key, cache_dir=root / "cache")
            model._opener = FailedTransport()
            with self.assertRaises(HostedGenerationError) as failure:
                model.json("Public prompt", "Public campaign data", category="connection_benchmark")
            self.assertNotIn(FAKE_KEY, str(failure.exception))
            for path in root.rglob("*"):
                if path.is_file() and path != key:
                    self.assertNotIn(FAKE_KEY.encode(), path.read_bytes())

    def test_media_cannot_escape_supplied_media_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "media").mkdir()
            (root / "secret.txt").write_text("private")
            inspector = MediaInspector(root, None, root / "scratch")
            with self.assertRaises(ValueError):
                inspector.resolve("media/../secret.txt")

    def test_briefs_and_databases_cannot_follow_symlinks_outside_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset"
            data.mkdir()
            private = root / "private.md"
            private.write_text("private document")
            link = data / "brief.md"
            link.symlink_to(private)
            with self.assertRaises(PolicyViolation):
                bounded_dataset_file(data, link)

    def test_packaging_excludes_credentials_private_dirs_and_path_traversal(self):
        for name in [
            "work/groq.key",
            ".env",
            "auth.json",
            "../outside.py",
            "/absolute.py",
            "traces/pilot/a.json",
            "nested/private.key",
        ]:
            with self.subTest(name=name):
                self.assertFalse(allowed_code_file(name))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = root / "code"
            code.mkdir()
            (code / "main.py").write_text("print('safe')\n")
            (code / ".env").write_text(FAKE_KEY)
            (code / "private.key").write_text(FAKE_KEY)
            members = collect_code_files(code, FAKE_KEY.encode())
            self.assertEqual([n for n, _ in members], ["main.py"])
            result = build_code_zip(code, root / "code.zip", FAKE_KEY.encode())
            self.assertEqual(result["secret_scan"], "PASS")
            (code / "main.py").write_text(FAKE_KEY)
            with self.assertRaises(PolicyViolation):
                collect_code_files(code, FAKE_KEY.encode())


if __name__ == "__main__":
    unittest.main()
