"""Submission privacy boundaries, using synthetic data only."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_submission import export_session, build_transcript, redact


class TranscriptTests(unittest.TestCase):
    def test_export_retains_visible_work_and_excludes_private_surfaces(self):
        fake = "gsk_" + "X" * 32
        records = [
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "channel": "analysis",
                    "content": [{"text": "internal sentinel"}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "public request alice@example.com " + fake}
                    ],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "namespace": "mcp__cua_repl",
                    "name": "js",
                    "call_id": "browser",
                    "arguments": "{}",
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "browser",
                    "output": "private browser sentinel",
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "name": "exec",
                    "call_id": "quota",
                    "input": "await tools.get_usage_limits({})",
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call_output",
                    "call_id": "quota",
                    "output": "private account and reset-credit sentinel",
                },
            },
            {
                "type": "turn_context",
                "payload": {"model": "synthetic-runtime", "developer_instructions": "harness sentinel"},
            },
        ]
        raw, manifest = export_session(records, fake)
        self.assertIn(b"public request", raw)
        for value in (
            "internal sentinel",
            "private browser sentinel",
            "private account and reset-credit sentinel",
            "harness sentinel",
            "alice@example.com",
            fake,
        ):
            self.assertNotIn(value.encode(), raw)
        self.assertEqual(manifest["models"], ["synthetic-runtime"])
        self.assertEqual(len(raw.splitlines()), len(records))

    def test_incomplete_active_turn_cannot_be_archived_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session.jsonl"
            session.write_text(
                json.dumps(
                    {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "active"}}
                )
                + "\n"
            )
            with self.assertRaises(RuntimeError):
                build_transcript(session, root)
            self.assertFalse((root / "chat_transcript.zip").exists())

    def test_entire_private_key_block_is_redacted(self):
        fake = "-----BEGIN " + "PRIVATE KEY-----\nprivate sentinel\n-----END PRIVATE KEY-----"
        self.assertNotIn("private sentinel", redact(fake))


if __name__ == "__main__":
    unittest.main()
