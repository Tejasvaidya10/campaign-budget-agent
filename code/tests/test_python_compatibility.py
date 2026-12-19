"""Require the release source tree to compile on the baseline Python grammar."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class PythonCompatibilityTests(unittest.TestCase):
    def test_all_sources_compile_on_python_311_or_310(self) -> None:
        if sys.version_info[:2] in {(3, 10), (3, 11)}:
            executable = sys.executable
        else:
            executable = shutil.which("python3.11") or shutil.which("python3.10")
        if executable is None:
            self.skipTest("Install Python 3.11 to run the release syntax gate")

        source = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as cache:
            result = subprocess.run(
                [executable, "-X", f"pycache_prefix={cache}", "-m", "compileall", "-q", str(source)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
