import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_help_runs_from_another_directory(self):
        result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/run_lab_05.py"), "--help"],
                                cwd=tempfile.gettempdir(), capture_output=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("preflight", result.stdout)
        self.assertIn("report", result.stdout)
