from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401

import docspectra_capstone
from docspectra_capstone.cli import build_parser, main


class ImportAndCliTests(unittest.TestCase):
    def test_package_import_exposes_version(self) -> None:
        self.assertEqual(docspectra_capstone.__version__, "0.1.0")

    def test_placeholder_cli_accepts_no_command(self) -> None:
        self.assertEqual(main([]), 0)
        self.assertEqual(build_parser().prog, "docspectra-capstone")

    def test_module_help(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(repo_root / "src")
        completed = subprocess.run(
            [sys.executable, "-m", "docspectra_capstone", "--help"],
            cwd=repo_root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("usage: docspectra-capstone", completed.stdout)
        self.assertIn("Signal-guided documentation refinement", completed.stdout)
        # S041: the registered authoring family is deleted.
        self.assertNotIn("registered", completed.stdout)
        workflow_help = subprocess.run(
            [sys.executable, "-m", "docspectra_capstone", "run-workflow", "--help"],
            cwd=repo_root, env=environment, check=False, capture_output=True, text=True,
        )
        self.assertEqual(workflow_help.returncode, 0, workflow_help.stderr)
        self.assertNotIn("--source-package", workflow_help.stdout)


if __name__ == "__main__":
    unittest.main()
