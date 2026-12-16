import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "legitimate_url_collector"
COMMAND = "legitimate-url-collector"


def run_python(directory, *args):
    return subprocess.run(
        [sys.executable, "-B", "-E", "-S", *args],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=10,
    )


class FoundationTests(unittest.TestCase):
    def test_module_version_from_ml(self):
        result = run_python(ROOT.parent, "-m", PACKAGE, "--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"{COMMAND} 0.7.0\n")
        self.assertEqual(result.stderr, "")

    def test_default_and_explicit_help(self):
        for args in [(), ("--help",)]:
            with self.subTest(args=args):
                result = run_python(ROOT.parent, "-m", PACKAGE, *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--help", result.stdout)
                self.assertIn("--version", result.stdout)
                self.assertIn("Offline", result.stdout)

    def test_unknown_input_is_rejected_without_echo(self):
        result = run_python(ROOT.parent, "-m", PACKAGE, "https://example.org/sample")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("example.org", result.stdout + result.stderr)

    def test_declared_package_and_script_in_isolation(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = config["project"]
        self.assertEqual(project["requires-python"], ">=3.11")
        self.assertEqual(project["dependencies"], [])
        self.assertEqual(project["version"], "0.7.0")
        layout = config["tool"]["setuptools"]
        self.assertEqual(layout["packages"], [PACKAGE])
        source = ROOT / layout["package-dir"][PACKAGE]
        module, function = project["scripts"][COMMAND].split(":")
        # Simulate the installed import tree without invoking a build backend.
        with tempfile.TemporaryDirectory(dir=ROOT) as stage:
            target = Path(stage) / PACKAGE
            target.mkdir()
            for path in source.glob("*.py"):
                shutil.copyfile(path, target / path.name)
            result = run_python(
                stage, "-c",
                "from legitimate_url_collector.tranco import read_tranco; "
                "from legitimate_url_collector.common_crawl import read_common_crawl; "
                "from legitimate_url_collector.sitemap import read_sitemap; "
                "from legitimate_url_collector.exports import read_export; "
                f"from {module} import {function}; raise SystemExit({function}())",
                "--version",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, f"{COMMAND} {project['version']}\n")
