"""Offline integration between the dependency locks and the WSL installer."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from tools import local, lock_wheels, models


class InstallerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.env = root / ".venv"
        self.wheels = root / "wheels"
        self.enterContext(patch.object(local, "VENV", self.env))
        self.enterContext(patch.object(local, "WHEELS", self.wheels))
        self.enterContext(patch.object(local, "create_env"))
        self.fetch = self.enterContext(patch.object(local, "fetch"))
        self.pip = self.enterContext(patch.object(local, "pip"))
        self.enterContext(redirect_stdout(StringIO()))

    def test_all_wheels_match_pins_before_offline_pip(self):
        pins = lock_wheels.pins()
        manifest = json.loads(lock_wheels.MANIFEST.read_text())
        self.assertEqual(set(pins), set(manifest))
        local.install_packages("requirements.txt")
        expected = []
        for key, digest in pins.items():
            url, size = manifest[key]["url"], manifest[key]["size"]
            self.assertTrue(url.startswith("https://files.pythonhosted.org/packages/"))
            self.assertGreater(size, 0)
            expected.append(call(url, self.wheels / url.split("/")[-1], digest, size))
        self.assertEqual(self.fetch.call_args_list, expected)
        self.assertEqual(len({c.args[1] for c in expected}), len(pins))
        self.assertEqual(self.pip.call_args_list, [
            call("install", "--no-index", "--find-links", str(self.wheels), "--require-hashes",
                 "--only-binary=:all:", "-r", "requirements.txt"),
            call("check"),
        ])

    def test_demo_skips_installed_version_in_target_venv(self):
        name, version = next(iter(lock_wheels.pins("requirements-demo.txt"))).split("==")
        info = self.env / "lib/python3.12/site-packages" / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: {name.upper()}\nVersion: {version}\n")
        local.install_packages("requirements-demo.txt")
        self.fetch.assert_not_called()
        self.pip.assert_called_with("check")

    def test_interrupted_demo_does_not_start_pip(self):
        self.fetch.side_effect = RuntimeError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            local.install_packages("requirements-demo.txt")
        self.fetch.assert_called_once()
        self.assertIn("pillow-", self.fetch.call_args.args[1].name)
        self.pip.assert_not_called()

    def test_invalid_manifest_entry_rejected(self):
        for url in ("http://files.pythonhosted.org/packages/a/b.whl",
                    "https://example.invalid/packages/a/b.whl",
                    "https://files.pythonhosted.org/packages/../b.whl"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                lock_wheels.filename("bad", url, 42)

    def test_downloads_use_fixed_repository_revision(self):
        for group in json.loads(models.MANIFEST.read_text()):
            for name in group["files"]:
                url = models.model_url(group, name)
                if group["repository"] == models.TORCH:
                    self.assertEqual(url, models.TORCH + name)
                else:
                    self.assertRegex(group["revision"], r"^[0-9a-f]{40}$")
                    self.assertEqual(url, f"https://huggingface.co/{group['repository']}/resolve/"
                                         f"{group['revision']}/{name}")
