"""Tests for shortcuts.sh: menu and desktop entries for the installed parts, with the icon."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def desktop_values(text):
    """Key -> value of the [Desktop Entry] group, with the file-level escapes undone."""
    values = {}
    for line in text.splitlines():
        if "=" in line and not line.startswith(("#", "[")):
            key, value = line.split("=", 1)
            out, chars = "", iter(value)
            for char in chars:
                if char == "\\":
                    following = next(chars, "")
                    out += {"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}.get(
                        following, "\\" + following)
                else:
                    out += char
            values[key] = out
    return values


def exec_argv(value):
    """Split an Exec value into arguments as the Desktop Entry specification describes."""
    argv, current, quoted, started = [], "", False, False
    chars = iter(value.replace("%%", "%"))
    for char in chars:
        if quoted:
            if char == "\\":
                current += next(chars)
            elif char == '"':
                quoted = False
            else:
                current += char
        elif char == '"':
            quoted = started = True
        elif char == " ":
            if started:
                argv.append(current)
            current, started = "", False
        else:
            current += char
            started = True
    if started:
        argv.append(current)
    return argv


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "Requires bash on Linux")
class ShortcutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Characters that need quoting in an Exec line and in a shell.
        self.root = Path(self.tmp.name) / "Lumine 2 $HOME's \"copy\" 100%"
        (self.root / "docs").mkdir(parents=True)
        shutil.copy2(ROOT / "shortcuts.sh", self.root / "shortcuts.sh")
        (self.root / "docs" / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        self.data = Path(self.tmp.name) / "data"
        self.desk = Path(self.tmp.name) / "Desktop"
        self.log = Path(self.tmp.name) / "calls.txt"
        self.env = {**os.environ, "XDG_DATA_HOME": str(self.data), "XDG_DESKTOP_DIR": str(self.desk),
                    "CALL_LOG": str(self.log)}

    def install(self, part):
        """A stand-in for an installed part: its interpreter, or its start script, logs the call."""
        python = self.root / part / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        record = 'printf "%s|%s\\n" "$PWD" "$*" >> "$CALL_LOG"\n'
        python.write_text("#!/bin/sh\n" + record)
        python.chmod(0o755)
        if part == "server":
            (self.root / "server" / "start.sh").write_text(record)

    def run_script(self, *arguments):
        return subprocess.run(["bash", str(self.root / "shortcuts.sh"), *arguments], env=self.env,
                              capture_output=True, text=True, timeout=20)

    def entry(self, folder, part):
        return desktop_values((folder / f"lumine2-{part}.desktop").read_text())

    def launch(self, values):
        """Run the entry's command as a launcher would, without a terminal."""
        subprocess.run(exec_argv(values["Exec"]), env=self.env, stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=20, check=False)
        return self.log.read_text().splitlines()

    def test_installed_parts_get_menu_entries_with_the_icon(self):
        self.install("client")
        self.install("server")
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        for part, name in (("client", "Lumine 2 Client"), ("server", "Lumine 2 Server")):
            values = self.entry(self.data / "applications", part)
            self.assertEqual(values["Name"], name)
            # The PNG: desktops draw an SVG icon with different renderers (KDE: QtSvg).
            self.assertEqual(values["Icon"], str(self.root / "docs" / "icon.png"))
            self.assertEqual(values["Terminal"], "true")
        self.assertFalse(self.desk.exists())

    def test_the_entries_start_each_part_in_its_folder(self):
        self.install("client")
        self.install("server")
        self.assertEqual(self.run_script().returncode, 0)
        calls = self.launch(self.entry(self.data / "applications", "client"))
        self.assertEqual(calls, [f"{self.root / 'client'}|run.py"])
        self.log.unlink()
        calls = self.launch(self.entry(self.data / "applications", "server"))
        # As in the Quick Start: without it the server resets the session after 10 s idle.
        self.assertEqual(calls, [f"{self.root / 'server'}|--idle-reset-secs 3600"])

    def test_only_installed_parts_and_the_desktop_on_request(self):
        self.install("client")
        result = self.run_script("--desktop")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.data / "applications" / "lumine2-server.desktop").exists())
        desktop_file = self.desk / "lumine2-client.desktop"
        self.assertTrue(os.access(desktop_file, os.X_OK))
        self.assertEqual(self.entry(self.desk, "client")["Icon"], str(self.root / "docs" / "icon.png"))
        result = self.run_script("--remove")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(desktop_file.exists())
        self.assertFalse((self.data / "applications" / "lumine2-client.desktop").exists())

    def test_nothing_installed_is_an_error(self):
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Neither the server nor the client is installed", result.stderr)
        self.assertFalse((self.data / "applications").exists())


@unittest.skipUnless((ROOT / "docs" / "icon.svg").is_file(), "Requires the repository's docs folder")
class VectorIconTests(unittest.TestCase):
    def test_the_vector_icon_needs_no_filters_masks_images_or_clipping(self):
        # Simple renderers such as QtSvg skip these and drew a black square instead of the ring.
        source = (ROOT / "docs" / "icon.svg").read_text(encoding="utf-8")
        for feature in ("<filter", "<mask", "<image", "clip-path", "<use"):
            self.assertNotIn(feature, source)


if __name__ == "__main__":
    unittest.main()