"""Update from GitHub: each message says what happened, and whether to restart."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llb_update as update

GIT_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull, "LC_ALL": "C",
           **{f"GIT_{role}_{field}": value for role in ("AUTHOR", "COMMITTER")
              for field, value in (("NAME", "Test"), ("EMAIL", "test@example.invalid"))}}


class UpdateMessageTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, GIT_ENV)
        patcher.start()
        self.addCleanup(patcher.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.author, self.github, self.local = (Path(temp.name) / name for name in ("author", "github.git", "local"))
        self.author.mkdir()
        self.git(self.author, "init", "-q", "-b", "main")
        (self.author / "install.sh").write_text("exit 0\n", encoding="utf-8")
        (self.author / "llb_app.py").write_text('APP_VERSION = "1.0.0"\n', encoding="utf-8")
        self.git(self.author, "add", ".")
        self.git(self.author, "commit", "-qm", "1.0.0")
        self.git(self.author, "clone", "-q", "--bare", str(self.author), str(self.github))
        self.git(self.author, "remote", "add", "origin", str(self.github))
        self.git(self.author, "clone", "-q", str(self.github), str(self.local))
        self.running = update.program_fingerprint(self.local)

    def git(self, folder, *args):
        subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, text=True)

    def publish(self, name="llb_app.py", content='APP_VERSION = "1.1.0"\n'):
        (self.author / name).write_text(content, encoding="utf-8")
        self.git(self.author, "add", ".")
        self.git(self.author, "commit", "-qm", "publication")
        self.git(self.author, "push", "-q", "origin", "main")

    def search(self):
        return update.update_from_github(self.local, "1.0.0", self.running)

    def assert_no_restart(self, outcome):
        self.assertIn("No restart needed.", outcome.body)
        self.assertNotIn("Restart the application", outcome.body)
        self.assertNotIn("estart the application", outcome.title)

    def test_nothing_to_install_never_asks_for_a_restart(self):
        outcome = self.search()
        self.assertEqual((outcome.title, outcome.failed), ("No update available", False))
        self.assertIn("latest version published on GitHub (1.0.0)", outcome.body)
        self.assert_no_restart(outcome)

    def test_installed_update_asks_for_a_restart_until_it_is_done(self):
        self.publish()
        outcome = self.search()
        self.assertEqual((outcome.title, outcome.failed), ("Update installed: restart the application", False))
        self.assertIn("Version 1.0.0 → 1.1.0.", outcome.body)
        self.assertNotIn("No restart needed", outcome.body)
        self.assertIn("1.1.0", (self.local / "llb_app.py").read_text(encoding="utf-8"))
        # Second check without a restart: nothing to install, but the previous program is still running.
        again = self.search()
        self.assertEqual(again.title, "No update available, but a restart is needed")
        self.assertIn("version 1.1.0 is installed, but 1.0.0 is still running", again.body)
        self.assertNotIn("No restart needed", again.body)

    def test_documentation_only_update_needs_no_restart(self):
        self.publish("README.md", "text\n")
        outcome = self.search()
        self.assertEqual(outcome.title, "Update installed, no restart needed")
        self.assert_no_restart(outcome)

    def test_local_changes_block_only_a_real_update(self):
        source = self.local / "install.sh"
        source.write_text("exit 0\n# trial\n", encoding="utf-8")
        outcome = self.search()
        self.assertEqual((outcome.title, outcome.failed), ("No update available", False))
        self.assertIn("unpublished local changes (install.sh)", outcome.body)
        self.assert_no_restart(outcome)
        self.publish()
        blocked = self.search()
        self.assertEqual((blocked.title, blocked.failed), ("Update available, but not installed", True))
        for text in ("Version 1.1.0 is published", "(install.sh)", "Nothing was changed."):
            self.assertIn(text, blocked.body)
        self.assert_no_restart(blocked)
        self.assertEqual(source.read_text(encoding="utf-8"), "exit 0\n# trial\n")
        self.assertIn("1.0.0", (self.local / "llb_app.py").read_text(encoding="utf-8"))

    def test_a_file_added_next_to_the_application_does_not_block_the_update(self):
        notes = self.local / "notes.txt"
        notes.write_text("mine: café\n", encoding="utf-8")
        self.assertNotIn("local changes", self.search().body)
        self.publish()
        outcome = self.search()
        self.assertEqual((outcome.title, outcome.failed), ("Update installed: restart the application", False))
        self.assertEqual(notes.read_text(encoding="utf-8"), "mine: café\n")

    def test_an_update_never_overwrites_an_added_file_of_the_same_name(self):
        notes = self.local / "notes.txt"
        notes.write_text("mine: café\n", encoding="utf-8")
        (self.author / "llb_app.py").write_text('APP_VERSION = "1.1.0"\n', encoding="utf-8")
        self.publish("notes.txt", "published\n")
        outcome = self.search()
        self.assertEqual((outcome.title, outcome.failed), ("Update available, but not installed", True))
        for text in ("Git refused to install it", "notes.txt", "Nothing was changed."):
            self.assertIn(text, outcome.body)
        self.assertEqual(notes.read_text(encoding="utf-8"), "mine: café\n")
        self.assertIn("1.0.0", (self.local / "llb_app.py").read_text(encoding="utf-8"))

    def test_local_commits_are_ahead_or_diverged(self):
        (self.local / "notes.txt").write_text("local\n", encoding="utf-8")
        self.git(self.local, "add", ".")
        self.git(self.local, "commit", "-qm", "local")
        ahead = self.search()
        self.assertEqual((ahead.title, ahead.failed), ("No update available", False))
        self.assertIn("ahead of GitHub", ahead.body)
        self.assert_no_restart(ahead)
        self.publish()
        diverged = self.search()
        self.assertEqual((diverged.title, diverged.failed), ("Update available, but not installed", True))
        self.assertIn("merged by hand", diverged.body)
        self.assert_no_restart(diverged)

    def test_failures_say_that_nothing_changed(self):
        self.git(self.local, "remote", "set-url", "origin", str(self.github) + "-absent")
        offline = self.search()
        self.assertEqual((offline.title, offline.failed), ("Could not check for updates", True))
        self.assertIn("Nothing was changed.", offline.body)
        self.assert_no_restart(offline)
        with patch.object(update.subprocess, "run", side_effect=subprocess.TimeoutExpired("git", 90)):
            late = self.search()
        self.assertIn("GitHub does not answer", late.body)
        self.assert_no_restart(late)
        archive = update.update_from_github(self.author.parent, "1.0.0", update.program_fingerprint(self.author.parent))
        self.assertEqual((archive.title, archive.failed), ("Built-in update unavailable", True))

    def test_launcher_failure_does_not_hide_a_successful_update(self):
        (self.author / "install.sh").write_text("echo broken launcher >&2; exit 1\n", encoding="utf-8")
        self.publish()
        outcome = self.search()
        self.assertEqual((outcome.title, outcome.failed), ("Update installed: restart the application", False))
        self.assertIn("The menu entry could not be installed again: broken launcher", outcome.body)


if __name__ == "__main__":
    unittest.main()
