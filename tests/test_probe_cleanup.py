"""A GTK probe that exceeds its time leaves no Xvfb server behind it.

subprocess.run(timeout=…) only killed xvfb-run: its clean-up did not run and the Xvfb server stayed
orphaned for hours. self_check.run_in_group stops the whole process group.
"""
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import self_check

SCREEN = "1031x773x24"  # screen size used by this test only, to find its Xvfb


def own_xvfb():
    out = subprocess.run(["pgrep", "-af", "Xvfb"], capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if SCREEN in line and line.split()[1] == "Xvfb"]


class RunInGroupTest(unittest.TestCase):
    def test_normal_exit_like_subprocess_run(self):
        result = self_check.run_in_group(
            [sys.executable, "-c", "import sys; print('a'); print('b', file=sys.stderr); sys.exit(3)"], timeout=10)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (3, "a\n", "b\n"))

    @unittest.skipUnless(shutil.which("xvfb-run") and shutil.which("Xvfb"), "xvfb-run missing")
    def test_timeout_stops_xvfb(self):
        with tempfile.TemporaryDirectory() as folder:
            started = Path(folder) / "started"
            probe = f"import pathlib, time; pathlib.Path({str(started)!r}).touch(); time.sleep(120)"
            begin = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                self_check.run_in_group(
                    ["xvfb-run", "-a", "-s", f"-screen 0 {SCREEN}", sys.executable, "-c", probe], timeout=6)
            self.assertLess(time.monotonic() - begin, 15)
            # xvfb-run only starts the probe once Xvfb is ready: the server was running.
            self.assertTrue(started.exists(), "the probe did not start: the test proves nothing")
        deadline = time.monotonic() + 5
        while own_xvfb() and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(own_xvfb(), [])


if __name__ == "__main__":
    unittest.main()
