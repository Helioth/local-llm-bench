"""Shared guard of the GTK probes: never any synthetic data in the real profile."""
from __future__ import annotations

import os
import pwd
from pathlib import Path


def require_isolated_home(probe_name: str) -> None:
    """Refuses to run if HOME is the real personal folder of the user.

    The probes write synthetic campaigns, an SQLite database and preferences.
    self_check.py starts them with a temporary HOME; started directly from the
    repository they would pollute the real history (~/.local/state/llb/history.sqlite3).
    """
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    if Path.home().resolve() == real_home:
        raise SystemExit(
            f"{probe_name} writes synthetic data: start it through self_check.py, "
            "or with a temporary HOME (HOME=$(mktemp -d) xvfb-run -a python3 ...)."
        )
