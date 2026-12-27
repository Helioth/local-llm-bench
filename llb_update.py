"""Update from GitHub: what happened, and whether the application must be restarted.

Three states are compared: the running program, the files on the disk and the published version. Each
result therefore says without ambiguity whether an update was installed and whether a restart is
needed, even when the files changed without going through this button.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

NOTHING_CHANGED = "Nothing was changed."
NO_RESTART = "No restart needed."
DATA_KEPT = "The history and the benchmark results are kept."


@dataclass(frozen=True)
class UpdateOutcome:
    title: str
    body: str
    failed: bool = False


def program_fingerprint(root: Path) -> str:
    """Fingerprint of the program on the disk; taken at startup, it is that of the running program."""
    digest = hashlib.sha256()
    for path in sorted([*Path(root).glob("llb_*.py"), *Path(root).glob("bench_localllm.py")]):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def _version(source: str) -> str:
    match = re.search(r'^APP_VERSION = "([^"]+)"$', source, re.M)
    return match.group(1) if match else "unknown"


def update_from_github(root: Path, running_version: str, running_fingerprint: str) -> UpdateOutcome:
    """Installs the published version if it is newer and if no local file was modified."""
    root = Path(root)

    def git(*args, timeout=15):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=timeout)

    def installed_version():
        return _version((root / "llb_app.py").read_text(encoding="utf-8"))

    def restart_needed():
        return program_fingerprint(root) != running_fingerprint

    def restart_line():
        if not restart_needed():
            return NO_RESTART
        installed = installed_version()
        if installed == running_version:
            return ("Restart the application: its files have changed since it was opened, "
                    "and the previous program is still running.")
        return (f"Restart the application: version {installed} is installed, "
                f"but {running_version} is still running.")

    def not_installed(title, reason):
        return UpdateOutcome(title, f"{reason}\n\n{NOTHING_CHANGED} {restart_line()}", failed=True)

    def up_to_date(detail):
        title = "No update available"
        if restart_needed():
            title += ", but a restart is needed"
        return UpdateOutcome(title, f"{detail}\n\n{restart_line()}")

    if not (root / ".git").exists():
        return not_installed("Built-in update unavailable",
                             "This installation does not come from a Git clone: download the latest version from GitHub.")
    try:
        fetch = git("fetch", "--prune", "origin", timeout=90)
        if fetch.returncode:
            return not_installed("Could not check for updates",
                                 "GitHub could not be reached: " + (fetch.stderr.strip() or "unknown error."))
        branch = git("branch", "--show-current").stdout.strip() or "main"
        published = f"origin/{branch}"
        remote, local = git("rev-parse", published), git("rev-parse", "HEAD")
        # A file added next to LLB (notes, backup) prevents nothing: Git itself refuses the update, without
        # writing anything, if it brings a file of the same name.
        status = git("status", "--porcelain", "--untracked-files=no")
        for command, problem in ((remote, f"The branch {published} does not exist on GitHub."),
                                 (local, "The installed version is unreadable."),
                                 (status, "The local changes could not be checked.")):
            if command.returncode:
                return not_installed("Could not check for updates", problem + " " + command.stderr.strip())
        changed = [line[3:] for line in status.stdout.splitlines()]
        remote_hash, local_hash = remote.stdout.strip(), local.stdout.strip()

        installed = installed_version()
        if remote_hash == local_hash or not git("merge-base", "--is-ancestor", remote_hash, local_hash).returncode:
            detail = f"You already have the latest version published on GitHub ({installed})."
            if remote_hash != local_hash:
                detail = f"Your version ({installed}) is ahead of GitHub: it contains unpublished commits."
            elif changed:
                detail = (f"GitHub offers nothing newer than your version ({installed}). It also contains "
                          f"unpublished local changes ({_names(changed)}).")
            return up_to_date(detail)

        newer = f"Version {_version(git('show', f'{published}:llb_app.py').stdout)} is published on GitHub"
        if git("merge-base", "--is-ancestor", local_hash, remote_hash).returncode:
            return not_installed("Update available, but not installed",
                                 f"{newer}, but your copy also contains commits that are not there. "
                                 "The two must be merged by hand with Git.")
        if changed:
            return not_installed("Update available, but not installed",
                                 f"{newer}, but files of the application were modified on this computer "
                                 f"({_names(changed)}). Save these changes with Git or undo them, "
                                 "then check for updates again.")
        merge = git("merge", "--ff-only", published, timeout=90)
        if merge.returncode:
            return not_installed("Update available, but not installed",
                                 f"{newer}, but Git refused to install it: {merge.stderr.strip()}")
    except (OSError, subprocess.SubprocessError) as exc:
        reason = "GitHub does not answer (timeout)." if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        return UpdateOutcome("Could not check for updates", f"{reason}\n\n{restart_line()}", failed=True)

    # From here on, the new files are in place: a failure of the launcher does not undo the update.
    launcher = ""
    try:
        install = subprocess.run(["bash", str(root / "install.sh")], cwd=root,
                                 capture_output=True, text=True, timeout=60)
        if install.returncode:
            launcher = install.stderr.strip() or install.stdout.strip() or "unknown error"
    except (OSError, subprocess.SubprocessError) as exc:
        launcher = str(exc)
    if launcher:
        launcher = f"\n\nThe menu entry could not be installed again: {launcher}"
    if not restart_needed():
        return UpdateOutcome("Update installed, no restart needed",
                             f"The program itself has not changed (documentation or tests only). {NO_RESTART}{launcher}")
    new_version = installed_version()
    change = (f"Version {running_version} → {new_version}." if new_version != running_version
              else f"The program has changed, without a new version number ({new_version}).")
    return UpdateOutcome("Update installed: restart the application",
                         f"{change} Close LLB and open it again to use it; until then, the previous program "
                         f"keeps running.\n\n{DATA_KEPT}{launcher}")


def _names(paths: list[str], shown: int = 4) -> str:
    """First modified files, then the number of the others."""
    names = ", ".join(paths[:shown])
    return names + (f" and {len(paths) - shown} more" if len(paths) > shown else "")
