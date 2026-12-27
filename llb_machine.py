#!/usr/bin/env python3
"""Memory, graphics cards and processor of this machine, read each time they are needed.

Nothing here is written down for one computer: the catalogue, its advice and the warnings before an
installation use the values of the machine on which the application runs. Sizes are in decimal
gigabytes, like those of the Ollama catalogue. Standard library only.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MEMINFO = "/proc/meminfo"
CPUINFO = "/proc/cpuinfo"
DRM = "/sys/class/drm"

FITS, SWAPS, TOO_BIG = "fits", "swaps", "too_big"


@dataclass(frozen=True)
class Machine:
    """A value the system does not give is None (ram_gb) or 0 (no swap, no dedicated video memory)."""

    ram_gb: float | None = None
    swap_gb: float = 0.0
    vram_gb: float = 0.0
    cpu: str = ""
    threads: int = 0

    @property
    def fast_gb(self):
        """Memory in which a model runs at full speed: RAM and dedicated video memory."""
        return None if self.ram_gb is None else self.ram_gb + self.vram_gb

    @property
    def total_gb(self):
        """Beyond this, a model cannot be loaded: RAM, video memory and swap."""
        return None if self.ram_gb is None else self.fast_gb + self.swap_gb

    def memory_text(self):
        """“16.4 GB of RAM, 8.0 GB of video memory and 8.6 GB of swap”."""
        if self.ram_gb is None:
            return "memory unknown"
        parts = [f"{self.ram_gb:.1f} GB of RAM"]
        if self.vram_gb:
            parts.append(f"{self.vram_gb:.1f} GB of video memory")
        parts.append(f"{self.swap_gb:.1f} GB of swap" if self.swap_gb else "no swap")
        return ", ".join(parts[:-1]) + " and " + parts[-1]


def _memory(path):
    """(RAM, swap) in decimal GB, or (None, 0)."""
    values = {}
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "SwapTotal"):
                values[key] = int(rest.split()[0]) * 1024 / 1e9
    except (OSError, ValueError, IndexError):
        return None, 0.0
    return values.get("MemTotal"), values.get("SwapTotal", 0.0)


def _nvidia_vram():
    """Video memory of the NVIDIA cards, in decimal GB (0 without nvidia-smi)."""
    if not shutil.which("nvidia-smi"):
        return 0.0
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5)
        return sum(float(line) * 1024 * 1024 / 1e9 for line in done.stdout.split() if line.strip()) if done.returncode == 0 else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def _amd_vram(folder):
    """Dedicated memory of the AMD cards, in decimal GB, from the amdgpu driver.

    Below 2 GB it is the share of the RAM reserved for an integrated chip, not a card of its own.
    """
    total = 0.0
    for path in sorted(Path(folder).glob("card[0-9]*/device/mem_info_vram_total")):
        try:
            size = int(path.read_text(encoding="ascii")) / 1e9
        except (OSError, ValueError):
            continue
        if size >= 2:
            total += size
    return total


def _processor(path):
    try:
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key.strip() in ("model name", "Model", "Hardware") and value.strip():
                return " ".join(value.split())
    except OSError:
        pass
    return ""


def read_machine(meminfo=MEMINFO, cpuinfo=CPUINFO, drm=DRM):
    """The machine as it is now (a swap file may have been added since the last reading)."""
    ram, swap = _memory(meminfo)
    return Machine(ram, swap, _nvidia_vram() + _amd_vram(drm), _processor(cpuinfo), os.cpu_count() or 0)


def fit(needed_gb, machine):
    """FITS, SWAPS (slow, on the edge) or TOO_BIG for a model that needs ``needed_gb``; None if unknown."""
    try:
        needed_gb = float(needed_gb)
    except (TypeError, ValueError):
        return None
    if machine.ram_gb is None or needed_gb <= 0:
        return None
    if needed_gb > machine.total_gb:
        return TOO_BIG
    return SWAPS if needed_gb > machine.fast_gb else FITS


def advice(needed_gb, machine):
    """One sentence on what this machine can do with the model, or ""."""
    verdict = fit(needed_gb, machine)
    if verdict is None:
        return ""
    needed = f"about {float(needed_gb):.1f} GB"
    if verdict == TOO_BIG:
        return f"Too big for this machine: it needs {needed}, more than the {machine.total_gb:.1f} GB available in all " \
               f"({machine.memory_text()})."
    if verdict == SWAPS:
        return f"At the limit of this machine: it needs {needed} and would use the swap, hence very slow answers " \
               f"({machine.memory_text()})."
    return f"Fits in the memory of this machine: {needed} out of {machine.fast_gb:.1f} GB."


if __name__ == "__main__":
    found = read_machine()
    print(f"{found.cpu or 'Unknown processor'}, {found.threads} threads; {found.memory_text()}")
