"""Memory of the machine: read from the system, never written down for one computer."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import llb_machine as lm  # noqa: E402


class MachineTest(unittest.TestCase):
    def machine(self, meminfo, vram=()):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "meminfo").write_text(meminfo, encoding="utf-8")
            (root / "cpuinfo").write_text("processor\t: 0\nmodel name\t: Example  CPU @ 2.0GHz\n", encoding="utf-8")
            for number, size in enumerate(vram):
                device = root / f"card{number}" / "device"
                device.mkdir(parents=True)
                (device / "mem_info_vram_total").write_text(f"{size}\n", encoding="ascii")
            with mock.patch.object(lm.shutil, "which", return_value=None):
                return lm.read_machine(root / "meminfo", root / "cpuinfo", root)

    def test_values_of_the_system(self):
        machine = self.machine("MemTotal:       64000000 kB\nMemFree: 1 kB\nSwapTotal:       2000000 kB\n")
        self.assertAlmostEqual(machine.ram_gb, 65.536)
        self.assertAlmostEqual(machine.total_gb, 67.584)
        self.assertEqual((machine.vram_gb, machine.cpu), (0.0, "Example CPU @ 2.0GHz"))
        self.assertEqual(machine.memory_text(), "65.5 GB of RAM and 2.0 GB of swap")

    def test_a_graphics_card_adds_its_memory_but_not_an_integrated_chip(self):
        meminfo = "MemTotal: 16000000 kB\nSwapTotal: 0 kB\n"
        self.assertAlmostEqual(self.machine(meminfo, [17179869184]).fast_gb, 16.384 + 17.179869184)
        self.assertEqual(self.machine(meminfo, [536870912]).vram_gb, 0.0)
        self.assertEqual(self.machine(meminfo).memory_text(), "16.4 GB of RAM and no swap")

    def test_nvidia_smi(self):
        answer = mock.Mock(returncode=0, stdout="24576\n8192\n")
        with mock.patch.object(lm.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(lm.subprocess, "run", return_value=answer):
            self.assertAlmostEqual(lm._nvidia_vram(), 34.36, places=2)
            answer.returncode = 9
            self.assertEqual(lm._nvidia_vram(), 0.0)

    def test_the_same_model_gets_another_advice_on_another_machine(self):
        small, large = lm.Machine(8.0, 2.0), lm.Machine(64.0, 0.0)
        self.assertEqual([lm.fit(size, small) for size in (5, 9, 20)], [lm.FITS, lm.SWAPS, lm.TOO_BIG])
        self.assertEqual([lm.fit(size, large) for size in (5, 9, 20)], [lm.FITS] * 3)
        self.assertIn("Too big for this machine", lm.advice(20, small))
        self.assertIn("8.0 GB of RAM and 2.0 GB of swap", lm.advice(9, small))
        self.assertEqual(lm.advice(20, large), "Fits in the memory of this machine: about 20.0 GB out of 64.0 GB.")

    def test_nothing_is_claimed_without_a_measurement(self):
        unknown = self.machine("garbage")
        self.assertIsNone(unknown.total_gb)
        self.assertEqual((lm.fit(5, unknown), lm.advice(5, unknown)), (None, ""))
        self.assertEqual((lm.fit(None, lm.Machine(8.0)), lm.fit(0, lm.Machine(8.0))), (None, None))


if __name__ == "__main__":
    unittest.main()
