"""Checkers of the Amiga tests (asm1, asm2_ocs_pixel, asm3_a500_rect), and marking archived answers again.

The reference routines are right: they must get 1. The checkers run the code; they never mark its shape.
A program that does not reach its end is reported as such, and never as “one failed assertion”.
"""
import contextlib
import csv
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bench_localllm as engine
import llb_reanalyse
from llb_database import BenchDatabase
from test_reanalyse import make_campaign
from tools import VAMOS

COUNT_BYTES = """_count_bytes:
        moveq #0,d0
.loop:  tst.b (a0)+
        beq.s .end
        addq.l #1,d0
        bra.s .loop
.end:   rts
"""

PLOT_PIXEL = """        section code,code
        xdef _plot_pixel_ocs
_plot_pixel_ocs:
        mulu #40,d1
        move.w d0,d3
        lsr.w #3,d3
        add.w d3,d1
        not.w d0
        and.w #7,d0
        moveq #0,d4
        bset d0,d4
        move.b d4,d5
        not.b d5
        lsr.w #1,d2
        bcc.s .c0
        or.b d4,(a0,d1.w)
        bra.s .p1
.c0:    and.b d5,(a0,d1.w)
.p1:    lsr.w #1,d2
        bcc.s .c1
        or.b d4,(a1,d1.w)
        bra.s .p2
.c1:    and.b d5,(a1,d1.w)
.p2:    lsr.w #1,d2
        bcc.s .c2
        or.b d4,(a2,d1.w)
        bra.s .p3
.c2:    and.b d5,(a2,d1.w)
.p3:    lsr.w #1,d2
        bcc.s .c3
        or.b d4,(a3,d1.w)
        rts
.c3:    and.b d5,(a3,d1.w)
        rts
"""

FILL_RECT = """        section code,code
        xdef _fill_rect_ocs
_fill_rect_ocs:
        cmp.w d2,d0
        bgt .out
        cmp.w d3,d1
        bgt .out
        tst.w d0
        bpl.s .a
        moveq #0,d0
.a:     tst.w d1
        bpl.s .b
        moveq #0,d1
.b:     cmp.w #319,d2
        ble.s .c
        move.w #319,d2
.c:     cmp.w #255,d3
        ble.s .d
        move.w #255,d3
.d:     cmp.w d2,d0
        bgt .out
        cmp.w d3,d1
        bgt .out
.y:     move.w d0,d5
.x:     move.w d1,d6
        mulu #40,d6
        move.w d5,d7
        lsr.w #3,d7
        add.w d7,d6
        move.w d5,d7
        not.w d7
        and.w #7,d7
        lea (a0,d6.w),a4
        bclr d7,(a4)
        btst #0,d4
        beq.s .p1
        bset d7,(a4)
.p1:    lea (a1,d6.w),a4
        bclr d7,(a4)
        btst #1,d4
        beq.s .p2
        bset d7,(a4)
.p2:    lea (a2,d6.w),a4
        bclr d7,(a4)
        btst #2,d4
        beq.s .p3
        bset d7,(a4)
.p3:    lea (a3,d6.w),a4
        bclr d7,(a4)
        btst #3,d4
        beq.s .n
        bset d7,(a4)
.n:     addq.w #1,d5
        cmp.w d2,d5
        ble.s .x
        addq.w #1,d1
        cmp.w d3,d1
        ble.s .y
.out:   rts
"""


def fenced(code):
    return "```asm\n" + code + "```"


def spaced(code):
    """Same code with a space after each comma of the operands."""
    return "\n".join(line if "section" in line else line.replace(",", ", ") for line in code.splitlines()) + "\n"


def empty_routine(name):
    return f"        section code,code\n        xdef {name}\n{name}:\n        rts\n"


@unittest.skipUnless(VAMOS, "vasm, Vamos (amitools) or a working sandbox missing")
class Asm1CheckTests(unittest.TestCase):
    def test_right_routines_score_one_whatever_their_form(self):
        indexed = "_count_bytes:\n        moveq #-1,d0\n.l:     addq.l #1,d0\n        tst.b (a0,d0.l)\n        bne.s .l\n        rts\n"
        bare_comment = COUNT_BYTES.replace("tst.b (a0)+", "tst.b (a0)+  zero byte ?")
        for code in (COUNT_BYTES, spaced(COUNT_BYTES), indexed, bare_comment):
            with self.subTest(code=code):
                score, detail = engine.asm68000_check(fenced(code))
                self.assertEqual(score, 1.0, detail)
                self.assertIn("assertions 4/4", detail)

    def test_wrong_lengths_score_zero_even_when_the_code_assembles(self):
        for change, expected in (
                (("addq.l #1,d0", "nop"), "assertions 1/4"),            # counts nothing
                (("addq.l #1,d0", "addq.b #1,d0"), "assertions 3/4"),   # counter on one byte: 300 → 44
                (("moveq #0,d0", "clr.w d0"), "assertions 0/4"),        # D0 not cleared entirely
                (("tst.b (a0)+", "move.b (a0)+,d1\n        cmp.b #0,d1\n        ble.s .end\n        tst.b d1"),
                 "assertions 3/4")):                                     # bytes >= $80 taken for negative ones
            with self.subTest(change=change):
                score, detail = engine.asm68000_check(fenced(COUNT_BYTES.replace(*change)))
                self.assertEqual(score, 0.0)
                self.assertIn(expected, detail)

    def test_refusal_names_the_first_error_and_its_line(self):
        code = COUNT_BYTES.replace("tst.b (a0)+", "jpc.s .loop")
        score, detail = engine.asm68000_check(fenced(code))
        self.assertEqual(score, 0.0)
        self.assertEqual(detail, "MC68000/Hunk assembly refused (unknown mnemonic <jpc>, line 3)")


@unittest.skipUnless(VAMOS, "vasm, Vamos (amitools) or a working sandbox missing")
class AmigaExecutionTests(unittest.TestCase):
    CASES = (
        ("pixel", engine.amiga_ocs_pixel_check, PLOT_PIXEL, "_plot_pixel_ocs", 32),
        ("rectangle", engine.amiga_a500_rect_check, FILL_RECT, "_fill_rect_ocs", 52),
    )

    def setUp(self):
        engine._VAMOS_PROBES.clear()

    def tearDown(self):
        engine._VAMOS_PROBES.clear()

    def check(self, function, code):
        return function(fenced(code))

    def test_reference_routines_pass_every_assertion(self):
        for name, function, code, _routine, count in self.CASES:
            for variant in (code, spaced(code)):
                with self.subTest(name, spaces=variant is not code):
                    score, detail = self.check(function, variant)
                    self.assertEqual(score, 1.0, detail)
                    self.assertIn(f"assertions {count}/{count}", detail)

    def test_wrong_or_empty_routines_fail_with_their_real_count(self):
        no_clear = PLOT_PIXEL.replace("and.b d5,(a0,d1.w)", "nop").replace("and.b d5,(a3,d1.w)", "nop")
        bad_clip = FILL_RECT.replace("#319", "#320")
        for function, code, expected in (
                (engine.amiga_ocs_pixel_check, no_clear, "assertions 30/32"),
                (engine.amiga_ocs_pixel_check, empty_routine("_plot_pixel_ocs"), "assertions 26/32"),
                (engine.amiga_a500_rect_check, bad_clip, "assertions 50/52"),
                (engine.amiga_a500_rect_check, empty_routine("_fill_rect_ocs"), "assertions 33/52")):
            with self.subTest(expected):
                score, detail = self.check(function, code)
                self.assertEqual(score, 0.0)
                self.assertIn(expected, detail)

    def test_crashing_or_runaway_routine_is_reported_as_such(self):
        for body, reason in (("        illegal\n", "CPU HW"),
                             ("        addq.l #4,sp\n        rts\n", "exit code")):
            with self.subTest(reason):
                code = "        section code,code\n_plot_pixel_ocs:\n" + body
                score, detail = self.check(engine.amiga_ocs_pixel_check, code)
                self.assertEqual(score, 0.0)
                self.assertIn("execution interrupted: the routine crashed", detail)
                self.assertIn(reason, detail)
                self.assertNotIn("assertions", detail)

    def test_broken_emulator_is_reported_instead_of_a_score(self):
        with mock.patch.object(engine, "VAMOS_SANDBOX_PYTHON", "/opt/amitools/bin/absent"):
            score, detail = self.check(engine.amiga_ocs_pixel_check, PLOT_PIXEL)
        self.assertEqual(score, 0.0)
        self.assertTrue(detail.startswith("Vamos engine not working ("), detail)
        self.assertNotIn("assertions", detail)

    def test_assembly_error_line_is_counted_in_the_model_code(self):
        code = PLOT_PIXEL.replace("        lsr.w #3,d3", "        jle .c0")
        score, detail = self.check(engine.amiga_ocs_pixel_check, code)
        self.assertEqual(score, 0.0)
        self.assertEqual(detail, "MC68000/Hunk assembly refused (unknown mnemonic <jle>, line 6)")


class GradeAnswerTests(unittest.TestCase):
    def test_archived_record_follows_the_live_rules(self):
        task = {"id": "t", "check": lambda answer: (1.0, f"seen {answer}")}
        self.assertEqual(engine.grade_answer(task, {"content": "<think>x</think> 42", "error": None}),
                         (1.0, "seen 42", False))
        self.assertEqual(engine.grade_answer(task, {"content": "", "done_reason": "length", "error": None}),
                         (0.0, engine.BUDGET_EXHAUSTED_DETAIL, True))
        self.assertEqual(engine.grade_answer(task, {"content": "", "error": "boom"}), (0.0, "API error", False))


def add_asm1_answers(folder):
    """Adds two asm1 answers marked 0 by an old checker: a right one, and an empty one (budget used up)."""
    records = [
        {"key": "q|fast:0.5b|asm1", "phase": "quality", "model": "fast:0.5b", "id": "asm1", "cat": "code",
         "score": 0.0, "detail": "68000 assembly refused (>        addq.l #1, d0)", "wall": 0.5,
         "eval_count": 60, "done_reason": "stop", "error": None, "tool_calls": [],
         "content": fenced(spaced(COUNT_BYTES))},
        {"key": "q|coder:3b|asm1", "phase": "quality", "model": "coder:3b", "id": "asm1", "cat": "code",
         "score": 0.0, "detail": engine.BUDGET_EXHAUSTED_DETAIL, "wall": 2.0, "eval_count": 6144,
         "done_reason": "length", "error": None, "tool_calls": [], "content": "", "budget_exhausted": True},
    ]
    with (folder / "raw.jsonl").open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@unittest.skipUnless(VAMOS, "vasm, Vamos (amitools) or a working sandbox missing")
class RegradingTests(unittest.TestCase):
    def test_only_the_named_tests_get_a_new_mark_and_the_old_one_is_kept(self):
        with tempfile.TemporaryDirectory() as root:
            folder = make_campaign(root)
            add_asm1_answers(folder)
            raw_before = (folder / "raw.jsonl").read_text(encoding="utf-8")
            result = quiet(engine.reanalyse_campaign, folder, engine.parse_weights(engine.DEFAULT_WEIGHTS),
                           app_version="9.9.9", regrade=["asm1"])
            raw_after = (folder / "raw.jsonl").read_text(encoding="utf-8")
            backup = Path(result["backup"])
            before, after = raw_before.splitlines(), raw_after.splitlines()
            self.assertEqual(len(before), len(after))
            changed = [index for index, (old, new) in enumerate(zip(before, after)) if old != new]
            self.assertEqual(len(changed), 1)
            record = json.loads(after[changed[0]])
            self.assertEqual((record["model"], record["score"]), ("fast:0.5b", 1.0))
            self.assertEqual(record["content"], json.loads(before[changed[0]])["content"])
            self.assertEqual(record["corrections"][0]["score"], 0.0)
            self.assertIn("addq.l #1, d0", record["corrections"][0]["detail"])
            self.assertEqual(record["corrections"][0]["app_version"], "9.9.9")
            self.assertEqual([change["key"] for change in result["corrections"]], ["q|fast:0.5b|asm1"])
            self.assertEqual((backup / "raw.jsonl").read_text(encoding="utf-8"), raw_before)
            # coder:3b: t0, t1 at 1 and an empty asm1 at 0; fast:0.5b: t0, t1 at 0 and asm1 now at 1.
            rows = {row[0]: row[1:] for row in csv.reader(
                (folder / "summary.csv").read_text(encoding="utf-8").splitlines()) if row}
            self.assertEqual(rows["metric"], ["coder:3b", "fast:0.5b"])
            self.assertEqual([round(float(value), 1) for value in rows["code_pct"]], [66.7, 33.3])
            state = json.loads((folder / "run_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["reanalyses"][-1]["regraded"], {"tests": ["asm1"], "changed": 1})

    def test_unknown_test_is_refused_without_touching_files(self):
        with tempfile.TemporaryDirectory() as root:
            folder = make_campaign(root)
            before = {path.name: path.read_bytes() for path in folder.iterdir()}
            with self.assertRaisesRegex(ValueError, "unknown test"):
                quiet(engine.reanalyse_campaign, folder, engine.parse_weights(engine.DEFAULT_WEIGHTS),
                      regrade=["asm9"])
            self.assertEqual({path.name: path.read_bytes() for path in folder.iterdir()}, before)

    def test_script_reports_the_new_mark_in_the_history(self):
        with tempfile.TemporaryDirectory() as root:
            folder = make_campaign(root)
            add_asm1_answers(folder)
            database_path = Path(root) / "history.sqlite3"
            BenchDatabase(database_path).record_folder(folder, "1.8.0", engine_version=engine.ENGINE_VERSION)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = llb_reanalyse.main(["--database", str(database_path), "--regrade", "asm1"])
            self.assertEqual(status, 0)
            self.assertIn("answers whose mark changed: 1", output.getvalue())
            self.assertIn("fast:0.5b · asm1: 0.00 → 1.00 (68000 · string length", output.getvalue())
            with sqlite3.connect(database_path) as db:
                tests = dict(db.execute("SELECT record_key, score FROM benchmark_test_results "
                                        "WHERE test_id='asm1'"))
                code = dict(db.execute("SELECT model_name, code_pct FROM benchmark_results"))
                payload = json.loads(db.execute("SELECT payload_json FROM benchmark_test_results "
                                                "WHERE record_key='q|fast:0.5b|asm1'").fetchone()[0])
            self.assertEqual(tests, {"q|fast:0.5b|asm1": 1.0, "q|coder:3b|asm1": 0.0})
            self.assertAlmostEqual(code["fast:0.5b"], 100 / 3, places=1)
            self.assertEqual(payload["corrections"][0]["score"], 0.0)


if __name__ == "__main__":
    unittest.main()
