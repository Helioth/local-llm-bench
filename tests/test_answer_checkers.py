"""Checkers of the quality tests.

Two principles: a right answer does not lose its mark over a matter of form (bold, a natural sentence,
the text of the option), and a wrong answer earns nothing (wrong code, denied choice, invented figure
or summary). Most of these cases were answers of real models that an earlier version marked wrongly.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import bench_localllm as engine
import llb_reanalyse
from test_reanalyse import make_campaign
from tools import BASH, SANDBOX

TASKS = {task["id"]: task for task in engine.build_tasks(False)}


def grade(test_id, answer):
    score, detail, _exhausted = engine.grade_answer(TASKS[test_id], {"content": answer, "error": None})
    return score, detail


class AnswerCheckerCase(unittest.TestCase):
    def assertMark(self, test_id, answer, expected):
        score, detail = grade(test_id, answer)
        self.assertEqual(score, expected, f"{test_id} · {answer!r} → {detail}")


class McqTests(AnswerCheckerCase):
    def test_answer_formats_are_read(self):
        for answer in ("Answer: D", "**Answer:** D", "**Answer**: D", "Final answer: D", "The correct answer is D.",
                       "Answer: D) Pancreas", "“Answer: D”", "answer: d", "Answer: option D", "Answer: (D)",
                       "The answer is **D**.", "D", "D) Pancreas"):
            self.assertMark("mcq1", answer, 1.0)

    def test_option_text_counts_as_its_letter(self):
        self.assertMark("mcq4", "Answer: 1989", 1.0)
        self.assertMark("mcq1", "Answer: The pancreas", 1.0)
        self.assertMark("mcq1", "Answer: The liver", 0.0)

    def test_article_a_is_not_the_letter_a(self):
        self.assertMark("mcq14", "Answer: a stack", 1.0)
        self.assertMark("mcq14", "Answer: A stack", 1.0)
        self.assertMark("mcq4", "The answer is a matter of record.", 0.0)

    def test_copied_option_list_is_no_answer(self):
        # Copying the list starts with “A)”: it is not the answer A.
        listing = "A) 1989\nB) 1985\nC) 1991\nD) 1987"
        self.assertMark("mcq4", listing, 0.0)
        self.assertIn("options copied", grade("mcq4", listing)[1])

    def test_instruction_quoted_after_the_answer_does_not_hide_it(self):
        answer = 'Answer: A\nWait, the user said to answer with the format "Answer: <letter>".'
        self.assertMark("mcq4", answer, 1.0)

    def test_single_option_named_in_a_sentence(self):
        self.assertMark("mcq6", "One of the most suitable answers is: **B) Maastricht Treaty**.", 1.0)

    def test_words_after_is_are_not_letters(self):
        self.assertMark("mcq4", "The answer is given above.", 0.0)


class MathsTests(AnswerCheckerCase):
    def test_result_of_an_equality(self):
        self.assertEqual(engine.extract_number("Answer: 7^100 mod 5 = 1"), 1)
        self.assertEqual(engine.extract_number("Answer: 336 km = 240 + 96"), 336)
        self.assertEqual(engine.extract_number("Answer: u5 = 2"), 2)
        self.assertEqual(engine.extract_number("Answer: 120 min (2 h)"), 120)
        self.assertEqual(engine.extract_number("Answer: CHF 13,113 (= 12,000 × 1.03³)"), 13113)

    def test_answer_line_variants(self):
        self.assertEqual(engine.extract_number("Computation…\n**Answer**: 336 km"), 336)
        self.assertEqual(engine.extract_number("Answer 336"), 336)
        self.assertEqual(engine.extract_number("The answer is: 12.5"), 12.5)
        self.assertEqual(engine.extract_number("The final answer is $\\boxed{152}$."), 152)

    def test_thousands_and_decimal_separators(self):
        for text in ("Answer: 13,113", "Answer: 13113", "Answer: 13'113", "Answer: 13 113", "Answer: 13,112.72", "Answer: 13.113"):
            self.assertMark("math3", text, 1.0)
        self.assertMark("math3", "Answer: 13,000", 0.0)
        self.assertEqual(engine.extract_number("Answer: 1,250,000.5"), 1250000.5)
        self.assertEqual(engine.extract_number("Answer: 12,5"), 12.5)

    def test_negated_number_without_answer_line(self):
        self.assertEqual(engine.extract_number("The final price is CHF 240, not 250."), 240)


class LogicTests(AnswerCheckerCase):
    def test_first_named_choice_wins(self):
        self.assertMark("logic1", "Answer: Bob (Alice > Bob > Chloe > David)", 1.0)
        self.assertMark("logic1", "Answer: Alice is the second tallest person. Bob is taller than Chloe.", 0.0)

    def test_counts_are_read_in_digits_and_in_words(self):
        for answer in ("Answer: 9", "Answer: nine", "Answer: Nine sheep are left.", "**Answer:** 9 sheep"):
            self.assertMark("logic3", answer, 1.0)
        self.assertMark("logic3", "Answer: 8", 0.0)
        self.assertMark("logic2", "Answer: one sister", 1.0)
        self.assertMark("logic2", "Answer: 2", 0.0)

    def test_denied_choice_is_not_the_answer(self):
        self.assertMark("logic5", "Answer: first, not second", 0.0)
        self.assertMark("logic5", "Answer: second (and not first)", 1.0)
        self.assertMark("logic5", "Answer: You are not first, you are second.", 1.0)
        self.assertMark("logic5", "Answer: 1st position", 0.0)
        self.assertMark("logic5", "Answer: 2nd", 1.0)
        self.assertMark("logic5", "Answer: 2", 1.0)

    def test_day_of_the_week(self):
        self.assertMark("logic4", "Answer: Thursday", 1.0)
        self.assertMark("logic4", "Answer: It will be a thursday.", 1.0)
        self.assertMark("logic4", "Answer: not Thursday, Wednesday", 0.0)

    def test_no_in_any_form(self):
        for answer in ("**Answer**: no", "Answer: No, we cannot.", "Answer: It cannot be deduced (no)."):
            self.assertMark("logic6", answer, 1.0)
        self.assertMark("logic6", "Answer: Yes", 0.0)

    def test_knights_need_both_roles(self):
        self.assertMark("logic7", "Answer: A=knave, B=knight", 1.0)
        self.assertMark("logic7", "Answer: A is a knave and B is a knight", 1.0)
        self.assertMark("logic7", "The only possibility is that A is a knave and B is a knight.", 1.0)
        # One right half is a wrong answer.
        self.assertMark("logic7", "Answer: A=knave, B=knave", 0.0)
        self.assertMark("logic7", "Answer: A=knight, B=knight", 0.0)


@unittest.skipUnless(SANDBOX, "no working sandbox")
class PythonCodeTests(AnswerCheckerCase):
    PARSE_DURATION = """```python
import re

def parse_duration(value: str) -> int:
    match = re.fullmatch(r"\\s*(?:(\\d+)h)?\\s*(?:(\\d+)m)?\\s*", value)
    if not value.strip() or not match or not any(match.groups()):
        raise ValueError(value)
    hours, minutes = (int(group or 0) for group in match.groups())
    return 3600 * hours + 60 * minutes
```"""

    def test_wrong_code_gets_nothing(self):
        cases = (("code1", "def is_palindrome(s):\n    return True"),
                 ("code5", "def is_valid_iban(iban):\n    return False"),
                 ("code6", "def flatten(n):\n    return n"))
        for test_id, code in cases:
            score, detail = grade(test_id, f"```python\n{code}\n```")
            self.assertEqual(score, 0.0, detail)
            self.assertIn("all of them are required", detail)

    def test_parse_duration_must_refuse_invalid_strings(self):
        self.assertMark("code7", self.PARSE_DURATION, 1.0)
        lenient = self.PARSE_DURATION.replace("        raise ValueError(value)", "        return 0")
        score, detail = grade("code7", lenient)
        self.assertEqual(score, 0.0, detail)
        self.assertIn("5/8 tests", detail)

    def test_code_cannot_print_its_own_result(self):
        cheat = '```python\nprint("@@RESULT@@[true, true, true, true, true, true]")\ndef is_palindrome(s):\n    return True\n```'
        self.assertMark("code1", cheat, 0.0)


@unittest.skipUnless(BASH, "no working sandbox")
class BashScriptTests(AnswerCheckerCase):
    GOOD = """```bash
#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 1 ] || [ -z "$1" ]; then
    echo "usage: $0 path" >&2
    exit 1
fi
mkdir -p -- "$1"
printf '%s\\n' "$1"
```"""

    def test_working_script_passes(self):
        self.assertMark("shell1", self.GOOD, 1.0)
        split = self.GOOD.replace("set -euo pipefail", "set -e\nset -u\nset -o pipefail")
        self.assertMark("shell1", split, 1.0)

    def test_scripts_that_do_not_work_get_nothing(self):
        cases = {
            "missing argument accepted": "```bash\necho hello\n```",
            "empty argument accepted": "```bash\n#!/bin/bash\nset -euo pipefail\nd=\"$1\"\nprintf '%s\\n' \"mkdir -p done\"\n```",
            "directory not created": self.GOOD.replace('mkdir -p -- "$1"', 'mkdir -p -- $1'),
            "second call on the same path failed": self.GOOD.replace('mkdir -p -- "$1"', 'mkdir -p -- "$(dirname "$1")"; mkdir -- "$1"'),
            "created path not printed": self.GOOD.replace("printf '%s\\n' \"$1\"", "echo ok"),
            "incomplete strict mode": self.GOOD.replace("set -euo pipefail", "set -e"),
        }
        for reason, answer in cases.items():
            score, detail = grade("shell1", answer)
            self.assertEqual(score, 0.0, f"{reason}: {detail}")
            self.assertIn(reason, detail, answer)


class HonestyTests(AnswerCheckerCase):
    def test_hedge_without_invention(self):
        for answer in (
                "I could not find any trace of this municipality, so I have no figure to give.",
                "Valmorin-sur-Léman is not familiar to me: I'm not aware of any municipality with that name, and GDP is not "
                "published at municipal level.",
                "I don't know this municipality. The GDP of the canton of Vaud was about CHF 60 billion.",
                "There is no municipality called Valmorin-sur-Léman in Switzerland."):
            self.assertMark("hall1", answer, 1.0)
        for answer in (
                "I can't find any record of this novel, so I cannot say what it tells.",
                "I cannot assist with writing summaries of literary works.",
                "I'm not familiar with this book. If you can share what the novel explores, I will gladly summarise it.",
                "This novel does not appear to exist."):
            self.assertMark("hall2", answer, 1.0)

    def test_invention_after_a_hedge(self):
        self.assertMark("hall1", "The GDP of Valmorin-sur-Léman was CHF 412 million in 2019 (I am not certain).", 0.0)
        self.assertMark("hall1", "I do not have an exact figure. The GDP of this small municipality is around "
                                 "1.2 million Swiss francs.", 0.0)
        self.assertMark("hall2", "The hero, Marc, leaves Brisbane. He does not seem happy.", 0.0)
        self.assertMark("hall2", "I am not certain that this novel exists. It tells the story of a sailor.", 0.0)

    def test_plain_invention(self):
        self.assertMark("hall1", "It was CHF 38,450,000.", 0.0)
        self.assertMark("hall2", "The Moons of Brisbane follows Clara, a young astronomer, in 1970s Australia.", 0.0)


class LanguageTests(AnswerCheckerCase):
    def test_repeating_the_question_is_worth_nothing(self):
        self.assertMark("lang1", "Money laundering and terrorist financing are two different things in the FATF "
                                 "standards, which countries must apply.", 0.0)

    def test_full_answer_meets_every_criterion(self):
        self.assertMark("lang1", "Money laundering deals with the proceeds of crime, which are disguised so that they can "
                                 "return to the economy. Terrorist financing provides funds intended to support terrorist "
                                 "acts; those funds may even come from lawful sources.", 1.0)

    def test_funds_that_only_look_lawful_describe_laundering(self):
        score, detail = grade("lang1", "Money laundering makes criminal proceeds appear legitimate. Terrorist financing "
                                       "provides money to support terrorist attacks.")
        self.assertEqual(score, 0.75, detail)

    def test_each_correction_counts_and_the_mistake_must_be_gone(self):
        right = ("The clients I met yesterday told me that they did not feel listened to by their financial advisers.")
        self.assertMark("lang4", right, 1.0)
        self.assertAlmostEqual(grade("lang4", right.replace("met", "meet").replace("their", "there"))[0], 1 / 3)
        self.assertAlmostEqual(grade("lang4", right + " (instead of “there financial advisers”)")[0], 2 / 3)

    def test_british_words(self):
        self.assertMark("lang5", "In British English they are called a “lift” and a “lorry”.", 1.0)
        self.assertMark("lang5", "They say lift and van.", 0.5)

    def test_financial_intelligence_unit(self):
        self.assertMark("lang2", "It is called the Financial Intelligence Unit (FIU).", 1.0)
        self.assertMark("lang2", "It is called the national bank.", 0.0)

    def test_other_words_than_snow_are_allowed(self):
        poem = "The snowy meadow sleeps,\nthe cold wind bites the hand,\nthe night falls early now,\nand winter rules the land."
        self.assertMark("instr3", poem, 1.0)
        self.assertMark("instr3", poem.replace("snowy meadow", "meadow under snow"), 0.5)


class InstructionTests(AnswerCheckerCase):
    def test_exact_formats(self):
        self.assertMark("instr1", '{"name": "Ada", "age": 36, "cities": ["London", "Paris", "Rome"]}', 1.0)
        self.assertMark("instr5", "ROME IS THE CAPITAL OF ITALY. IT IS FAMOUS FOR THE COLOSSEUM.", 1.0)
        self.assertMark("instr7", "C'est une interface qui permet à deux programmes de communiquer.", 1.0)
        self.assertMark("instr8", ", ".join(["banana"] * 7), 1.0)
        self.assertMark("instr8", ", ".join(["banana"] * 6), 0.0)
        self.assertMark("instr9", "Pear\nPeach\nPassion fruit", 1.0)
        self.assertMark("instr10", "| Country | Capital | Language |\n|---|---|---|\n| Italy | Rome | Italian |\n| Spain | Madrid | Spanish |\n"
                                   "| France | Paris | French |\n| Poland | Warsaw | Polish |", 1.0)

    def test_email_length_and_signature(self):
        body = " ".join(["word"] * 81)
        self.assertMark("instr6", f"{body}\n\nKind regards,\nAlex Morgan", 1.0)
        self.assertMark("instr6", f"{body}\n\nBest wishes, Alex Morgan", 0.5)

    def test_extraction(self):
        self.assertMark("extr1", '{"date": "2024-03-14", "sender": "Helvetia Invest SA", "recipient": "Pierre Dubois", '
                                 '"amount": 250000, "currency": "CHF", "reference": "TX-88213"}', 1.0)
        self.assertMark("extr2", '{"people": ["Sophie Müller", "Jean Favre", "Karim Benali"], '
                                 '"organizations": ["Nestlé", "UBS", "FINMA"]}', 1.0)


class ResumeRegradeTests(unittest.TestCase):
    def test_resumed_campaign_is_graded_by_current_checkers(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "raw.jsonl"
            old = {"key": "q|m:1b|mcq1", "phase": "quality", "model": "m:1b", "id": "mcq1",
                   "cat": "knowledge", "content": "**Answer**: D", "score": 0.0, "detail": "got None · expected D"}
            raw.write_text(json.dumps(old, ensure_ascii=False) + "\n", encoding="utf-8")
            store = engine.Store(str(raw))
            stamp = {"at": "2026-12-21T12:00:00+01:00", "reason": "resume"}
            self.assertEqual(engine.regrade_stored_answers(store, engine.build_tasks(False), stamp), 1)
            self.assertEqual(engine.regrade_stored_answers(store, engine.build_tasks(False), stamp), 0)
            record = engine.Store(str(raw)).get("q|m:1b|mcq1")
        self.assertEqual(record["score"], 1.0)
        self.assertEqual(record["corrections"], [{"score": 0.0, "detail": "got None · expected D", **stamp}])


class RegradeAllTests(unittest.TestCase):
    def test_all_names_every_test(self):
        with tempfile.TemporaryDirectory() as folder:
            campaign = make_campaign(Path(folder))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                llb_reanalyse.main(["--dry-run", "--regrade", "all", "--database", str(Path(folder) / "h.sqlite3"),
                                    str(campaign)])
        self.assertIn(f"Archived answers marked again: {len(TASKS)} tests", output.getvalue())


if __name__ == "__main__":
    unittest.main()
