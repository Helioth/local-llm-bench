"""The five scores and the final score, shared by the engine, the history and the interface.

No overlap and no omission: each test counts in a single score, code, quality, reasoning or
instructions. Speed does not come from the tests, but from four measurements.

All scores go from 0 to 100 and depend only on the measured model, never on the other models of the
campaign: they can be compared from one campaign to another, on the same machine and with the same
version of the test engine.
"""
from __future__ import annotations

# Scores of the final score, in the order of the --weights option of the engine and of the Summary columns.
SCORE_LABELS = {"code": "Code", "quality": "Quality", "reasoning": "Reasoning",
                "following": "Instructions", "speed": "Speed"}
SCORE_KEYS = tuple(SCORE_LABELS)
DEFAULT_WEIGHTS = "50,10,10,10,20"
FINAL_WEIGHTS = tuple(float(value) / 100 for value in DEFAULT_WEIGHTS.split(","))

# Test categories of each score; a score is the plain average of its tests.
SCORE_CATEGORIES = {
    "code": ("code",),
    "quality": ("knowledge", "language/domain", "honesty"),
    "reasoning": ("maths", "logic"),
    "following": ("instructions", "extraction", "long_context"),
}

# Reference values of the speed score: a measurement that reaches its own is worth 100.
REFERENCE_GEN_TPS = 50.0       # generation, tokens/s
REFERENCE_PROMPT_TPS = 100.0   # prompt reading, tokens/s
REFERENCE_TTFT_S = 0.5         # time to the first token, s
REFERENCE_ANSWER_S = 5.0       # median time of a complete answer, s
SPEED_GAP_LIMIT = 0.10         # gap between the two passes above which the measurement should be checked

FINAL_FORMULA = " + ".join(
    f"{100 * weight:.0f}% {label}" for weight, label in zip(FINAL_WEIGHTS, SCORE_LABELS.values()))
SCORE_FORMULAS = {
    "code": (
        "average of the 13 programming tests: 7 in Python, 1 in Bash, 3 in MC68000/Amiga OCS and 2 in Fortran 90"
    ),
    "quality": (
        "average of the 27 knowledge tests: 18 questions of general and technical knowledge, "
        "7 on language and financial compliance, 2 on honesty (not inventing an unknown fact)"
    ),
    "reasoning": "average of the 17 reasoning tests: 10 in maths and 7 in logic",
    "following": (
        "average of the 19 tests on following a precise request: 11 on instructions (format, length, "
        "forbidden words, tool call), 2 on data extraction and 6 on searching a long text"
    ),
    "speed": (
        "average of four measurements, each marked from 0 to 100 against a fixed reference: "
        "generation (100 = 50 tok/s), prompt reading (100 = 100 tok/s), "
        "first token (100 = 0.5 s) and complete answer (100 = 5 s, median time)"
    ),
}


def score_of_category(category):
    """Score in which this category of tests counts, or None if it is unknown."""
    return next((key for key, group in SCORE_CATEGORIES.items() if category in group), None)


def test_scores(results):
    """Scores drawn from the tests, from 0 to 100, from pairs (category, mark from 0 to 1).

    A score without any marked test is None.
    """
    marks = {key: [] for key in SCORE_CATEGORIES}
    for category, mark in results:
        key = score_of_category(category)
        if key is not None and mark is not None:
            marks[key].append(mark)
    return {key: 100.0 * sum(values) / len(values) if values else None for key, values in marks.items()}


def speed_score(gen_tps=None, prompt_tps=None, ttft_s=None, answer_s=None):
    """Speed score from 0 to 100, or None without any measurement.

    The time of a complete answer penalises long thinking, which the rate alone does not see.
    A missing measurement is ignored; a measurement better than its reference is capped at 100.
    """
    ratios = []
    for value, reference in ((gen_tps, REFERENCE_GEN_TPS), (prompt_tps, REFERENCE_PROMPT_TPS)):
        if value:
            ratios.append(min(1.0, float(value) / reference))
    for value, reference in ((ttft_s, REFERENCE_TTFT_S), (answer_s, REFERENCE_ANSWER_S)):
        if value:
            ratios.append(min(1.0, reference / float(value)))
    return 100.0 * sum(ratios) / len(ratios) if ratios else None


def final_score(scores, weights=FINAL_WEIGHTS):
    """Weighted average of the five scores (dictionary by key), or None if one of them is missing."""
    values = [scores.get(key) for key in SCORE_KEYS]
    if any(value is None for value in values):
        return None
    return sum(weight * float(value) for weight, value in zip(weights, values))


def ungraded_text(count):
    """Remark on the tests that a missing checker could not mark."""
    return (f"{count} test{'s' if count > 1 else ''} not marked because a checking tool is missing: install it, "
            "then run llb_reanalyse.py --regrade all")
