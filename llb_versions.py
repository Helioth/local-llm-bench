"""Independent semantic versions for the application and benchmark protocol.

Bump ENGINE_VERSION only when prompts, task definitions, scoring criteria,
measurement procedures, or statistical calculations change. UI and storage
changes alone must not invalidate benchmark results. The scores (llb_scoring.py)
only group and weight archived marks and measurements, and are recomputed for
every campaign when the history is opened: regrouping them does not bump
ENGINE_VERSION while each test keeps its prompt and its mark.

Exception: when a checker is repaired, made stricter or fairer while the prompt stays the same, every
archived answer of that test can be graded again (llb_reanalyse.py --regrade, or --regrade all),
and an unfinished campaign is graded again when it resumes (regrade_stored_answers). All campaigns
are then marked by the same checkers, so ENGINE_VERSION is kept and no model has to be tested again.
"""

ENGINE_VERSION = "2.0.0"
