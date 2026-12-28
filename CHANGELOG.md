# Changelog

Versions of the application. The version of the test engine is separate: results can only be compared with the same engine.

## 2.1.0 — 28 December 2026

The score of each model, where the models are chosen. The test engine does not change.

- New column **Score**, right after Tested, in the installed models of the Run tab and in the LLM tab: the final score of the last finished test, the same as in the Overview. It is empty for a model never tested. A second click on its header puts the best models first.
- In the LLM tab, Tested now comes after Context. The widths you gave to the columns are kept.

## 2.0.1 — 27 December 2026

Bars at the bottom of the window. The test engine does not change.

- A bar is only shown while its operation runs: one for a benchmark alone, one for a download alone, two when both run together. The bar of the benchmark used to stay there, empty, and that of a finished download too.
- Each bar has its text on its own line. The only text used to stand between the two bars, and messages about the download replaced that of the benchmark.
- The bars no longer move sideways when the text changes.
- When several models are downloaded, each one counts for its size: the bar used to be at half after a small model followed by a big one.
- The outcome of a download (models installed, failures) is written in full in the status bar.

## 2.0.0 — 27 December 2026

First public version. The application, the documentation and the 70 tests are now in English. **Test engine 2.0.0**: the questions changed language, so results of the earlier private versions cannot be compared or resumed.

Tests

- The questions, the reading of the answers and the marking rules were written again for English. Numbers are read the English way (`13,113` is thirteen thousand), without penalising other notations.
- The tests about Swiss financial regulation in French became tests about language and financial compliance based on the international FATF and Basel standards.

This computer

- Memory, swap, graphics cards and processor are read from the computer the application runs on. They used to be written in the program for one laptop, which made the advice about model sizes wrong everywhere else.
- The RAM slider of the catalogue marks the memory of this computer, and the warning before an installation counts the video memory.

Self-check

- The self-check now runs what it checks: the regression tests, two starts of the window, and four programs that drive the real window through more than thirty scenarios. It used to look for pieces of text in the source code as well.
- A check that cannot run here (optional tool missing) is reported as skipped, neither passed nor failed.

Other changes

- The window looks the same with every GTK theme: with Adwaita, its title was white on light grey.
- `install.sh` names the missing packages of your distribution, and works without Ollama.
- Recent distributions: the Fortran tests find the linker on Fedora (a right answer was marked 0), and the free disk space of Ollama is found with Python 3.14.
- The catalogue keeps only facts (names, sizes, dates) and descriptions written for this project. Texts of ollama.com are read by each computer and are not distributed any more.
- A refused Fortran program shows its first real error, no longer the last line of the compiler ("compilation terminated.").
- `--recorrect` is now called `--regrade`. `--resume FOLDER` alone keeps the options of the interrupted test; it used to refuse when they were not the default ones.
- MIT licence, contribution guide, security policy.

## Before 2.0.0

Versions 1.0 to 1.27 were private and in French, in December 2026. Their main steps, still at the heart of the application:

- a queue that tests one model after the other, can be edited during a test, and resumes after a stop, a crash or a failure of Ollama;
- five absolute scores without overlap, computed from the stored measurements, and a final score that puts programming first;
- all the code of the models executed in a sandbox: Python, Bash, Fortran 90, Motorola 68000 on an emulated Amiga;
- speed measured twice, on a quiet machine, with a note when another program disturbed it;
- downloads that resume by themselves, without distorting a test in progress;
- a history that follows corrected marks and survives interrupted writes.
