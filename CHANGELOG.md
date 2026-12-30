# Changelog

Versions of the application. The version of the test engine is separate: results can only be compared with the same engine.

## 2.2.3 — 30 December 2026

- Run tab: "Installed models" lists every installed model again, decision models included, and the line under the table is gone. If you try to add a model that cannot be tested to the queue, a message says why, and the other ticked models are added.
- New button **Uninstall** next to them: it deletes the ticked models from Ollama, as the LLM tab does. The confirmation now names the models, in both tabs.

## 2.2.2 — 30 December 2026

- The installed models are shown as soon as the window opens. When the library of ollama.com was read at the start (once a day, and at the first start of 2.2.1), their list stayed empty until the last page, for several minutes when the site is slow.
- When ollama.com no longer answers, the reading of the library stops after ten failed pages instead of trying for up to half an hour, during which no model could be installed or removed. What was read is kept, and the rest is read at a later start.

## 2.2.1 — 30 December 2026

The catalogue no longer offers models that are technically incompatible. The test engine does not change: results stay comparable.

- Decision models (kev, d1, d1-omni, d3, tev1, nimble, clef…) are no longer offered in the LLM tab. They return choices and scores, never text: Ollama refuses every question of the benchmark ("does not support chat"), so their tests failed after the download.
- `qwen3.5:27b-int4` and `qwen3.5:35b-a3b-int4`, which only run on a Mac with an Apple chip, are replaced by the variants for every computer. ollama.com does not mark them as such.
- A decision model already installed stays in the LLM tab, so that you can remove it. In the Run tab it is no longer in the table, but named in one line under it. If it is already in the queue, its test stops at once with the reason in plain words.
- The size of a model never hides it: the advice and the warning before the installation are the same as before.

## 2.2.0 — 30 December 2026

The order of the tests adapts to what you do on the computer. The questions, the measurements and the marking do not change: results stay comparable, and the version of the test engine is the same.

- When other programs or a download keep the machine busy for more than 3 minutes, the questions go first. The speed and the long context come back as soon as the machine has been quiet for a minute, even in the middle of the questions. The engine used to wait up to 15 minutes before each of them, doing nothing.
- When only the speed of a model is left and the machine is still busy, the queue goes on with the questions of the next models. The model is shown as **Speed pending** and finishes later, with the measurements already made.
- The speed is never measured on a busy machine any more: it used to be measured anyway after 15 minutes. When nothing but speeds is left, the queue waits as long as necessary and names the program it is waiting for. On the command line, `--quiet-wait 0` still measures at once.
- If you start working during a speed pass, it stops after the current measurement and goes on later.
- The report says when most questions were answered on a busy machine: their marks do not depend on it, but the time of a complete answer, a quarter of the speed score, may be too long.
- Arch Linux: the Fortran tests now need the package `libquadmath`, which `gcc-fortran` no longer brings. It is in the list of the README; without it, the Fortran answers are kept without a mark.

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
