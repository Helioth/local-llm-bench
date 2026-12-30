# Local LLM Benchmark

**Find out which local language model suits your computer, by measuring it on your computer.**

Local LLM Benchmark (LLB) is a GTK application for Linux that tests the models installed in [Ollama](https://ollama.com). For each model it measures the speed, asks 70 questions whose answers are marked automatically, runs the code the model writes in a sandbox, and keeps everything in a local history. You then compare models that ran on the same machine, with the same questions and the same marking.

![Radar chart comparing five models, with example figures](docs/screenshot.png)

*Example figures for invented models. The application comes without any benchmark result: yours are the only ones that apply to your computer.*

## Features

- **Run**: a queue tests the models one after the other. Add, reorder or remove models at any time, even during a test. A failing model does not stop the next ones, a stopped Ollama pauses the queue, and a test that was interrupted goes on where it stopped, without making any measurement twice.
- **LLM**: the catalogue of the Ollama library, with estimated memory needs, publisher and release date. Models that cannot work with the application are left out: weights for Mac only, and models that do not write text (embeddings, decisions). Filter it by memory and age, install or remove models, and get a warning when a model is larger than your memory or your free disk space. A stalled download is resumed automatically.
- **History**: one row per model with its six scores, a scatter chart or a radar chart, and every answer of every model, word for word.
- **Information**: what each phase measures, and how each test is marked.
- **Version**: update from GitHub, and a self-check of the application.

The computer is examined when the application starts: memory, swap, processor and graphics card. The advice about model sizes is computed for that computer.

## Installation

You need Linux, Python 3.10 or later with the GTK 3 bindings, and [Ollama](https://ollama.com/download/linux).

| Distribution | Packages |
| --- | --- |
| Debian, Ubuntu, Linux Mint | `sudo apt install git python3-gi python3-gi-cairo gir1.2-gtk-3.0 bubblewrap gfortran` |
| Fedora | `sudo dnf install git python3-gobject gtk3 bubblewrap gcc-gfortran` |
| Arch Linux | `sudo pacman -S git python-gobject python-cairo gtk3 bubblewrap gcc-fortran libquadmath` |
| openSUSE | `sudo zypper install git python3 python3-gobject python3-gobject-Gdk python3-gobject-cairo typelib-1_0-Gtk-3_0 bubblewrap gcc-fortran` |

Then:

```bash
git clone https://github.com/Helioth/local-llm-bench.git
cd local-llm-bench
./install.sh                    # adds the application to the menu of the current user
```

To start it without the menu: `/usr/bin/python3 llb_app.py`. There is nothing to compile and no Python package to download.

### Programming tests

The code written by the models is always executed inside [bubblewrap](https://github.com/containers/bubblewrap), without network access and with limited memory, time and output. Some tests need a tool of their own:

| Tests | Tool |
| --- | --- |
| Python (7), Bash (1) | bubblewrap |
| Fortran 90 (2) | bubblewrap, gfortran |
| Motorola 68000 (3) | bubblewrap, [vasm](http://sun.hasenbraten.de/vasm/) (`vasmm68k_mot` in the `PATH`), and [amitools](https://github.com/cnvogelg/amitools) installed with `pipx install amitools` and its `machine68k` engine |

All of these are optional. Without a tool, the answers concerned are kept **without a mark**, and the report says so. Once the tool is installed, `python3 llb_reanalyse.py --regrade all` marks them without running the model again.

On Ubuntu 24.04 and later, unprivileged user namespaces can be restricted, which prevents bubblewrap from working. The application then reports the sandbox as unavailable instead of giving wrong marks.

## What a test measures

A model is tested completely before the next one: speed, long context, the 70 questions, then the speed again. Both speed passes frame the test. If they differ by more than 10%, the result is flagged, because something else was probably using the computer. 
The speed is only measured on a quiet machine, so you can keep working during a test. If other programs or a download keep the processor busy for more than 3 minutes, the questions go first, and the speed comes back as soon as the machine is quiet. A model that only misses its speed is shown as “Speed pending” and lets the next models answer their questions. When only speeds are left, the queue waits as long as necessary; the row says which program it is waiting for. On the command line, `--quiet-wait 0` measures at once, even on a busy machine.

A complete test takes from half an hour for a tiny model to several hours for a large one on a processor without a graphics card.

| Score | Weight | What it is |
| --- | --- | --- |
| **Score** | | 50% Code + 10% Quality + 10% Reasoning + 10% Instructions + 20% Speed |
| **Code** | 50% | 13 programming tests: Python, Bash, Fortran 90, Motorola 68000 |
| **Quality** | 10% | 27 tests: general and technical knowledge (18), language and financial compliance (7), honesty (2) |
| **Reasoning** | 10% | 17 tests: maths (10) and logic (7) |
| **Instructions** | 10% | 19 tests: following instructions (11), extracting data (2), finding a fact in a long text (6) |
| **Speed** | 20% | generation (100 = 50 tokens/s), prompt reading (100 = 100 tokens/s), first token (100 = 0.5 s), complete answer (100 = 5 s) |

The weights reflect the interests of this project: programming first, on an ordinary computer. The raw measurements are always available, and `--weights` changes the weights of a report.

- **Every score is absolute.** It does not depend on the other models tested, so results can be compared from one test to another, on the same computer and with the same version of the test engine.
- **A right answer does not lose its mark over its form.** “**Answer**: D”, “The correct answer is D” and the text of the option are all accepted.
- **A wrong answer earns nothing.** All the code is executed: 1 if every case passes, otherwise 0. A figure invented after “I am not sure” is worth 0 in honesty.
- **Thinking models** get 4,096 tokens to think, on top of the 2,048 tokens of an answer.

The questions are in English. [description.md](description.md) lists every one of them with its marking rule.

### Limits

70 questions are enough to separate a good model from a poor one, not to rank two close ones: a gap of a few points means little. The tests cover the interests listed above, not creative writing, vision or long conversations. The questions are public, so a future model may have learnt them.

## Command line

The engine works without the window:

```bash
python3 bench_localllm.py --models gemma3:4b,lfm3:1.7b    # one folder per model
python3 bench_localllm.py --resume FOLDER                 # goes on with an unfinished test
python3 bench_localllm.py --help
```

`llb_reanalyse.py` computes the reports of the history again from the stored measurements, for example after a marking rule was corrected; add `--dry-run` to see what it would do.

## Compatibility

State of version 2.0.0, in December 2026:

| System | State | What was checked |
| --- | --- | --- |
| Linux Mint 22.3, Cinnamon, X11 | **Tested** | on a real computer: complete benchmarks with Ollama 0.40, every tool of the programming tests, the window, the update |
| Ubuntu 22.04 and 26.04, Debian 13, Fedora 45, Arch Linux, openSUSE Tumbleweed | **Tested in containers** | the packages of the table above, `self_check.py` (regression tests, sandbox, Fortran, real window in a virtual X screen), after every change ([results](https://github.com/Helioth/local-llm-bench/actions/workflows/tests.yml)); Ollama is simulated and the Motorola 68000 tests are left out |
| Ubuntu 24.04, other GTK desktops (GNOME, KDE Plasma, Xfce), Wayland | Expected to work | nothing: please tell us |
| NVIDIA and AMD graphics cards | Expected to work | the video memory comes from `nvidia-smi` or from the `amdgpu` driver; tried with simulated values only |
| Intel graphics cards, ARM processors | Partly supported | the measurements do not depend on them, but the video memory of an Intel card is not read, so the advice about sizes ignores it; the emulator of the 68000 tests may not exist for ARM |
| Windows, macOS, BSD | Not supported | the sandbox and the measurements need Linux |

Python 3.10 to 3.15 are covered by these systems.

Please report what works and what does not on your system.

## Your data

Everything stays on your computer. The application only contacts Ollama (on your computer, unless `OLLAMA_HOST` names another one), ollama.com to read the public catalogue, and GitHub when you ask for an update. There is no account and no telemetry.

| Content | Location |
| --- | --- |
| History (SQLite), queue, activity log | `~/.local/state/llb/` |
| Reports, answers and raw measurements | `~/.local/share/llb/runs/` |
| Catalogue read on ollama.com | `~/.local/share/llb/models_catalog.json` |
| Settings | `~/.config/llb/` |

A report describes your computer (processor, memory, graphics card, kernel, versions of the tools). Read it before you share it.

## Uninstalling

Delete `~/.local/share/applications/local-llm-bench.desktop`, the folder of the application, and the folders above if you no longer want your results. Ollama and its models are not affected.

## Contributing

Bug reports and ideas are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Vulnerabilities: [SECURITY.md](SECURITY.md).

## Licence

[MIT](LICENSE). The model catalogue contains public facts read on ollama.com (names, sizes, dates); the models themselves have their own licences. Ollama is a trademark of its owner, and this project is not affiliated with it.
