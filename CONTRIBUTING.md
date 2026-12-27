# Contributing

Thank you for your interest in Local LLM Benchmark. This is a small project maintained in spare time: answers may take a while.

## Reporting a bug

Open an issue with the bug report form. For a wrong mark, give the name of the test (for example `logic5`) and the exact answer of the model, copied from the History. A report (`report.md`) describes your computer: read it before you attach it.

## Setting up

```bash
git clone https://github.com/Helioth/local-llm-bench.git
cd local-llm-bench
python3 -m unittest discover -s tests     # regression tests, about two minutes
python3 self_check.py                     # the same, plus the real window in a virtual screen
```

The tests need neither Ollama nor a model: both are replaced by small fakes. They need the packages of the [README](README.md#installation) and git; the window needs `xvfb-run` (package `xvfb` on Debian, Ubuntu, Linux Mint and openSUSE, `xorg-x11-server-Xvfb` on Fedora, `xorg-server-xvfb` on Arch Linux). A test whose tool is missing (gfortran, vasm, Vamos) is skipped.

The programs `tests/gui_*_probe.py` drive the real window with synthetic data. They refuse to run in your real personal folder; `self_check.py` starts them with a temporary one.

## Code

| File | Role |
| --- | --- |
| `llb_app.py` | GTK 3 window |
| `bench_localllm.py` | test engine: measurements, questions, marking, report; works on its own |
| `llb_scoring.py` | the five scores and the final score |
| `llb_database.py` | SQLite history |
| `llb_queue.py`, `llb_progress.py` | queue, remaining time |
| `llb_ollama.py` | Ollama client |
| `llb_catalog.py`, `models_catalog.json` | catalogue of the models |
| `llb_machine.py` | memory, graphics card and processor of this computer |
| `llb_reanalyse.py` | computes the reports again from the stored measurements |
| `llb_update.py` | update from GitHub |
| `llb_versions.py` | version of the test engine, and the rule that changes it |
| `self_check.py` | self-check |

- Standard library only, except PyGObject for the window.
- Interface, messages, comments and documentation are in English.
- `description.md` is written by the engine. After a change to a test, generate it again: `python3 -c "import bench_localllm as e; e.write_test_descriptions(e.build_tasks(False), ['description.md'])"`.

## Changing a test or its marking

People compare results measured months apart, so this is the sensitive part of the project.

1. A right answer must not lose its mark over its form, and a wrong answer must earn nothing. Add both kinds of cases to the tests, with the real answer that revealed the problem.
2. When a **question** or a **measurement** changes, results are no longer comparable: raise `ENGINE_VERSION` in `llb_versions.py`.
3. When only a **checker** is repaired, keep the version: the stored answers can be marked again with `llb_reanalyse.py --regrade`.
4. Every score stays absolute: it never depends on the other models tested. Every test counts in exactly one score.

## Pull requests

One subject per pull request, with the tests passing. Do not include benchmark results, databases or logs. By contributing you agree that your work is published under the [MIT licence](LICENSE).

## Versions and releases

There are two numbers. `APP_VERSION` in `llb_app.py` follows [semantic versioning](https://semver.org). `ENGINE_VERSION` only changes when results stop being comparable.

A release is made of the version in `llb_app.py`, its entry in `CHANGELOG.md`, a commit on `main`, and a tag `vX.Y.Z`. The update button follows `main`, so `main` must always work.
