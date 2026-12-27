# Security policy

## Supported version

Only the latest version is supported. Fixes are published on `main`.

## Reporting a vulnerability

Please do not open a public issue. Use [private vulnerability reporting](https://github.com/Helioth/local-llm-bench/security/advisories/new) on GitHub, with the steps to reproduce the problem.

This is a spare-time project: there is no guaranteed response time and no bounty.

## What to keep in mind

- **The benchmark executes code written by language models.** This code always runs inside bubblewrap: no network, a read-only system, no access to your personal folder, and limited memory, time and output. Without bubblewrap it is not executed at all. A way out of this sandbox is the most serious problem you can report.
- The application runs with your own rights, never as root, and has no network service of its own.
- The button “Install the latest version” installs the code published on the `main` branch of this repository, without asking again. Nothing is checked or installed until you use it.
- `OLLAMA_HOST` decides where the questions go. They hold nothing personal, but removing a model removes it on that computer.
- Pages of ollama.com are untrusted input: they are only read as text to fill the catalogue.
