# Changelog

All notable changes to TaskForge. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Dates are when the change was committed.

## [Unreleased]

### Added
- Documentation site under `docs/`, organized as tutorials, how-to guides, explanations and reference, with a
  [style guide](docs/STYLE_GUIDE.md) and a record of [how the docs were written with AI](docs/ai-docs-workflow.md).
- `python -m taskforge.docgen` generates the CLI reference from the real command-line parser, so documented
  flags and defaults always match the code.
- Docs tests: the CLI reference must match the code, internal links must resolve, and every `taskforge`
  command mentioned in the docs must exist. A GitHub Actions workflow runs them and builds the site.
- `llms.txt`, a plain index of the docs for AI agents and assistants.

### Fixed
- `pip install -e .` failed on a clean machine ("Multiple top-level packages discovered").
  `pyproject.toml` now declares the build backend and the `taskforge` package.

### Changed
- `cli.main()` now builds its parser through `cli.build_parser()`. Command-line behavior is unchanged.

## [0.1.0] - 2026-12-13

First public version.

### Added
- **Pipeline:** generate, validate, repair, dedupe, evaluate, calibrate and export RL coding tasks, with
  `dataset.jsonl`, `dataset.parquet` and one runnable RL environment per shipped task.
- **Sandbox:** Docker backend (no network, read-only, non-root, resource limits) with a subprocess fallback,
  and a nonce-tagged result line so a solution can't fake a passing test run.
- **Harden stage:** too-easy tasks are rewritten against the target model's own passing solution, which must
  then fail.
- **Clarify stage:** unsolved tasks whose attempts nearly pass get a prompt that states the missing rule.
  Raises shipping yield without changing tests or golden solutions.
- **Rate-limit aware budgets:** a tokens-per-minute budget (`--tpm-limit`) shrinks each request to fit
  Groq's free tier instead of failing with HTTP 413.
- **Claude as target:** `--target-provider claude` calibrates against Anthropic models.
- **Quality review:** an LLM fairness audit (`audit`), blind human and AI grading (`grade-sheet`,
  `ai-grade`) with Cohen's kappa (`agreement`), and review note templates (`review-templates`).
- **SQL analysis:** `warehouse` loads every run into DuckDB and runs `sql/analysis.sql`.
- **Reliability:** a request deadline and detection of truncated model output.
- MIT license.
