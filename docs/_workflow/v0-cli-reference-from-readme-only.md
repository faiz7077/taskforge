<!-- AI draft v0. Context given: README.md only. Not verified. Kept unchanged as the "before" for docs/ai-docs-workflow.md. -->
# CLI reference (draft v0)

Run every command as `python -m taskforge <command>` or `taskforge <command>`.

## run
Runs the full pipeline: generate, validate, repair, dedupe, evaluate, calibrate, clarify, harden, export.

| Flag | Default | Meaning |
|---|---|---|
| `--llm` | `groq` | Generator backend: `groq` or `fake` |
| `--n` | `20` | Number of tasks to request |
| `--attempts` | `10` | Target-model attempts per task |
| `--concurrency` | `2` | Concurrent API calls |
| `--target-provider` | `groq` | `groq` or `claude` |
| `--target-model` | `openai/gpt-oss-20b` | Target model |
| `--max-harden` | `1` | Harden rounds |
| `--max-repairs` | `1` | Repair attempts per task |
| `--tpm-limit` | `8000` | Tokens-per-minute budget |
| `--sandbox` | auto | `docker` or `subprocess` |

Output: `runs/<run>/` with `report.json`, `all_tasks.jsonl`, `dataset.jsonl`, `dataset.parquet`, `envs/`.

## validate
`taskforge validate <dataset.jsonl> [--sandbox docker|subprocess]` re-validates an existing dataset.

## audit
`taskforge audit <dataset.jsonl> --judge groq` runs the LLM fairness judge.

## grade-sheet
`taskforge grade-sheet <run_dir> --out grading` writes a blind sheet of 30 attempts.

## ai-grade
`taskforge ai-grade <grading_dir> --judge groq`

## agreement
`taskforge agreement <grading_dir>` writes `agreement.md` with Cohen's kappa.

## review-templates
`taskforge review-templates <run_dir>`

## warehouse
`taskforge warehouse --runs runs` loads runs into DuckDB and runs `sql/analysis.sql`.

The test suite has 37 offline tests: `python -m pytest -q`.
