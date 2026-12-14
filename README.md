# taskforge

A Python pipeline that **generates, validates and calibrates RL coding tasks**: each task is a
*prompt + golden solution + tests*, tuned so a target model solves it only **10–30%** of the time.
Shipped tasks are delivered as **JSONL**, **Parquet** and **executable RL environments**.

```
seeds ──► GENERATE ──► VALIDATE ──(fail)──► REPAIR ─┐
          (LLM)        (sandbox)    ◄───────────────┘
                          │ pass
                          ▼
                       DEDUPE ──► EVALUATE ──► CALIBRATE ──────────► EXPORT ──► AUDIT / REVIEW / WAREHOUSE
                                  (target model   ship 10–30%        dataset.jsonl     (LLM fairness judge,
                                   × N attempts,  rewrite / drop     dataset.parquet    human vs AI grading,
                                   in sandbox)        │              envs/<task>/       DuckDB + SQL)
                                      ▲               │
                                      │               ├─ too easy ──► HARDEN  (rewrite against the model's own
                                      │               │                        passing solution; it must now fail)
                                      │               └─ unsolved,  ──► CLARIFY (state the rule the tests check;
                                      │                  near-miss               tests and golden unchanged)
                                      └──────── re-evaluate ◄────────┘
```

**Documentation:** start with the [tutorial](docs/tutorials/first-run.md), or see the [docs index](docs/index.md)
(how-to guides, explanations, and a [CLI reference generated from the code](docs/reference/cli.md)).
How the docs were written with AI, and what went wrong: [docs/ai-docs-workflow.md](docs/ai-docs-workflow.md).

## What each stage does

| Stage | File | What happens |
|---|---|---|
| Generate | `generate.py` | A strong model (default `openai/gpt-oss-120b` on Groq) writes a task from a seed topic. Output uses XML-style tags, not JSON, because code inside JSON strings breaks easily. |
| Validate | `validate.py` | Cheap checks first: structure, code compiles, ≥5 tests, no network/process/random/time imports. Then sandbox runs: **golden passes**, the **empty patch** (untouched starter) fails, **mutants** (`return None/True/[]/first arg…`) fail, and the result is **deterministic**. |
| Repair | `generate.py` | A failed task goes back to the generator with the exact failure reason, which raises yield. |
| Dedupe | `metrics.py` | Jaccard similarity over word 5-grams of the prompt. |
| Evaluate | `evaluate.py` | The **target model** (default `openai/gpt-oss-20b`) attempts each task N times; each attempt runs in the sandbox. |
| Calibrate | `metrics.py` | Solve rate, unbiased **pass@k**, a **Wilson 95% interval**, then a label: `ship` (10–30%), `rewrite_harder` / `rewrite_easier`, `drop_unsolved` (0%), `drop_too_easy` (≥80%). |
| Clarify | `generate.py` + `pipeline.py` | An **unsolved** task whose attempts nearly pass (≥60% of tests) while failing the **same test** in most attempts usually has a rule its prompt never states. The generator rewrites **only the prompt** to state that rule (tests and golden solution unchanged, no algorithm hints); the clarified task is re-validated and re-evaluated. Lineage: `clarified_from` / `clarified_into`. |
| Harden | `generate.py` + `pipeline.py` | Tasks that are too easy (`rewrite_harder`, `drop_too_easy`) go back to the generator **with one of the target model's passing solutions** and an instruction to add explicitly stated rules that break it. The new version must pass full validation, and **the old passing solution must now fail** (a free sandbox check before any model calls). Then it's re-evaluated and re-calibrated, for up to `--max-harden` rounds. A hardened task that fails validation, or that the old solution still passes, goes back for repair (up to `--max-repairs`) instead of being discarded. Lineage is recorded in `hardened_from` / `hardened_into`. |
| Export | `export.py` | `all_tasks.jsonl` (full audit trail, including rejects and reasons), `dataset.jsonl`, `dataset.parquet` (zstd), and one runnable environment per shipped task. |

## Running AI-generated code safely (`sandbox.py`)

- **Docker backend** (used automatically when Docker is running): `--network none`, read-only
  filesystem, `--cap-drop ALL`, `no-new-privileges`, non-root user, memory/CPU/PID limits, and a hard timeout.
- **Subprocess fallback**: isolated interpreter (`-I`), minimal env, CPU/file-size/fd rlimits, and a
  process-group kill on timeout. Fine for development; **not** a security boundary.
- **Anti-reward-hacking:** the test runner tags its result line with a nonce read from stdin *before*
  any untrusted code is imported, so a solution can't print a fake "all tests passed" line
  (there's a test for exactly this).

## RL environment layout

```
envs/<task_id>/
  prompt.md                 task statement shown to the agent
  task.json                 metadata, reward definition, measured solve rate
  environment/solution.py   starter code the agent edits
  environment/Dockerfile
  tests/test_solution.py    hidden tests
  tests/runner.py
  solution/solution.py      golden solution (hidden)
  run_tests.sh              prints {"results": ..., "reward": 0.0-1.0}
```

```bash
envs/<task_id>/run_tests.sh                               # starter code -> reward 0.0
envs/<task_id>/run_tests.sh envs/<task_id>/solution/solution.py   # golden -> reward 1.0
```

## Quality review (`review.py`)

Calibration says how hard a task is, not whether it is fair or well made. Three tools check that:

| Command | What it does |
|---|---|
| `taskforge audit runs/<run>/dataset.jsonl` | An LLM judge reads the prompt and the hidden tests and marks, test by test, whether the behaviour checked is stated in the prompt. Unfair tests are listed with the missing rule. |
| `taskforge grade-sheet runs/<run>` | Samples 30 real model attempts (half passing, half failing) into a **blind** grading sheet with a 4-criterion rubric. The answer key (hidden test results) is kept apart. |
| `taskforge ai-grade grading/` | An LLM judge grades the same items with the same rubric. |
| `taskforge agreement grading/` | Compares human and AI grades: verdict agreement, Cohen's kappa (quadratic-weighted for the 0-2 criteria), and how often **each** grader's pass/fail matches the hidden tests. Writes every disagreement to `agreement.md`. |
| `taskforge review-templates runs/<run>` | Writes a review note per shipped task (stats, where attempts failed, and the reviewer's questions). |

## SQL analysis (`warehouse.py`, `sql/analysis.sql`)

`taskforge warehouse` loads every run into a local **DuckDB** database (`runs`, `tasks` and `attempts`
tables, rebuilt idempotently) and runs the queries in `sql/analysis.sql`: funnel and yield by run,
outcome by task family, rejection reasons, what the harden and clarify stages rescued, the hidden tests
the model fails most, and near-miss attempts.

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q                                   # 40 tests, offline

# offline demo (FakeLLM over a hand-written bank, incl. 2 deliberately broken tasks)
.venv/bin/python -m taskforge run --llm fake --n 8 --attempts 10

# real run on Groq (put GROQ_API_KEY in .env)
.venv/bin/python -m taskforge run --llm groq --n 20 --attempts 10 --concurrency 2

# calibrate against Claude instead (ANTHROPIC_API_KEY, or `ant auth login`)
.venv/bin/pip install -e ".[claude]"
.venv/bin/python -m taskforge run --llm groq --target-provider claude --target-model claude-opus-5-5 --n 20

# re-validate an existing dataset (e.g. inside Docker)
.venv/bin/python -m taskforge validate runs/<run>/dataset.jsonl --sandbox docker

# quality review and SQL analysis
.venv/bin/python -m taskforge audit runs/<run>/dataset.jsonl --judge groq
.venv/bin/python -m taskforge grade-sheet runs/<run> --out grading     # then fill grading/human_grades.csv
.venv/bin/python -m taskforge ai-grade grading --judge groq
.venv/bin/python -m taskforge agreement grading
.venv/bin/python -m taskforge warehouse --runs runs
```

Every run writes `runs/<run>/report.json`: the funnel (requested → generated → valid → unique → shipped),
rejection reasons, calibration counts, per-task solve rates, token usage, cache hits, retries and wall time.

## Performance and cost

- **asyncio everywhere**: LLM calls and sandbox runs overlap; separate semaphores cap in-flight
  API calls (rate limits) and concurrent sandboxes (CPU).
- **Tokens-per-minute budget** (`--tpm-limit`, default 8000 for Groq's free tier): Groq counts prompt + requested completion against the limit, so each request shrinks its completion allowance to fit instead of being refused with HTTP 413.
- **Retries** with exponential backoff, jitter and `Retry-After` for 429/5xx.
- **Content-addressed disk cache** (`.cache/llm`): re-running a batch costs nothing and gives
  identical results. Each solver attempt has its own cache key, so N samples stay independent.
- **Funnel ordering**: static checks (free) → sandbox checks (cheap) → target-model runs (expensive).
  Invalid tasks never reach the expensive stage.

## Scaling to thousands of tasks (next steps)

- Replace in-process `asyncio.gather` with a **work queue** (Redis/SQS + workers), with checkpointing per stage.
- A **pool of warm containers** (or Firecracker/gVisor) instead of `docker run` per attempt.
- **MinHash-LSH or embedding** dedupe (pgvector) instead of O(n²) Jaccard; add a **contamination check** against public datasets.
- Use **more attempts** for tasks near the band edges: with n=5, a 20% solve rate has a 95% interval of roughly 4–62%.
- **LLM-as-judge / rubric** checks for prompt clarity and "every test follows from the prompt", then **human review** of shipped tasks.

## Known limitations

- Tests run in the same process as the solution, so a determined solution could monkeypatch the tests.
  Mitigation: hidden tests, mutation checks and human review. A stricter runner would run tests in a separate process over RPC.
- `drop_unsolved` may hide good, very hard tasks; in a real pipeline they go to human review instead of being discarded.

## Credits

Built by Faizan Shaikh with [Claude Code](https://claude.com/claude-code) as the coding assistant.
Task generation and calibration runs use `openai/gpt-oss-120b` (generator) and `openai/gpt-oss-20b`
(target) on Groq.
