"""Load every pipeline run into a DuckDB warehouse for SQL analysis.

Tables (rebuilt idempotently from runs/*/ on each load):
  runs      one row per run: config, funnel counts, token usage, wall time
  tasks     one row per task version: family, status, solve rate, lineage, validation result
  attempts  one row per target-model attempt: solved, tests passed, failing tests
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb

SCHEMA = """
CREATE OR REPLACE TABLE runs (
    run_name VARCHAR PRIMARY KEY, requested INTEGER, generated INTEGER, valid INTEGER, unique_tasks INTEGER,
    shipped INTEGER, attempts_per_task INTEGER, target_model VARCHAR, generator_tokens BIGINT,
    solver_tokens BIGINT, elapsed_sec DOUBLE, sandbox VARCHAR
);
CREATE OR REPLACE TABLE tasks (
    run_name VARCHAR, task_id VARCHAR, family VARCHAR, topic VARCHAR, entry_point VARCHAR, status VARCHAR,
    stage VARCHAR, parent_task_id VARCHAR, n_tests INTEGER, solve_rate DOUBLE, ci_low DOUBLE, ci_high DOUBLE,
    mean_partial_credit DOUBLE, rejection_reason VARCHAR,
    PRIMARY KEY (run_name, task_id)
);
CREATE OR REPLACE TABLE attempts (
    run_name VARCHAR, task_id VARCHAR, attempt INTEGER, status VARCHAR, solved BOOLEAN,
    tests_passed INTEGER, tests_total INTEGER, timed_out BOOLEAN, failing_tests VARCHAR[]
);
"""


def _stage(meta: dict) -> tuple[str, str | None]:
    if meta.get("hardened_from"):
        return "hardened", meta["hardened_from"]
    if meta.get("clarified_from"):
        return "clarified", meta["clarified_from"]
    return "generated", None


def load(runs_dir: str | Path, db_path: str | Path) -> dict:
    runs_dir = Path(runs_dir)
    con = duckdb.connect(str(db_path))
    con.execute(SCHEMA)
    counts = {"runs": 0, "tasks": 0, "attempts": 0}
    for report_path in sorted(runs_dir.glob("*/report.json")):
        run_dir = report_path.parent
        tasks_path = run_dir / "all_tasks.jsonl"
        if not tasks_path.exists():
            continue
        r = json.loads(report_path.read_text())
        f, cfg = r["funnel"], r["config"]
        g, s = r["generator_usage"], r["solver_usage"]
        tasks = [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]
        target = next((t["evaluation"].get("target_model") for t in tasks if t.get("evaluation")), None)
        con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [
            run_dir.name, f["requested"], f["generated"], f["valid"], f["unique"], f["shipped"],
            cfg.get("attempts"), target, g["prompt_tokens"] + g["completion_tokens"],
            s["prompt_tokens"] + s["completion_tokens"], r.get("elapsed_sec"), r["sandbox"]["backend"]])
        counts["runs"] += 1
        for t in tasks:
            meta, ev, val = t.get("metadata") or {}, t.get("evaluation") or {}, t.get("validation") or {}
            stage, parent = _stage(meta)
            ci = ev.get("solve_rate_ci95") or [None, None]
            con.execute("INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
                run_dir.name, t["task_id"], t["family"], meta.get("topic"), t["entry_point"], t["status"],
                stage, parent, t["tests"].count("def test_"), ev.get("solve_rate"), ci[0], ci[1],
                ev.get("mean_partial_credit"), val.get("reason")])
            counts["tasks"] += 1
            for a in ev.get("runs", []):
                con.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?)", [
                    run_dir.name, t["task_id"], a.get("attempt"), a.get("status"), a.get("solved"),
                    a.get("tests_passed"), a.get("tests_total"), a.get("timed_out"), a.get("failing") or []])
                counts["attempts"] += 1
    con.close()
    return counts


def query(db_path: str | Path, sql: str) -> tuple[list[str], list[tuple]]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cur = con.execute(sql)
        return [d[0] for d in cur.description], cur.fetchall()
    finally:
        con.close()
