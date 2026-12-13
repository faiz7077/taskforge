"""Command line: python -m taskforge run --llm fake --n 8"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .llm import FakeLLM, GroqLLM, load_env_file
from .pipeline import DEFAULT_SEEDS, Config, print_report, run_pipeline
from .sandbox import make_sandbox
from .schema import Task
from .validate import Validator


def _build_llms(args):
    if args.llm == "fake":
        return FakeLLM("fake-generator"), FakeLLM("fake-target")
    if args.env_file:
        load_env_file(args.env_file)
    common = dict(concurrency=args.concurrency, cache_dir=None if args.no_cache else ".cache/llm")
    gen = GroqLLM(args.generator_model, reasoning_effort="medium", max_tokens=args.max_tokens, **common)
    solve = GroqLLM(args.target_model, reasoning_effort=args.target_effort, **common)
    return gen, solve


async def _run(args) -> None:
    gen, solve = _build_llms(args)
    sandbox = make_sandbox(args.sandbox, timeout=args.timeout)
    cfg = Config(
        n=args.n, attempts=args.attempts, out_dir=Path(args.out), run_name=args.name,
        seeds_path=Path(args.seeds), max_repairs=args.max_repairs, max_harden=args.max_harden,
        band=(args.band_low, args.band_high),
    )
    try:
        report = await run_pipeline(cfg, gen, solve, sandbox)
    finally:
        await gen.aclose()
        await solve.aclose()
    print_report(report)


async def _validate(args) -> None:
    validator = Validator(make_sandbox(args.sandbox, timeout=args.timeout))
    for line in Path(args.path).read_text().splitlines():
        task = Task.from_dict(json.loads(line))
        report = await validator.validate(task)
        print(f"{task.task_id:<40} {'OK' if report.ok else 'FAIL ' + str(report.reason)}  {report.details[:120]}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="taskforge", description="Generate, validate and calibrate RL coding tasks.")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the full pipeline")
    run.add_argument("--llm", choices=["groq", "fake"], default="fake")
    run.add_argument("--n", type=int, default=8, help="number of tasks to generate")
    run.add_argument("--attempts", type=int, default=5, help="target-model attempts per task")
    run.add_argument("--generator-model", default="openai/gpt-oss-120b")
    run.add_argument("--target-model", default="openai/gpt-oss-20b")
    run.add_argument("--target-effort", default="low", choices=["low", "medium", "high"])
    run.add_argument("--concurrency", type=int, default=4, help="max in-flight LLM calls per model")
    run.add_argument("--max-repairs", type=int, default=1)
    run.add_argument("--max-tokens", type=int, default=8192,
                     help="generator completion budget; Groq's free tier counts it against an 8K tokens/min limit")
    run.add_argument("--max-harden", type=int, default=2, help="harden rounds for too-easy tasks (0 = off)")
    run.add_argument("--band-low", type=float, default=0.10)
    run.add_argument("--band-high", type=float, default=0.30)
    run.add_argument("--seeds", default=str(DEFAULT_SEEDS))
    run.add_argument("--out", default="runs")
    run.add_argument("--name", default=None, help="run directory name (default: timestamp)")
    run.add_argument("--env-file", default=".env")
    run.add_argument("--no-cache", action="store_true")

    val = sub.add_parser("validate", help="re-validate tasks from a JSONL file")
    val.add_argument("path")

    for sp in (run, val):
        sp.add_argument("--sandbox", choices=["auto", "docker", "subprocess"], default="auto")
        sp.add_argument("--timeout", type=float, default=10.0, help="seconds per sandbox run")

    args = p.parse_args(argv)
    if args.cmd == "run" and args.llm == "groq" and args.env_file and not Path(args.env_file).exists():
        args.env_file = None
    asyncio.run(_run(args) if args.cmd == "run" else _validate(args))


if __name__ == "__main__":
    main()
