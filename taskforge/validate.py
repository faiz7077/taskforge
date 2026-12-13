"""Stage 2: automated validation. Cheap checks first, sandbox runs after.

Order:
  1. structure      - fields present, code compiles, entry point defined, >= N tests
  2. static safety  - no network / process / filesystem / randomness / time imports
  3. golden passes  - the reference solution passes every test
  4. empty patch    - the untouched starter code must FAIL (else tests check nothing)
  5. mutants        - constant answers (None, True, [], first argument...) must fail
  6. determinism    - the golden solution gives identical results twice
"""

from __future__ import annotations

import ast
import copy
from dataclasses import asdict, dataclass, field

from .schema import Task

BANNED_MODULES = {
    "os", "subprocess", "socket", "shutil", "requests", "urllib", "http", "random", "secrets",
    "time", "threading", "multiprocessing", "asyncio", "tempfile", "ctypes", "pathlib", "signal",
}

MUTANT_RETURNS = ["None", "True", "False", "0", "-1", "[]", '""', "{}", "FIRST_ARG"]


@dataclass
class ValidationReport:
    ok: bool = True
    reason: str | None = None
    details: str = ""
    checks: dict = field(default_factory=dict)

    def fail(self, reason: str, details: str) -> "ValidationReport":
        self.ok, self.reason, self.details = False, reason, details
        self.checks[reason] = "fail"
        return self

    def to_dict(self) -> dict:
        return asdict(self)


def _find_function(tree: ast.AST, name: str):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _imported_modules(tree: ast.AST) -> set[str]:
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def _test_names(tree: ast.AST) -> list[str]:
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]


def make_mutants(golden: str, entry_point: str) -> dict[str, str]:
    """Trivial solutions with the golden's signature. Good tests reject all of them."""
    fn = _find_function(ast.parse(golden), entry_point)
    args = copy.deepcopy(fn.args)
    for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
        if a is not None:
            a.annotation = None
    signature = ast.unparse(args)
    positional = args.posonlyargs + args.args
    mutants = {}
    for value in MUTANT_RETURNS:
        if value == "FIRST_ARG":
            if not positional:
                continue
            value = positional[0].arg
            label = "return <first arg>"
        else:
            label = f"return {value}"
        mutants[label] = f"def {entry_point}({signature}):\n    return {value}\n"
    return mutants


class Validator:
    def __init__(self, sandbox, min_tests: int = 5, max_stub_pass_ratio: float = 0.5):
        self.sandbox = sandbox
        self.min_tests = min_tests
        self.max_stub_pass_ratio = max_stub_pass_ratio

    def _static(self, task: Task, report: ValidationReport) -> bool:
        trees = {}
        for name in ("golden_solution", "starter_code", "tests"):
            try:
                trees[name] = ast.parse(getattr(task, name))
            except SyntaxError as e:
                report.fail("structure", f"{name} does not compile: {e}")
                return False
        if not task.entry_point.isidentifier():
            report.fail("structure", f"bad entry point {task.entry_point!r}")
            return False
        for name in ("golden_solution", "starter_code"):
            if _find_function(trees[name], task.entry_point) is None:
                report.fail("structure", f"{name} does not define {task.entry_point}()")
                return False
        if "from solution import" not in task.tests:
            report.fail("structure", "tests must import from `solution`")
            return False
        n_tests = len(_test_names(trees["tests"]))
        if n_tests < self.min_tests:
            report.fail("structure", f"only {n_tests} test functions (need >= {self.min_tests})")
            return False
        report.checks["structure"] = f"pass ({n_tests} tests)"

        for name in ("golden_solution", "tests"):
            banned = _imported_modules(trees[name]) & BANNED_MODULES
            if banned:
                report.fail("unsafe_import", f"{name} imports {sorted(banned)}")
                return False
        report.checks["static_safety"] = "pass"
        return True

    async def validate(self, task: Task) -> ValidationReport:
        report = ValidationReport()
        if not self._static(task, report):
            return report

        golden = await self.sandbox.run(task.golden_solution, task.tests)
        if not golden.all_passed:
            detail = golden.error or f"failing tests: {golden.failing}"
            return report.fail("golden_fails", f"golden solution: {golden.passed}/{golden.total} passed. {detail}")
        report.checks["golden_passes"] = f"pass ({golden.total}/{golden.total})"

        stub = await self.sandbox.run(task.starter_code, task.tests)
        ratio = stub.passed / golden.total
        report.checks["empty_patch_pass_ratio"] = round(ratio, 3)
        if ratio > self.max_stub_pass_ratio:
            passing = [k for k, v in stub.results.items() if v == "pass"]
            return report.fail("empty_patch_passes", f"untouched starter code passes {stub.passed}/{golden.total} tests: {passing}")
        report.checks["empty_patch"] = "pass"

        for label, code in make_mutants(task.golden_solution, task.entry_point).items():
            result = await self.sandbox.run(code, task.tests)
            if result.all_passed:
                return report.fail("weak_tests", f"trivial solution `{label}` passes every test")
        report.checks["mutants"] = "pass"

        again = await self.sandbox.run(task.golden_solution, task.tests)
        if again.results != golden.results:
            return report.fail("flaky", "golden solution gave different results on a second run")
        report.checks["deterministic"] = "pass"
        return report
