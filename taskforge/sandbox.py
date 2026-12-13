"""Execute untrusted, AI-generated code in isolation.

Two backends with the same interface:
- DockerSandbox: real isolation (no network, read-only FS, dropped capabilities,
  non-root user, memory/CPU/PID limits). Use this for anything at scale.
- SubprocessSandbox: a fallback for laptops without Docker. Separate process,
  isolated interpreter (-I), minimal env, CPU/file/fd rlimits and a hard timeout
  that kills the whole process group. It is NOT a security boundary.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

RUNNER = Path(__file__).with_name("runner.py")
MARKER = "__TASKFORGE_RESULT__"


@dataclass
class RunResult:
    results: dict = field(default_factory=dict)  # test name -> "pass" | "fail" | "error:X"
    timed_out: bool = False
    error: str | None = None
    duration: float = 0.0

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(v == "pass" for v in self.results.values())

    @property
    def all_passed(self) -> bool:
        return self.error is None and not self.timed_out and self.total > 0 and self.passed == self.total

    @property
    def failing(self) -> list[str]:
        return [k for k, v in self.results.items() if v != "pass"]

    def summary(self) -> dict:
        return {
            "passed": self.passed,
            "total": self.total,
            "timed_out": self.timed_out,
            "error": self.error,
            "duration": self.duration,
        }


def parse_output(stdout: str, stderr: str, returncode: int | None, nonce: str) -> RunResult:
    tag = f"{MARKER}{nonce}:"
    for line in reversed(stdout.splitlines()):
        if line.startswith(tag):
            data = json.loads(line[len(tag):])
            return RunResult(results=data.get("results", {}), error=data.get("collect_error"))
    tail = (stderr or stdout).strip()[-400:]
    return RunResult(error=f"no result line (exit {returncode}): {tail}")


class _Sandbox:
    def __init__(self, timeout: float = 10.0, workdir: str | Path | None = None, concurrency: int | None = None):
        self.timeout = timeout
        self.workdir = Path(workdir or Path.cwd() / ".sandbox")
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._sem = asyncio.Semaphore(concurrency or os.cpu_count() or 4)
        self.runs = 0

    def _prepare(self, solution: str, tests: str) -> Path:
        d = Path(tempfile.mkdtemp(prefix="run-", dir=self.workdir))
        (d / "solution.py").write_text(solution)
        (d / "test_solution.py").write_text(tests)
        shutil.copy(RUNNER, d / "runner.py")
        os.chmod(d, 0o755)  # readable by the unprivileged container user
        for f in d.iterdir():
            os.chmod(f, 0o644)
        return d

    async def run(self, solution: str, tests: str) -> RunResult:
        async with self._sem:
            d = self._prepare(solution, tests)
            nonce = secrets.token_hex(8)
            start = time.monotonic()
            try:
                result = await self._exec(d, nonce)
            finally:
                shutil.rmtree(d, ignore_errors=True)
            result.duration = round(time.monotonic() - start, 3)
            self.runs += 1
            return result

    async def _exec(self, d: Path, nonce: str) -> RunResult:  # pragma: no cover - abstract
        raise NotImplementedError


class SubprocessSandbox(_Sandbox):
    name = "subprocess"

    async def _exec(self, d: Path, nonce: str) -> RunResult:
        cpu = int(self.timeout) + 1

        def limits() -> None:  # runs in the child before exec
            import resource

            for lim, val in (
                (resource.RLIMIT_CPU, (cpu, cpu)),
                (resource.RLIMIT_FSIZE, (10 * 2**20, 10 * 2**20)),
                (resource.RLIMIT_NOFILE, (64, 64)),
                (resource.RLIMIT_AS, (2**30, 2**30)),  # not enforced on macOS
            ):
                try:
                    resource.setrlimit(lim, val)
                except (ValueError, OSError):
                    pass

        env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "runner.py",
            cwd=d, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            preexec_fn=limits, start_new_session=True,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate((nonce + "\n").encode()), self.timeout)
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            return RunResult(timed_out=True, error="timeout")
        return parse_output(out.decode(errors="replace"), err.decode(errors="replace"), proc.returncode, nonce)


class DockerSandbox(_Sandbox):
    name = "docker"

    def __init__(self, *args, image: str = "python:3.11-slim", memory: str = "256m", cpus: str = "1", **kwargs):
        super().__init__(*args, **kwargs)
        self.image, self.memory, self.cpus = image, memory, cpus
        self._image_ready: asyncio.Lock | None = None
        self._pulled = False

    async def _ensure_image(self) -> None:
        """Pull the image once, before the first timed run: a cold pull inside a timed run
        looks like a timeout and gets a correct task rejected."""
        if self._pulled:
            return
        self._image_ready = self._image_ready or asyncio.Lock()
        async with self._image_ready:
            if self._pulled:
                return
            inspect = await asyncio.create_subprocess_exec(
                "docker", "image", "inspect", self.image, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if await inspect.wait() != 0:
                print(f"[sandbox] pulling {self.image} ...", file=sys.stderr)
                pull = await asyncio.create_subprocess_exec(
                    "docker", "pull", self.image, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                _, err = await pull.communicate()
                if pull.returncode != 0:
                    raise RuntimeError(f"docker pull {self.image} failed: {err.decode(errors='replace')[:200]}")
            self._pulled = True

    @staticmethod
    def available() -> bool:
        if not shutil.which("docker"):
            return False
        try:
            return subprocess.run(["docker", "info"], capture_output=True, timeout=10).returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False

    async def _exec(self, d: Path, nonce: str) -> RunResult:
        await self._ensure_image()
        name = f"taskforge-{uuid.uuid4().hex[:12]}"
        cmd = [
            "docker", "run", "--rm", "-i", "--name", name,
            "--network", "none",
            "--memory", self.memory, "--cpus", self.cpus, "--pids-limit", "64",
            "--read-only", "--tmpfs", "/tmp:size=16m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONHASHSEED=0",
            "-v", f"{d}:/work:ro", "-w", "/work",
            self.image, "python", "-I", "runner.py",
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        try:
            # extra headroom for container start-up
            out, err = await asyncio.wait_for(proc.communicate((nonce + "\n").encode()), self.timeout + 5)
        except asyncio.TimeoutError:
            kill = await asyncio.create_subprocess_exec(
                "docker", "kill", name, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            await kill.wait()
            await proc.wait()
            return RunResult(timed_out=True, error="timeout")
        return parse_output(out.decode(errors="replace"), err.decode(errors="replace"), proc.returncode, nonce)


def make_sandbox(kind: str = "auto", **kwargs) -> _Sandbox:
    if kind == "docker" or (kind == "auto" and DockerSandbox.available()):
        return DockerSandbox(**kwargs)
    if kind == "auto":
        print("[sandbox] Docker not available: falling back to subprocess (not a security boundary)", file=sys.stderr)
    return SubprocessSandbox(**kwargs)
