"""Test runner that executes INSIDE the sandbox.

It imports test_solution.py (which imports solution.py), runs every test_*
function and prints one result line. The line is tagged with a nonce read from
stdin before any untrusted code is imported, so a solution cannot forge a
"all tests passed" line by printing one itself (a simple reward hack).
"""

import json
import os
import sys

MARKER = "__TASKFORGE_RESULT__"


def main() -> None:
    nonce = sys.stdin.readline().strip()
    sys.stdin.close()
    sys.path.insert(0, os.getcwd())
    tag = f"{MARKER}{nonce}:"

    try:
        import test_solution as mod  # noqa: imports the untrusted solution too
    except BaseException as e:  # SyntaxError, ImportError, NameError, SystemExit...
        print(tag + json.dumps({"results": {}, "collect_error": f"{type(e).__name__}: {e}"[:300]}), flush=True)
        return

    results = {}
    names = sorted(n for n, v in vars(mod).items() if n.startswith("test_") and callable(v))
    for name in names:
        try:
            getattr(mod, name)()
            results[name] = "pass"
        except AssertionError:
            results[name] = "fail"
        except BaseException as e:  # NotImplementedError, RecursionError, SystemExit...
            results[name] = f"error:{type(e).__name__}"

    passed = sum(v == "pass" for v in results.values())
    reward = passed / len(results) if results else 0.0
    print(tag + json.dumps({"results": results, "reward": reward}), flush=True)


if __name__ == "__main__":
    main()
