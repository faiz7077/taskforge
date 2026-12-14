"""Docs-as-code checks: the docs must match the code."""
import re
from pathlib import Path

from taskforge import docgen

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def test_cli_reference_is_up_to_date():
    assert (DOCS / "reference" / "cli.md").read_text() == docgen.render(), (
        "docs/reference/cli.md is stale: run `python -m taskforge.docgen`"
    )


def test_internal_links_resolve():
    broken = []
    for page in DOCS.rglob("*.md"):
        if "_workflow" in page.parts:
            continue
        for target in re.findall(r"\]\(([^)#\s]+\.md)(?:#[^)]*)?\)", page.read_text()):
            repo = "https://github.com/faiz7077/taskforge/blob/main/"
            if target.startswith(repo):  # links to repo files must still exist locally
                path = ROOT / target[len(repo):]
            elif "://" in target:
                continue
            else:
                path = (page.parent / target).resolve()
            if not path.exists():
                broken.append(f"{page.relative_to(ROOT)} -> {target}")
    assert not broken, "broken links: " + ", ".join(broken)


def test_commands_in_docs_exist():
    from taskforge.cli import build_parser
    import argparse
    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    known = set(sub.choices)
    unknown = []
    for page in DOCS.rglob("*.md"):
        if "_workflow" in page.parts:
            continue
        for cmd in re.findall(r"(?:taskforge|python -m taskforge)[ \t]+([a-z][a-z-]+)", page.read_text()):
            if cmd not in known and cmd not in {"docgen"}:
                unknown.append(f"{page.relative_to(ROOT)}: {cmd}")
    assert not unknown, "commands that do not exist: " + ", ".join(unknown)
