"""Solve-rate statistics and difficulty calibration."""

from __future__ import annotations

import math
import re


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    k = min(k, n)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def wilson_interval(c: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a solve rate. Small n means a wide interval."""
    if n == 0:
        return (0.0, 1.0)
    p = c / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def calibrate(solve_rate: float, low: float = 0.10, high: float = 0.30, drop_above: float = 0.80) -> str:
    """Parsewave-style band: ship 10-30%, drop 0% and >= 80%, rewrite the rest."""
    if solve_rate == 0:
        return "drop_unsolved"  # golden passes, so: too hard or under-specified -> human look
    if solve_rate >= drop_above:
        return "drop_too_easy"
    if low <= solve_rate <= high:
        return "ship"
    return "rewrite_harder" if solve_rate > high else "rewrite_easier"


# --- near-duplicate detection ------------------------------------------------

def shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    if len(words) <= k:
        return {tuple(words)}
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def dedupe(tasks: list, threshold: float = 0.6) -> tuple[list, list]:
    """Keep the first of each near-duplicate group (Jaccard over word 5-grams).

    O(n^2): fine for a few thousand tasks; swap in MinHash-LSH or embeddings
    (pgvector) beyond that.
    """
    kept, dropped, seen = [], [], []
    for task in tasks:
        sig = shingles(task.prompt)
        dup_of = next((t for t, s in seen if task.entry_point == t.entry_point and jaccard(sig, s) >= threshold
                       or jaccard(sig, s) >= 0.9), None)
        if dup_of is not None:
            task.metadata["duplicate_of"] = dup_of.task_id
            dropped.append(task)
        else:
            kept.append(task)
            seen.append((task, sig))
    return kept, dropped
