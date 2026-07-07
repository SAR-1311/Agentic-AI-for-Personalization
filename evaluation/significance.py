"""Significance and confidence-interval tools for the evaluation chapter.

Pure standard library (math + random) so it adds no dependency and runs in
seconds on a results JSON file. Provides:

  * wilson_interval(k, n)            — the CI already used in the dissertation.
  * binomial_test_ge(k, n, p0)       — exact one-sided p-value for "system beats
                                        a published baseline of accuracy p0".
  * bootstrap_accuracy_ci(marks)     — non-parametric CI on an accuracy.
  * bootstrap_paired_diff(a, b)      — CI on the accuracy *difference* between
                                        two runs on the same questions (used by
                                        the ablation study).

Run directly on a results file to print a significance report:

    python -m evaluation.significance results/pm_n300.json
"""
from __future__ import annotations

import json
import math
import random
import sys

# Published PersonaMem v1 baselines (accuracy as a fraction). Source: cite these
# to the PersonaMem paper / leaderboard in the dissertation.
PERSONAMEM_BASELINES = {
    "EverMemOS": 0.532,
    "MemOS": 0.507,
    "Mem0": 0.439,
    "Zep": 0.434,
    "memU": 0.387,
}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (k successes of n)."""
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def binomial_test_ge(k: int, n: int, p0: float) -> float:
    """Exact one-sided p-value: P(X >= k) under X ~ Binomial(n, p0).

    Tests H0: the system's true accuracy is <= p0 (the baseline) against
    H1: it is greater. A small p-value means the observed k correct is unlikely
    if the system were really no better than the baseline.
    """
    if k <= 0:
        return 1.0
    p = 0.0
    for x in range(k, n + 1):
        p += math.comb(n, x) * (p0 ** x) * ((1 - p0) ** (n - x))
    return min(1.0, p)


def bootstrap_accuracy_ci(marks: list[bool], iters: int = 10000,
                          seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI on accuracy from a list of per-question booleans."""
    if not marks:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(marks)
    accs = []
    for _ in range(iters):
        sample = [marks[rng.randrange(n)] for _ in range(n)]
        accs.append(sum(sample) / n)
    accs.sort()
    lo = accs[int((alpha / 2) * iters)]
    hi = accs[int((1 - alpha / 2) * iters)]
    return (lo, hi)


def bootstrap_paired_diff(full: list[bool], ablated: list[bool],
                          iters: int = 10000, seed: int = 42,
                          alpha: float = 0.05) -> dict:
    """CI on (full_accuracy - ablated_accuracy) over the SAME questions.

    `full[i]` and `ablated[i]` must be the correctness of the same question i
    under the full system and the ablated system. Returns the point estimate,
    the CI, and a bootstrap two-sided p-value for "difference != 0".
    """
    assert len(full) == len(ablated), "paired runs must cover the same questions"
    n = len(full)
    rng = random.Random(seed)
    point = (sum(full) - sum(ablated)) / n
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(full[i] - ablated[i] for i in idx) / n
        diffs.append(d)
    diffs.sort()
    lo = diffs[int((alpha / 2) * iters)]
    hi = diffs[int((1 - alpha / 2) * iters)]
    # Two-sided bootstrap p-value: fraction of resamples on the far side of 0.
    if point >= 0:
        p = 2 * sum(1 for d in diffs if d <= 0) / iters
    else:
        p = 2 * sum(1 for d in diffs if d >= 0) / iters
    return {"diff": point, "ci": (lo, hi), "p_value": min(1.0, p)}


def report(results_path: str) -> None:
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)
    marks = [bool(r["correct"]) for r in data["results"]]
    k, n = sum(marks), len(marks)
    acc = k / n if n else 0.0

    print("=" * 70)
    print(f"Significance report  —  {results_path}")
    print("=" * 70)
    print(f"  accuracy            : {acc:.3f}  ({k}/{n})")
    wl, wh = wilson_interval(k, n)
    print(f"  Wilson 95% CI       : [{wl:.3f}, {wh:.3f}]")
    bl, bh = bootstrap_accuracy_ci(marks)
    print(f"  bootstrap 95% CI    : [{bl:.3f}, {bh:.3f}]")
    print()
    print("  one-sided binomial test vs published baselines")
    print("  (H1: system accuracy > baseline)")
    for name, p0 in PERSONAMEM_BASELINES.items():
        p = binomial_test_ge(k, n, p0)
        verdict = "significant" if p < 0.05 else "not significant"
        print(f"    vs {name:<10} (p0={p0:.3f}) : p = {p:.4f}  ({verdict} at 0.05)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m evaluation.significance <results.json>")
        sys.exit(1)
    report(sys.argv[1])