"""Paired statistics with question-level bootstrap.

The primary endpoint is the paired answer-F1 difference between joint selection
and answer verification at the highest distractor density, reported with a 95%
question-level bootstrap confidence interval.  Multiple density variants of the
same question are correlated observations; for a *within one density* paired
comparison each question contributes one pair, and we resample questions.
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap CI for mean(a - b), resampling question indices."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape and a.ndim == 1
    n = a.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = (a[idx] - b[idx]).mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean_diff": float(a.mean() - b.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(n),
        "n_boot": int(n_boot),
    }


def paired_comparisons(df, method_a: str, method_b: str, density: int) -> dict[str, float]:
    """Paired F1 comparison of two methods at one density (aligned by question)."""
    sub = df[df["density"] == density]
    a = sub[sub["method"] == method_a].set_index("qid")["answer_f1"]
    b = sub[sub["method"] == method_b].set_index("qid")["answer_f1"]
    common = a.index.intersection(b.index)
    a = a.loc[common].to_numpy()
    b = b.loc[common].to_numpy()
    return paired_bootstrap(a, b)


def all_paired_differences(df, density: int, reference: str = "verify") -> dict[str, dict[str, float]]:
    """Paired F1 of every method against a reference at one density."""
    out: dict[str, dict[str, float]] = {}
    methods = sorted(set(df["method"]))
    for m in methods:
        if m == reference:
            continue
        out[m] = paired_comparisons(df, m, reference, density)
    return out


def flip_table(df, method: str, from_density: int = 0, to_density: int = 8) -> dict[str, int]:
    """Correct-to-incorrect flips and the reverse, per method."""
    a = df[(df["method"] == method) & (df["density"] == from_density)].set_index("qid")["answer_em"]
    b = df[(df["method"] == method) & (df["density"] == to_density)].set_index("qid")["answer_em"]
    common = a.index.intersection(b.index)
    a, b = a.loc[common].to_numpy(), b.loc[common].to_numpy()
    return {
        "n": int(len(common)),
        "correct_to_incorrect": int(((a == 1) & (b == 0)).sum()),
        "incorrect_to_correct": int(((a == 0) & (b == 1)).sum()),
        "correct_both": int(((a == 1) & (b == 1)).sum()),
        "incorrect_both": int(((a == 0) & (b == 0)).sum()),
    }
