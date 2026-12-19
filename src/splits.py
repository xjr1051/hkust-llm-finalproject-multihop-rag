"""Stratified dev/test sampling.

Samples 50 development and 200 disjoint test questions from the clean HotpotQA
distractor items, stratified by question type (bridge vs. comparison) so the
natural type proportions are preserved.  Sampling is deterministic given the
seed; the released split IDs allow exact reproduction.

All variants of a question (the four distractor densities) belong to the same
split by construction, since the split operates on question IDs.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .config import Config
from .data import is_clean, load_items


def _proportional_counts(total: int, type_counts: dict[str, int]) -> dict[str, int]:
    """Allocate `total` across types in proportion to their counts (Largest Remainder)."""
    grand = sum(type_counts.values())
    raw = {t: total * c / grand for t, c in type_counts.items()}
    floor = {t: int(v) for t, v in raw.items()}
    remainder = total - sum(floor.values())
    # Distribute remaining seats by largest fractional remainder.
    order = sorted(raw, key=lambda t: raw[t] - floor[t], reverse=True)
    for i in range(remainder):
        floor[order[i]] += 1
    return floor


def build_splits(cfg: Config) -> dict[str, Any]:
    items = load_items(cfg["data"]["raw_json"])
    clean = [it for it in items if is_clean(it)]

    # Deterministic ordering by id before any sampling.
    clean.sort(key=lambda it: it["id"])

    by_type: dict[str, list[dict[str, Any]]] = {}
    for it in clean:
        by_type.setdefault(it["type"], []).append(it)

    rng = random.Random(cfg["data"]["seed"])
    n_dev = cfg["data"]["n_dev"]
    n_test = cfg["data"]["n_test"]

    dev_alloc = _proportional_counts(n_dev, {t: len(v) for t, v in by_type.items()})
    test_alloc = _proportional_counts(n_test, {t: len(v) for t, v in by_type.items()})

    dev_ids: list[str] = []
    test_ids: list[str] = []
    for typ, pool in sorted(by_type.items()):
        shuffled = list(pool)
        rng.shuffle(shuffled)
        ids = [it["id"] for it in shuffled]
        # Dev first, then test from the remainder (disjoint).
        dev_ids.extend(ids[: dev_alloc[typ]])
        test_ids.extend(ids[dev_alloc[typ] : dev_alloc[typ] + test_alloc[typ]])

    dev_ids.sort()
    test_ids.sort()

    questions = {it["id"]: it for it in clean}

    split = {
        "seed": cfg["data"]["seed"],
        "n_clean": len(clean),
        "type_counts": {t: len(v) for t, v in by_type.items()},
        "allocation": {"dev": dev_alloc, "test": test_alloc},
        "dev": dev_ids,
        "test": test_ids,
    }
    return {"split": split, "questions": questions}


def save_splits(cfg: Config) -> dict[str, Path]:
    out = build_splits(cfg)
    proc_dir = Path("data/processed")
    proc_dir.mkdir(parents=True, exist_ok=True)

    split_path = proc_dir / "splits.json"
    with open(split_path, "w", encoding="utf-8") as fh:
        json.dump(out["split"], fh, indent=2)

    q_path = proc_dir / "questions.json"
    with open(q_path, "w", encoding="utf-8") as fh:
        json.dump(out["questions"], fh, ensure_ascii=False, indent=2)

    # Released split IDs for the reproducibility package.
    repro_dir = Path(cfg["outputs"]["repro_dir"])
    repro_dir.mkdir(parents=True, exist_ok=True)
    ids = {"dev": out["split"]["dev"], "test": out["split"]["test"]}
    with open(repro_dir / "split_ids.json", "w", encoding="utf-8") as fh:
        json.dump(ids, fh, indent=2)

    return {"splits": split_path, "questions": q_path}
