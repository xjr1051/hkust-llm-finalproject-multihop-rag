"""Failure analysis and human-review sampling.

Auto-labels each (question, method, density) record with a coarse failure
category using the evidence metrics, then draws a stratified sample for the
two-reviewer faithfulness pass described in the proposal.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

# Failure categories (auto-detected subset of the proposal taxonomy).
CATEGORIES = [
    "correct",
    "missing_bridge_evidence",     # gold not fully selected AND answer wrong
    "distractor_adoption",         # non-gold selected AND answer wrong
    "reasoning_error_full_evidence",  # gold fully selected BUT answer wrong
    "unsupported_citation",        # answer right but no gold selected (proxy)
    "abstention",                  # empty answer while gold non-empty
    "other_error",
]


def _label(row: pd.Series, gold_answer: str) -> str:
    answer_ok = bool(row["answer_em"])
    empty_answer = not str(gold_answer).strip() or str(row.get("answer", "")).strip() == ""
    full_evidence = bool(row["ev_retention"])
    no_gold = row["ev_recall"] == 0.0
    has_distractor = row["ev_precision"] < 1.0

    if answer_ok:
        if no_gold:
            return "unsupported_citation"
        return "correct"
    # answer wrong
    if empty_answer:
        return "abstention"
    if full_evidence:
        return "reasoning_error_full_evidence"
    if has_distractor and no_gold:
        return "distractor_adoption"
    if not full_evidence:
        return "missing_bridge_evidence"
    return "other_error"


def classify(df: pd.DataFrame, contexts: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    df["gold_answer"] = df["qid"].map(lambda q: contexts[q]["answer"])
    df["failure"] = df.apply(lambda r: _label(r, r["gold_answer"]), axis=1)
    return df


def failure_counts(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["method", "density", "failure"])
        .size()
        .rename("count")
        .reset_index()
    )


def human_review_sheet(
    df: pd.DataFrame,
    contexts: dict[str, Any],
    results: list[dict[str, Any]],
    n: int = 60,
    seed: int = 0,
) -> pd.DataFrame:
    """Stratified sample of (method, correctness) for two-reviewer adjudication."""
    labeled = classify(df, contexts)
    # Build lookup for raw model output (answer + cited paragraphs).  Oracle is
    # stored once per question with density "any".
    raw_by_key = {
        (r["qid"], str(r["density"]), r["method"]): r for r in results if "error" not in r
    }

    labeled["correctness"] = labeled["answer_em"].map({1: "correct", 0: "incorrect"})

    rng = random.Random(seed)
    cells = list(labeled.groupby(["method", "correctness"]))
    per_cell = max(1, n // len(cells))
    sampled = pd.concat(
        [g.sample(n=min(len(g), per_cell), random_state=rng.randint(0, 2**31)) for _, g in cells]
    )

    rows: list[dict[str, Any]] = []
    for _, r in sampled.iterrows():
        qctx = contexts[r["qid"]]
        raw_density = "any" if r["method"] == "oracle" else str(r["density"])
        raw = raw_by_key.get((r["qid"], raw_density, r["method"]), {})
        if r["method"] == "oracle":
            # Oracle always selects the gold paragraphs; report them directly so
            # the reviewer sheet is correct for every sampled density.
            sel_titles = list(qctx["gold_titles"])
        else:
            paras = qctx["densities"][str(r["density"])]
            sel_titles = [paras[i]["title"] for i in raw.get("selection", []) if 0 <= i < len(paras)]
        rows.append(
            {
                "qid": r["qid"],
                "density": r["density"],
                "method": r["method"],
                "question": qctx["question"],
                "gold_answer": qctx["answer"],
                "model_answer": raw.get("answer", ""),
                "selected_paragraphs": json.dumps(sel_titles, ensure_ascii=False),
                "gold_paragraphs": json.dumps(qctx["gold_titles"], ensure_ascii=False),
                "auto_label": r["failure"],
                "reviewer_1_verdict": "",
                "reviewer_2_verdict": "",
                "adjudicated_verdict": "",
            }
        )
    return pd.DataFrame(rows)
