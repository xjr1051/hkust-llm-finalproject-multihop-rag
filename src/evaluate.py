"""Official-style answer metrics and evidence metrics.

Answer scoring follows the HotpotQA evaluation exactly: case-folding, punctuation
removal, article removal, then whitespace normalisation, with exact-match and
token-level F1 (multiset intersection).  Evidence metrics compare the paragraph
*positions* a method selected against the two annotated gold positions, so they
are immune to the repeated distractor titles that occur in the HotpotQA pool.
"""

from __future__ import annotations

import json
import re
import string
from pathlib import Path
from typing import Any

import pandas as pd

_ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLE_RE.sub(" ", s)
    return " ".join(s.split())


def _tokens(s: str) -> list[str]:
    return normalize_answer(s).split()


def answer_f1(pred: str, gold: str) -> float:
    pred_tok = _tokens(pred)
    gold_tok = _tokens(gold)
    if not pred_tok or not gold_tok:
        return 0.0
    common = 0
    gold_remaining = list(gold_tok)
    for t in pred_tok:
        if t in gold_remaining:
            common += 1
            gold_remaining.remove(t)
    if common == 0:
        return 0.0
    prec = common / len(pred_tok)
    rec = common / len(gold_tok)
    return 2 * prec * rec / (prec + rec)


def answer_em(pred: str, gold: str) -> int:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p == g and p != "":
        return 1
    return 0


def evidence_metrics(selected: set[int], gold: set[int]) -> tuple[float, float, int]:
    if not selected:
        return 0.0, 0.0, 0
    prec = len(selected & gold) / len(selected)
    rec = len(selected & gold) / len(gold) if gold else 0.0
    retention = int(gold <= selected)
    return prec, rec, retention


def load_results(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a truncated final line after a crash
            if "error" in row:
                continue
            rows.append(row)
    return rows


def evaluate(results_path: str | Path, contexts: dict[str, Any]) -> pd.DataFrame:
    rows = load_results(results_path)
    records: list[dict[str, Any]] = []
    for r in rows:
        qid = r["qid"]
        method = r["method"]
        density = r["density"]
        qctx = contexts[qid]
        gold_titles = qctx["gold_titles"]
        answer = r.get("answer", "")

        if method == "oracle":
            # Oracle is density-invariant: it selects exactly the gold positions.
            paras0 = qctx["densities"]["0"]
            gold_idx = {i for i, p in enumerate(paras0) if p["is_gold"]}
            sel_idx = set(gold_idx)
            dens = list(qctx["densities"].keys())
        else:
            paras = qctx["densities"][str(density)]
            gold_idx = {i for i, p in enumerate(paras) if p["is_gold"]}
            sel_idx = set(r.get("selection", []))
            dens = [str(density)]

        prec, rec, retention = evidence_metrics(sel_idx, gold_idx)
        f1 = answer_f1(answer, qctx["answer"])
        em = answer_em(answer, qctx["answer"])

        for d in dens:
            records.append(
                {
                    "qid": qid,
                    "density": int(d),
                    "method": method,
                    "cap": r.get("cap"),
                    "type": qctx["type"],
                    "answer": answer,
                    "answer_f1": f1,
                    "answer_em": em,
                    "ev_precision": prec,
                    "ev_recall": rec,
                    "ev_retention": retention,
                    "input_tokens": r.get("input_tokens", 0),
                    "output_tokens": r.get("output_tokens", 0),
                    "latency_s": r.get("latency_s", 0.0),
                    "n_calls": r.get("n_calls", 0),
                }
            )
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics per (method, density)."""
    agg = (
        df.groupby(["method", "density"])
        .agg(
            answer_f1=("answer_f1", "mean"),
            answer_em=("answer_em", "mean"),
            ev_precision=("ev_precision", "mean"),
            ev_recall=("ev_recall", "mean"),
            ev_retention=("ev_retention", "mean"),
            n=("qid", "count"),
            input_tokens=("input_tokens", "mean"),
            output_tokens=("output_tokens", "mean"),
            latency_s=("latency_s", "mean"),
        )
        .reset_index()
    )
    return agg
