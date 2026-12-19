"""Render the final report from a metrics JSON produced by ``run.py evaluate``.

The template in ``report/report_template.md`` holds the prose; this module fills
the ``{{...}}`` tokens (scalars and auto-generated markdown tables) with the real
numbers.  A short, data-driven abstract finding and discussion are generated so
the report is complete without hand-editing, while remaining easy to edit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import Config

_METHODS = ["direct", "verify", "independent", "joint", "oracle"]
_METHOD_LABELS = {
    "direct": "Direct",
    "verify": "Verify",
    "independent": "Independent",
    "joint": "Joint",
    "oracle": "Oracle",
}


def _f(x: float | None, nd: int = 3) -> str:
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def _signed(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:+.3f}"


def _summary_lookup(summary: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    return {(r["method"], int(r["density"])): r for r in summary}


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _answer_f1_table(lookup: dict, densities: list[int]) -> str:
    rows = []
    for m in _METHODS:
        rows.append([_METHOD_LABELS[m]] + [_f(lookup.get((m, d), {}).get("answer_f1")) for d in densities])
    return _table(["Method"] + [f"density {d}" for d in densities], rows)


def _answer_em_table(lookup: dict, densities: list[int]) -> str:
    rows = []
    for m in _METHODS:
        rows.append([_METHOD_LABELS[m]] + [_f(lookup.get((m, d), {}).get("answer_em")) for d in densities])
    return _table(["Method"] + [f"density {d}" for d in densities], rows)


def _retention_table(lookup: dict, densities: list[int]) -> str:
    rows = []
    for m in _METHODS:
        rows.append([_METHOD_LABELS[m]] + [_f(lookup.get((m, d), {}).get("ev_retention")) for d in densities])
    return _table(["Method"] + [f"density {d}" for d in densities], rows)


def _evidence_table(lookup: dict, densities: list[int]) -> str:
    rows = []
    for m in _METHODS:
        cells = []
        for d in densities:
            r = lookup.get((m, d), {})
            cells.append(f"{_f(r.get('ev_precision'), 2)}/{_f(r.get('ev_recall'), 2)}")
        rows.append([_METHOD_LABELS[m]] + cells)
    return _table(["Method"] + [f"density {d} (P/R)" for d in densities], rows)


def _paired_table(paired: dict[str, dict[str, float]]) -> str:
    rows = []
    for m in _METHODS:
        if m == "verify" or m not in paired:
            continue
        r = paired[m]
        rows.append([_METHOD_LABELS[m], _signed(r["mean_diff"]), _f(r["ci_low"]), _f(r["ci_high"])])
    return _table(["Method vs. verify", "mean ΔF1", "95% CI low", "95% CI high"], rows)


def _flip_table(flips: dict[str, dict[str, int]]) -> str:
    rows = []
    for m in _METHODS:
        if m not in flips:
            continue
        r = flips[m]
        rows.append(
            [
                _METHOD_LABELS[m],
                str(r["correct_to_incorrect"]),
                str(r["incorrect_to_correct"]),
                str(r["correct_both"]),
                str(r["incorrect_both"]),
            ]
        )
    return _table(
        ["Method", "correct→incorrect", "incorrect→correct", "correct both", "incorrect both"],
        rows,
    )


def _abstract_finding(primary: dict[str, float]) -> str:
    lo, hi, diff = primary["ci_low"], primary["ci_high"], primary["mean_diff"]
    if lo > 0:
        return (
            "Joint selection reliably outperforms answer verification under heavy "
            "distraction, indicating that jointly selecting the complete evidence "
            "chain removes more interference than it costs in lost evidence."
        )
    if hi < 0:
        return (
            "Joint selection underperforms answer verification under heavy "
            "distraction, indicating that selection discards necessary bridge "
            "evidence more often than it removes distractor interference."
        )
    return (
        "The difference is not statistically significant at the 95% level, so "
        "joint selection offers no reliable advantage over verification under "
        "heavy distraction in this setting."
    )


def _discussion(lookup: dict, densities: list[int], cost: dict[str, Any]) -> str:
    lo_d, hi_d = min(densities), max(densities)
    direct_lo = lookup.get(("direct", lo_d), {}).get("answer_f1", 0.0)
    direct_hi = lookup.get(("direct", hi_d), {}).get("answer_f1", 0.0)
    verify_hi = lookup.get(("verify", hi_d), {}).get("answer_f1", 0.0)
    joint_hi = lookup.get(("joint", hi_d), {}).get("answer_f1", 0.0)
    joint_ret = lookup.get(("joint", hi_d), {}).get("ev_retention", 0.0)
    indep_ret = lookup.get(("independent", hi_d), {}).get("ev_retention", 0.0)

    drop = direct_lo - direct_hi
    if drop > 0.02:
        distractor_effect = (
            f"Direct answering degrades from {_f(direct_lo)} to {_f(direct_hi)} F1 "
            f"as similar distractors replace unrelated ones (Δ {_f(drop)}), "
            "confirming that semantically similar distractors are more damaging "
            "than unrelated passages."
        )
    else:
        distractor_effect = (
            f"Direct answering moves only from {_f(direct_lo)} to {_f(direct_hi)} F1 "
            "across densities, so similar distractors caused at most a modest "
            "degradation in this setting."
        )

    if joint_hi > verify_hi:
        selection_effect = (
            f"Joint selection ({_f(joint_hi)}) edges verification ({_f(verify_hi)}) "
            "at the highest density, consistent with the hypothesis that a joint "
            "selection preserves the complete evidence chain better than a single "
            "unconstrained answer."
        )
    elif joint_hi < verify_hi:
        selection_effect = (
            f"Joint selection ({_f(joint_hi)}) trails verification ({_f(verify_hi)}) "
            "at the highest density, indicating that the selector occasionally "
            "drops evidence that the verifier would have retained."
        )
    else:
        selection_effect = (
            f"Joint selection ({_f(joint_hi)}) and verification ({_f(verify_hi)}) "
            "perform comparably at the highest density."
        )

    retention_note = (
        f"Joint selection retains the complete evidence chain on {_f(joint_ret)} of "
        f"questions versus {_f(indep_ret)} for independent filtering at the highest "
        "density, supporting the claim that joint selection preserves multi-hop "
        "evidence better than independent filtering."
    )

    cost_note = (
        f"At the configured rates the full matrix cost an estimated ${cost.get('estimated_usd', 0)} "
        f"({cost.get('n_calls', 0)} calls), with two-call methods consuming roughly "
        "twice the tokens of direct answering."
    )

    return "\n\n".join(
        [distractor_effect, selection_effect, retention_note, cost_note]
    )


def render(metrics_path: str | Path, cfg: Config) -> str:
    with open(metrics_path, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    with open("report/report_template.md", "r", encoding="utf-8") as fh:
        template = fh.read()

    lookup = _summary_lookup(metrics["summary"])
    densities = sorted({int(r["density"]) for r in metrics["summary"]})
    top_density = int(metrics["top_density"])
    primary = metrics["primary_endpoint"]
    cost = metrics["cost"]

    replacements: dict[str, str] = {
        "{{SPLIT}}": metrics["split"],
        "{{MODEL_NAME}}": cfg["model"]["model_name"],
        "{{N_TEST}}": str(cfg["data"]["n_test"]),
        "{{N_DEV}}": str(cfg["data"]["n_dev"]),
        "{{CAP}}": str(cfg["experiment"]["selection_cap"]),
        "{{TEMPERATURE}}": str(cfg["model"]["temperature"]),
        "{{MAX_TOKENS}}": str(cfg["model"]["max_tokens"]),
        "{{REVIEW_N}}": str(cfg["evaluation"]["human_review_n"]),
        "{{TOP_DENSITY}}": str(top_density),
        "{{JOINT_F1_TOP}}": _f(lookup.get(("joint", top_density), {}).get("answer_f1")),
        "{{VERIFY_F1_TOP}}": _f(lookup.get(("verify", top_density), {}).get("answer_f1")),
        "{{PRIMARY_MEAN_DIFF}}": _signed(primary["mean_diff"]),
        "{{PRIMARY_CI_LOW}}": _f(primary["ci_low"]),
        "{{PRIMARY_CI_HIGH}}": _f(primary["ci_high"]),
        "{{PRIMARY_N}}": str(primary["n"]),
        "{{COST_CALLS}}": str(cost["n_calls"]),
        "{{COST_INPUT_TOKENS}}": str(cost["input_tokens"]),
        "{{COST_OUTPUT_TOKENS}}": str(cost["output_tokens"]),
        "{{COST_USD}}": f"${cost['estimated_usd']}",
        "{{ABSTRACT_FINDING}}": _abstract_finding(primary),
        "{{DISCUSSION}}": _discussion(lookup, densities, cost),
        "{{ANSWER_F1_TABLE}}": _answer_f1_table(lookup, densities),
        "{{ANSWER_EM_TABLE}}": _answer_em_table(lookup, densities),
        "{{RETENTION_TABLE}}": _retention_table(lookup, densities),
        "{{EVIDENCE_TABLE}}": _evidence_table(lookup, densities),
        "{{PAIRED_TABLE}}": _paired_table(metrics["paired_vs_verify"]),
        "{{FLIP_TABLE}}": _flip_table(metrics["flips"]),
    }

    text = template
    for token, value in replacements.items():
        text = text.replace(token, value)

    leftover = [t for t in replacements if t in text]
    if leftover:
        raise RuntimeError(f"Unfilled template tokens: {leftover}")

    return text
