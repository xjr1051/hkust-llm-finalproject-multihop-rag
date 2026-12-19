#!/usr/bin/env python
"""Command-line driver for the COMP4901B group project.

Subcommands
-----------
prepare                 Download data, build splits and contexts, snapshot config.
run --split DEV --limit N   Run the method matrix (resumable), writing JSONL.
evaluate --split DEV    Score answers/evidence, bootstrap stats, plots, analysis.
all                     prepare -> run (dev + test) -> evaluate.

Example
-------
    python run.py prepare
    python run.py run --split dev --limit 20     # 20-question pilot
    python run.py run --split dev
    python run.py run --split test
    python run.py evaluate --split test
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import load_config
from src.data import download_hotpot
from src.contexts import save_contexts
from src.evaluate import evaluate, summarize
from src.plots import (
    accuracy_vs_cost,
    accuracy_vs_density,
    em_vs_density,
    evidence_vs_density,
    precision_vs_density,
    recall_vs_density,
)
from src.pipeline import run_experiment
from src.splits import save_splits
from src import analyze, stats, report as report_mod


def _split_dir(cfg, split: str) -> Path:
    return Path(cfg["outputs"]["dev_dir" if split == "dev" else "test_dir"])


def cmd_prepare(cfg) -> None:
    download_hotpot(cfg)
    save_splits(cfg)
    save_contexts(cfg)

    # Reproducibility snapshot: config (no credentials) + prompts + versions.
    repro = Path(cfg["outputs"]["repro_dir"])
    repro.mkdir(parents=True, exist_ok=True)
    (repro / "config.json").write_text(cfg.snapshot(), encoding="utf-8")

    from src import prompts

    prompt_snapshot = {
        name: getattr(prompts, name)
        for name in (
            "DIRECT_SYSTEM", "DIRECT_USER_TMPL",
            "VERIFY_SYSTEM", "VERIFY_USER_TMPL",
            "INDEPENDENT_SYSTEM", "INDEPENDENT_USER_TMPL",
            "JOINT_SYSTEM", "JOINT_USER_TMPL",
            "SUBSET_SYSTEM", "SUBSET_USER_TMPL",
        )
    }
    (repro / "prompts.json").write_text(
        json.dumps(prompt_snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def pip_freeze() -> dict[str, str]:
        try:
            out = subprocess.run(
                [sys.executable, "-m", "pip", "freeze"],
                capture_output=True, text=True, check=True, timeout=120,
            ).stdout
            return dict(line.split("==", 1) for line in out.splitlines() if "==" in line)
        except Exception as exc:  # noqa: BLE001
            return {"error": repr(exc)}

    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pip_freeze(),
    }
    (repro / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    print("Prepared data, splits, contexts, and reproducibility snapshot.")


def cmd_run(cfg, split: str, limit: int | None) -> None:
    with open("data/processed/splits.json", "r", encoding="utf-8") as fh:
        splits = json.load(fh)
    with open("data/processed/contexts.json", "r", encoding="utf-8") as fh:
        contexts = json.load(fh)

    qids = splits[split]
    out_path = _split_dir(cfg, split) / "results.jsonl"
    summary = run_experiment(cfg, contexts, qids, out_path, limit=limit)
    print(json.dumps(summary, indent=2))


def cmd_evaluate(cfg, split: str) -> None:
    with open("data/processed/contexts.json", "r", encoding="utf-8") as fh:
        contexts = json.load(fh)
    results_path = _split_dir(cfg, split) / "results.jsonl"
    results_dir = Path(cfg["outputs"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    df = evaluate(results_path, contexts)
    summary = summarize(df)
    df.to_csv(results_dir / f"{split}_per_question.csv", index=False)
    summary.to_csv(results_dir / f"{split}_summary.csv", index=False)

    # Primary endpoint: paired joint-vs-verify F1 at the highest density.
    top_density = max(summary["density"])
    primary = stats.paired_comparisons(df, "joint", "verify", top_density)
    all_paired = stats.all_paired_differences(df, top_density, reference="verify")

    # Flip analysis at the top density relative to the unrelated condition.
    flips = {m: stats.flip_table(df, m) for m in sorted(set(df["method"]))}

    # Failure taxonomy + human-review sample.
    labeled = analyze.classify(df, contexts)
    failure = analyze.failure_counts(labeled)
    failure.to_csv(results_dir / f"{split}_failure_counts.csv", index=False)

    with open(results_path, "r", encoding="utf-8") as fh:
        raw = [json.loads(l) for l in fh if l.strip()]
    review = analyze.human_review_sheet(
        df, contexts, raw, n=cfg["evaluation"]["human_review_n"]
    )
    review.to_csv(results_dir / f"{split}_human_review.csv", index=False)

    # Cost estimate from measured tokens.
    tokens = raw_tokens(results_path)
    cost = estimate_cost(cfg, tokens)

    # Figures.
    accuracy_vs_density(summary, results_dir / f"{split}_accuracy_vs_density.png")
    em_vs_density(summary, results_dir / f"{split}_em_vs_density.png")
    precision_vs_density(summary, results_dir / f"{split}_precision_vs_density.png")
    recall_vs_density(summary, results_dir / f"{split}_recall_vs_density.png")
    evidence_vs_density(summary, results_dir / f"{split}_evidence_retention.png")
    accuracy_vs_cost(summary, results_dir / f"{split}_accuracy_vs_cost.png")

    report = {
        "split": split,
        "top_density": int(top_density),
        "primary_endpoint": primary,
        "paired_vs_verify": all_paired,
        "flips": flips,
        "cost": cost,
        "summary": summary.to_dict(orient="records"),
    }
    (results_dir / f"{split}_report_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def raw_tokens(results_path: Path) -> dict[str, int]:
    in_tok = out_tok = calls = 0
    with open(results_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:
                continue
            in_tok += int(r.get("input_tokens", 0))
            out_tok += int(r.get("output_tokens", 0))
            calls += int(r.get("n_calls", 0))
    return {"input_tokens": in_tok, "output_tokens": out_tok, "n_calls": calls}


def estimate_cost(cfg, tokens: dict[str, int]) -> dict[str, float]:
    p = cfg["pricing"]
    cost = (
        tokens["input_tokens"] / 1e6 * p["usd_per_mtok_in"]
        + tokens["output_tokens"] / 1e6 * p["usd_per_mtok_out"]
    )
    return {
        "n_calls": tokens["n_calls"],
        "input_tokens": tokens["input_tokens"],
        "output_tokens": tokens["output_tokens"],
        "estimated_usd": round(cost, 4),
    }


def cmd_report(cfg, split: str) -> None:
    metrics_path = Path(cfg["outputs"]["results_dir"]) / f"{split}_report_metrics.json"
    text = report_mod.render(metrics_path, cfg)
    out = Path("report") / "final_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "run", "evaluate", "report", "all"])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default="config/config.json")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.command == "prepare":
        cmd_prepare(cfg)
    elif args.command == "run":
        cmd_run(cfg, args.split, args.limit)
    elif args.command == "evaluate":
        cmd_evaluate(cfg, args.split)
    elif args.command == "report":
        cmd_report(cfg, args.split)
    elif args.command == "all":
        cmd_prepare(cfg)
        cmd_run(cfg, "dev", None)
        cmd_run(cfg, "test", None)
        cmd_evaluate(cfg, "dev")
        cmd_evaluate(cfg, "test")
        cmd_report(cfg, "test")


if __name__ == "__main__":
    main()
