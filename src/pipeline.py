"""Experiment orchestrator.

Runs the method matrix over every (question, density) pair with bounded
concurrency, appends one JSON line per completed unit to a results file, and
resumes by skipping units already present.  The oracle method is density-
invariant (it uses only the gold paragraphs), so it runs once per question and
is recorded with ``density == "any"``.

Call accounting for the core matrix (200 test questions, 4 densities):
direct 800, verify 1600, independent 1600, joint 1600, oracle 200 => 5800 calls.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .config import Config
from .llm import LLMClient
from .methods import direct, independent, joint, oracle, verify

_SELECTION_METHODS = {"independent", "joint"}


def _unit_key(qid: str, density: str, method: str, cap: int) -> tuple[str, str, str, int]:
    return (qid, density, method, cap)


def _load_done(path: Path) -> set[tuple[str, str, str, int]]:
    done: set[tuple[str, str, str, int]] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, KeyError):
                continue
            if "error" in row:
                continue  # failed units stay retryable, never marked done
            done.add(_unit_key(row["qid"], str(row["density"]), row["method"], row.get("cap", 0)))
    return done


def run_experiment(
    cfg: Config,
    contexts: dict[str, Any],
    qids: list[str],
    out_path: str | Path,
    methods: list[str] | None = None,
    cap: int | None = None,
    densities: list[int] | None = None,
    max_workers: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Execute the matrix and return summary counters."""
    methods = methods or cfg["experiment"]["methods"]
    cap = cfg["experiment"]["selection_cap"] if cap is None else cap
    densities = cfg["experiment"]["densities"] if densities is None else densities
    max_workers = max_workers or cfg["experiment"]["max_workers"]

    qids = sorted(qids)
    if limit is not None:
        qids = qids[:limit]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_path)

    client = LLMClient(cfg)

    tasks: list[dict[str, Any]] = []
    for qid in qids:
        for d in densities:
            for m in methods:
                if m == "oracle":
                    continue
                if _unit_key(qid, str(d), m, cap) not in done:
                    tasks.append({"qid": qid, "density": str(d), "method": m, "cap": cap})
        if "oracle" in methods and _unit_key(qid, "any", "oracle", cap) not in done:
            tasks.append({"qid": qid, "density": "any", "method": "oracle", "cap": cap})

    if not tasks:
        return {"total": 0, "new": 0, "skipped": len(done)}

    started = time.time()

    def _run(task: dict[str, Any]) -> dict[str, Any]:
        qid = task["qid"]
        qctx = contexts[qid]
        question = qctx["question"]
        density = task["density"]
        method = task["method"]
        paragraphs = qctx["densities"][density] if density != "any" else qctx["densities"][str(densities[0])]

        if method == "direct":
            rec = direct(client, question, paragraphs)
        elif method == "verify":
            rec = verify(client, question, paragraphs)
        elif method == "independent":
            rec = independent(client, question, paragraphs, task["cap"])
        elif method == "joint":
            rec = joint(client, question, paragraphs, task["cap"])
        elif method == "oracle":
            rec = oracle(client, question, paragraphs)
        else:
            raise ValueError(f"unknown method {method}")

        rec["qid"] = qid
        rec["density"] = density
        rec["cap"] = task["cap"]
        return rec

    n_new = 0
    n_err = 0
    err_path = out_path.parent / "errors.jsonl"
    # Serial append to avoid interleaving; concurrency is inside the executor.
    # Failures go to a separate errors file so they are never marked done and
    # are retried on the next resume.
    with open(out_path, "a", encoding="utf-8") as fh, open(err_path, "a", encoding="utf-8") as efh:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_run, t): t for t in tasks}
            for fut in as_completed(futs):
                task = futs[fut]
                try:
                    rec = fut.result()
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    n_new += 1
                except Exception as exc:  # noqa: BLE001
                    n_err += 1
                    err_rec = {
                        "qid": task["qid"],
                        "density": task["density"],
                        "method": task["method"],
                        "cap": task["cap"],
                        "error": repr(exc),
                    }
                    efh.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                    efh.flush()

    elapsed = time.time() - started
    return {
        "total": len(tasks),
        "new": n_new,
        "errors": n_err,
        "skipped": len(done),
        "elapsed_s": elapsed,
        "units_per_s": n_new / elapsed if elapsed else 0.0,
    }
