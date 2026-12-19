"""Controlled context construction.

For every sampled question we keep the two annotated *gold* paragraphs fixed and
build four contexts with the same paragraph count (10) and a varying mix of
distractors:

    density 0 : 2 gold + 8 unrelated
    density 2 : 2 gold + 6 unrelated + 2 similar
    density 4 : 2 gold + 4 unrelated + 4 similar
    density 8 : 2 gold + 0 unrelated + 8 similar

*Similar* distractors are the top-8 BM25 matches to the question text drawn from
the non-supporting paragraphs of out-of-sample questions.  *Unrelated*
distractors are 8 paragraphs sampled uniformly (seeded) from the same pool.
Both exclude any paragraph whose title collides with a gold title.

Ordering is fixed per (question, density) so that every method sees an identical
context in an identical order.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .bm25 import BM25
from .config import Config
from .data import is_clean, load_items


def _token_count(text: str) -> int:
    return len(text.split())


def build_contexts(cfg: Config) -> dict[str, Any]:
    items = load_items(cfg["data"]["raw_json"])
    clean = [it for it in items if is_clean(it)]
    clean_by_id = {it["id"]: it for it in clean}

    with open("data/processed/splits.json", "r", encoding="utf-8") as fh:
        split = json.load(fh)
    sampled_ids = set(split["dev"]) | set(split["test"])

    # --- Build the out-of-sample paragraph pool -----------------------------
    pool: list[dict[str, Any]] = []  # {title, text, source_qid}
    for it in clean:
        if it["id"] in sampled_ids:
            continue
        for para in it["paragraphs"]:
            if not para["is_gold"]:
                pool.append({"title": para["title"], "text": para["text"], "source_qid": it["id"]})

    pool_texts = [p["text"] for p in pool]
    bm25 = BM25().fit(pool_texts)

    rng_pool = random.Random(cfg["data"]["seed"])
    seed = cfg["data"]["seed"]
    n_distractor = cfg["data"]["n_distractor"]

    contexts: dict[str, Any] = {}
    for qid in sorted(sampled_ids):
        it = clean_by_id[qid]
        gold_titles = set(it["gold_titles"])
        gold_paras = [p for p in it["paragraphs"] if p["is_gold"]]

        # Similar: top-BM25 paragraphs excluding gold-title collisions.
        top_indices = bm25.top_indices(it["question"], n_distractor * 4)
        similar: list[dict[str, Any]] = []
        for idx in top_indices:
            p = pool[idx]
            if p["title"] in gold_titles:
                continue
            similar.append({"title": p["title"], "text": p["text"], "source_qid": p["source_qid"]})
            if len(similar) == n_distractor:
                break

        # Unrelated: seeded uniform sample from the pool, excluding gold-title
        # collisions and the paragraphs already chosen as similar.
        used_titles = {p["title"] for p in similar} | gold_titles
        eligible = [i for i in range(len(pool)) if pool[i]["title"] not in used_titles]
        unrelated: list[dict[str, Any]] = []
        for i in rng_pool.sample(eligible, n_distractor):
            p = pool[i]
            unrelated.append({"title": p["title"], "text": p["text"], "source_qid": p["source_qid"]})

        densities: dict[str, list[dict[str, Any]]] = {}
        for d in cfg["experiment"]["densities"]:
            d = int(d)
            chosen = []
            chosen += [
                {"title": p["title"], "text": p["text"], "role": "gold", "is_gold": True, "is_similar": False}
                for p in gold_paras
            ]
            chosen += [
                {"title": p["title"], "text": p["text"], "role": "unrelated", "is_gold": False, "is_similar": False}
                for p in unrelated[: n_distractor - d]
            ]
            chosen += [
                {"title": p["title"], "text": p["text"], "role": "similar", "is_gold": False, "is_similar": True}
                for p in similar[:d]
            ]
            # Fixed shuffle per (qid, density).
            rng = random.Random(f"{seed}-{qid}-{d}")
            rng.shuffle(chosen)
            for order, para in enumerate(chosen):
                para["order"] = order
                para["n_tokens"] = _token_count(para["text"])
            densities[str(d)] = chosen

        contexts[qid] = {
            "question": it["question"],
            "answer": it["answer"],
            "type": it["type"],
            "gold_titles": list(gold_titles),
            "n_tokens_gold": [_token_count(p["text"]) for p in gold_paras],
            "densities": densities,
        }

    return contexts


def save_contexts(cfg: Config) -> Path:
    contexts = build_contexts(cfg)
    proc_dir = Path("data/processed")
    proc_dir.mkdir(parents=True, exist_ok=True)
    path = proc_dir / "contexts.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(contexts, fh, ensure_ascii=False, indent=2)
    return path
