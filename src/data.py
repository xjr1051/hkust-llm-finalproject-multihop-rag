"""HotpotQA loading and normalisation.

The distractor configuration of HotpotQA already ships each multi-hop question
with its candidate paragraphs (2 supporting + 8 distractors for the standard
case).  We normalise those items into plain dictionaries and provide the
helpers used by the split and context builders.

Schema of a normalised item::

    {
        "id": str,
        "question": str,
        "answer": str,
        "type": "bridge" | "comparison",
        "level": "easy" | "medium" | "hard",
        "supporting_facts": [{"title": str, "sent_id": int}, ...],
        "gold_titles": [str, ...],       # distinct supporting paragraph titles
        "paragraphs": [{"title": str, "text": str, "is_gold": bool}, ...],
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import Config

CLEAN_N_PARAGRAPHS = 10
CLEAN_N_GOLD = 2


def download_hotpot(cfg: Config, force: bool = False) -> list[dict[str, Any]]:
    """Load the HotpotQA distractor dev set, caching it as canonical JSON."""
    raw_path = Path(cfg["data"]["raw_json"])
    if raw_path.exists() and not force:
        with open(raw_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    from datasets import load_dataset  # local import keeps deps optional

    ds = load_dataset(
        cfg["data"]["hotpot_hf_repo"],
        cfg["data"]["hotpot_config"],
        split=cfg["data"]["hotpot_split"],
    )
    items = [normalise(example) for example in ds]

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_path, "w", encoding="utf-8") as fh:
        json.dump(items, fh, ensure_ascii=False, indent=2)
    return items


def normalise(example: dict[str, Any]) -> dict[str, Any]:
    """Convert an HF example into the canonical normalised item."""
    sf = example["supporting_facts"]
    supporting_facts = [
        {"title": t, "sent_id": int(s)}
        for t, s in zip(sf["title"], sf["sent_id"])
    ]
    gold_titles = _dedupe([f["title"] for f in supporting_facts])
    paragraphs = [
        {
            "title": title,
            "text": " ".join(sentences).strip(),
            "is_gold": title in gold_titles,
        }
        for title, sentences in zip(example["context"]["title"], example["context"]["sentences"])
    ]
    return {
        "id": example["id"],
        "question": example["question"],
        "answer": example["answer"],
        "type": example["type"],
        "level": example["level"],
        "supporting_facts": supporting_facts,
        "gold_titles": gold_titles,
        "paragraphs": paragraphs,
    }


def is_clean(item: dict[str, Any]) -> bool:
    """An item is usable when it has the standard 2-gold / 8-distractor layout."""
    return (
        len(item["paragraphs"]) == CLEAN_N_PARAGRAPHS
        and len(item["gold_titles"]) == CLEAN_N_GOLD
    )


def load_items(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _dedupe(values: list[str]) -> list[str]:
    seen: list[str] = []
    for v in values:
        if v not in seen:
            seen.append(v)
    return seen
