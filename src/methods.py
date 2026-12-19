"""The five post-retrieval systems under comparison.

Each method consumes a question plus an ordered list of paragraphs and returns a
record with a final answer, the evidence paragraphs it used (0-based indices
into the input list), token usage, latency, and a per-call trace for auditing.
"""

from __future__ import annotations

import time
from typing import Any

from . import prompts
from .llm import LLMClient
from .parse import extract_json


# --------------------------------------------------------------------------
# Low-level helpers
# --------------------------------------------------------------------------

def _complete(client: LLMClient, system: str, user: str) -> dict[str, Any]:
    t0 = time.time()
    text, usage = client.complete(system, user)
    latency = time.time() - t0
    return {"text": text, "usage": usage, "latency_s": latency}


def _parse_answer(text: str, n_paragraphs: int) -> tuple[str, list[int], bool]:
    """Return (answer, 1-based citations, parse_ok)."""
    obj = extract_json(text)
    if obj is None:
        return text.strip(), [], False
    answer = obj.get("answer", "")
    if not isinstance(answer, str):
        answer = ""
    raw_cits = obj.get("supporting_paragraphs", [])
    if not isinstance(raw_cits, list):
        raw_cits = []
    cits: list[int] = []
    for c in raw_cits:
        try:
            idx = int(c)
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= n_paragraphs:
            cits.append(idx)
    return answer.strip(), cits, True


def _clamp(cits: list[int], n: int) -> list[int]:
    """Convert 1-based citations to sorted unique 0-based indices."""
    out = sorted({c - 1 for c in cits if 1 <= c <= n})
    return out


def _empty_record(method: str) -> dict[str, Any]:
    return {
        "method": method,
        "answer": "",
        "selection": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_s": 0.0,
        "n_calls": 0,
        "calls": [],
    }


def _trace(call: dict[str, Any], role: str, answer: str, cits: list[int], parse_ok: bool) -> None:
    call.update(
        {
            "role": role,
            "answer_raw": answer,
            "citations_raw": cits,
            "parse_ok": parse_ok,
        }
    )


# --------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------

def direct(client: LLMClient, question: str, paragraphs: list[dict[str, Any]]) -> dict[str, Any]:
    rec = _empty_record("direct")
    system, user = prompts.build_direct(question, paragraphs)
    c = _complete(client, system, user)
    answer, cits, ok = _parse_answer(c["text"], len(paragraphs))
    _trace(c, "answer", answer, cits, ok)
    rec["calls"].append(c)
    rec["answer"] = answer
    rec["selection"] = _clamp(cits, len(paragraphs))
    rec["input_tokens"] += c["usage"]["input_tokens"]
    rec["output_tokens"] += c["usage"]["output_tokens"]
    rec["latency_s"] += c["latency_s"]
    rec["n_calls"] = 1
    return rec


def verify(client: LLMClient, question: str, paragraphs: list[dict[str, Any]]) -> dict[str, Any]:
    rec = _empty_record("verify")
    # Call 1: initial answer.
    system, user = prompts.build_direct(question, paragraphs)
    c1 = _complete(client, system, user)
    tentative, _, ok1 = _parse_answer(c1["text"], len(paragraphs))
    _trace(c1, "initial", tentative, [], ok1)
    rec["calls"].append(c1)
    # Call 2: verify/revise against the full context.
    system2, user2 = prompts.build_verify(question, tentative, paragraphs)
    c2 = _complete(client, system2, user2)
    answer, cits, ok2 = _parse_answer(c2["text"], len(paragraphs))
    _trace(c2, "verify", answer, cits, ok2)
    rec["calls"].append(c2)
    rec["answer"] = answer
    rec["selection"] = _clamp(cits, len(paragraphs))
    for c in (c1, c2):
        rec["input_tokens"] += c["usage"]["input_tokens"]
        rec["output_tokens"] += c["usage"]["output_tokens"]
        rec["latency_s"] += c["latency_s"]
    rec["n_calls"] = 2
    return rec


def _select_and_answer(
    client: LLMClient,
    question: str,
    paragraphs: list[dict[str, Any]],
    selected: list[int],
    method: str,
    selection_trace: dict[str, Any],
    selection_is_real: bool = True,
) -> dict[str, Any]:
    rec = _empty_record(method)
    rec["calls"].append(selection_trace)
    subset = [paragraphs[i] for i in selected]
    system, user = prompts.build_subset(question, subset)
    c = _complete(client, system, user)
    answer, cits, ok = _parse_answer(c["text"], len(subset))
    # Map subset-local 1-based citations back to original indices.
    orig_cits = [selected[k - 1] for k in cits if 1 <= k <= len(subset)]
    _trace(c, "answer", answer, orig_cits, ok)
    rec["calls"].append(c)
    rec["answer"] = answer
    rec["selection"] = sorted(set(selected))
    rec["input_tokens"] = selection_trace["usage"]["input_tokens"] + c["usage"]["input_tokens"]
    rec["output_tokens"] = selection_trace["usage"]["output_tokens"] + c["usage"]["output_tokens"]
    rec["latency_s"] = selection_trace["latency_s"] + c["latency_s"]
    rec["n_calls"] = 2 if selection_is_real else 1
    return rec


def _fallback_selection(n: int, cap: int) -> list[int]:
    return list(range(min(cap, n)))


def _is_needed(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    return str(value).strip().lower() in ("1", "yes", "true", "needed", "relevant")


def independent(client: LLMClient, question: str, paragraphs: list[dict[str, Any]], cap: int) -> dict[str, Any]:
    system, user = prompts.build_independent(question, paragraphs)
    c = _complete(client, system, user)
    obj = extract_json(c["text"]) or {}
    scores = obj.get("scores", {}) if isinstance(obj, dict) else {}
    selected: list[int] = []
    if isinstance(scores, dict):
        for i in range(1, len(paragraphs) + 1):
            if _is_needed(scores.get(str(i), 0)):
                selected.append(i - 1)
    elif isinstance(scores, list):
        for i, s in enumerate(scores):
            if i < len(paragraphs) and _is_needed(s):
                selected.append(i)
    selected = selected[:cap]
    if not selected:
        selected = _fallback_selection(len(paragraphs), cap)
    _trace(c, "independent-select", "", selected, obj is not None)
    return _select_and_answer(client, question, paragraphs, selected, "independent", c)


def joint(client: LLMClient, question: str, paragraphs: list[dict[str, Any]], cap: int) -> dict[str, Any]:
    system, user = prompts.build_joint(question, paragraphs, cap)
    c = _complete(client, system, user)
    obj = extract_json(c["text"]) or {}
    raw = obj.get("selected_paragraphs", []) if isinstance(obj, dict) else []
    if not isinstance(raw, list):
        raw = []
    selected = _clamp([int(x) for x in raw if str(x).isdigit()], len(paragraphs))[:cap]
    if not selected:
        selected = _fallback_selection(len(paragraphs), cap)
    _trace(c, "joint-select", "", selected, obj is not None)
    return _select_and_answer(client, question, paragraphs, selected, "joint", c)


def oracle(client: LLMClient, question: str, paragraphs: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [i for i, p in enumerate(paragraphs) if p.get("is_gold")]
    if not selected:
        selected = _fallback_selection(len(paragraphs), 2)
    fake = {"usage": {"input_tokens": 0, "output_tokens": 0}, "latency_s": 0.0}
    _trace(fake, "oracle-select", "", selected, True)
    rec = _select_and_answer(client, question, paragraphs, selected, "oracle", fake, selection_is_real=False)
    return rec
