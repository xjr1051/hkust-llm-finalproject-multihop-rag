"""Prompt templates.

Every system returns a *short answer* and *paragraph citations* as a JSON object
so results are machine-parseable.  Paragraphs are presented in a fixed order
with numeric labels ``[1]..[10]`` (or a remapped subset for the answering-after-
selection calls).  The selector never receives the gold answer or gold labels.
"""

from __future__ import annotations

from typing import Any


def format_context(paragraphs: list[dict[str, Any]], start: int = 1) -> str:
    blocks = []
    for i, p in enumerate(paragraphs, start=start):
        blocks.append(f"Paragraph [{i}] — {p['title']}\n{p['text']}")
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------
# Shared system preamble
# --------------------------------------------------------------------------

_JSON_RULE = (
    "Respond with a single JSON object and nothing else. Do not wrap it in "
    "markdown fences, and do not add commentary."
)

_SYSTEM_COMMON = (
    "You are a precise question-answering assistant. Answer the question using "
    "ONLY the provided paragraphs. The answer must be a short phrase (a name, "
    "date, number, or yes/no), never a full sentence of explanation. Cite the "
    "paragraph numbers you actually used."
)

# --------------------------------------------------------------------------
# 1. Direct answering
# --------------------------------------------------------------------------

DIRECT_SYSTEM = _SYSTEM_COMMON + " " + _JSON_RULE

DIRECT_USER_TMPL = """Question: {question}

Paragraphs:
{context}

Return JSON in this exact shape:
{{"answer": "<short answer>", "supporting_paragraphs": [<paragraph numbers used>]}}"""


# --------------------------------------------------------------------------
# 2. Answer verification (second call revises the first answer)
# --------------------------------------------------------------------------

VERIFY_SYSTEM = _SYSTEM_COMMON + " " + _JSON_RULE

VERIFY_USER_TMPL = """A model produced the following tentative answer to the question.
Check it against the full set of paragraphs, and either confirm it or correct it.

Question: {question}

Tentative answer: {tentative_answer}

Paragraphs:
{context}

Return JSON in this exact shape:
{{"answer": "<final short answer>", "supporting_paragraphs": [<paragraph numbers used>]}}"""


# --------------------------------------------------------------------------
# 3. Independent filtering (one batched call; score each paragraph alone)
# --------------------------------------------------------------------------

INDEPENDENT_SYSTEM = (
    "You are a paragraph relevance judge. For EACH paragraph, independently "
    "decide whether it contains information needed to answer the question. "
    "Judge every paragraph on its own, without assuming other paragraphs are "
    "available." + " " + _JSON_RULE
)

INDEPENDENT_USER_TMPL = """Question: {question}

Paragraphs:
{context}

For every paragraph number 1 through {n}, output 1 if that paragraph is needed to
answer the question and 0 otherwise. Return JSON in this exact shape:
{{"scores": {{"1": 0 or 1, "2": 0 or 1, ...}}}}"""


# --------------------------------------------------------------------------
# 4. Joint evidence selection (select up to cap paragraphs covering the chain)
# --------------------------------------------------------------------------

JOINT_SYSTEM = (
    "You are a multi-hop evidence selector. Choose a set of at most {cap} "
    "paragraphs that TOGETHER provide the complete chain of evidence needed to "
    "answer the question. Prefer the minimal sufficient set." + " " + _JSON_RULE
)

JOINT_USER_TMPL = """Question: {question}

Paragraphs:
{context}

Select at most {cap} paragraph numbers that jointly supply the full evidence
chain. Return JSON in this exact shape:
{{"selected_paragraphs": [<paragraph numbers>]}}"""


# --------------------------------------------------------------------------
# 5. Answering from a selected subset (used by selection + oracle methods)
# --------------------------------------------------------------------------

SUBSET_SYSTEM = _SYSTEM_COMMON + " " + _JSON_RULE

SUBSET_USER_TMPL = """Question: {question}

Paragraphs (renumbered):
{context}

Return JSON in this exact shape:
{{"answer": "<short answer>", "supporting_paragraphs": [<renumbered paragraph numbers used>]}}"""


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------

def build_direct(question: str, paragraphs: list[dict[str, Any]]) -> tuple[str, str]:
    return DIRECT_SYSTEM, DIRECT_USER_TMPL.format(
        question=question, context=format_context(paragraphs)
    )


def build_verify(question: str, tentative_answer: str, paragraphs: list[dict[str, Any]]) -> tuple[str, str]:
    return VERIFY_SYSTEM, VERIFY_USER_TMPL.format(
        question=question,
        tentative_answer=tentative_answer,
        context=format_context(paragraphs),
    )


def build_independent(question: str, paragraphs: list[dict[str, Any]]) -> tuple[str, str]:
    return INDEPENDENT_SYSTEM, INDEPENDENT_USER_TMPL.format(
        question=question,
        context=format_context(paragraphs),
        n=len(paragraphs),
    )


def build_joint(question: str, paragraphs: list[dict[str, Any]], cap: int) -> tuple[str, str]:
    system = JOINT_SYSTEM.format(cap=cap)
    return system, JOINT_USER_TMPL.format(
        question=question, context=format_context(paragraphs), cap=cap
    )


def build_subset(question: str, paragraphs: list[dict[str, Any]]) -> tuple[str, str]:
    return SUBSET_SYSTEM, SUBSET_USER_TMPL.format(
        question=question, context=format_context(paragraphs)
    )
