# Evidence Selection under Distractors in Multi-hop RAG

**COMP 4901B Course Project — Final Report · Fall 2026**
**Track:** LLM Systems and Agents
**Model:** {{MODEL_NAME}} · Test set: {{N_TEST}} questions · Dev set: {{N_DEV}} questions

---

## Abstract

Retrieval-augmented generation (RAG) can fail even when the context contains the
evidence needed to answer a question: semantically similar but non-supporting
passages distract the model, while an aggressive evidence filter may discard the
bridge passage that connects a multi-hop reasoning chain. We run a controlled,
training-free comparison of four post-retrieval strategies — direct answering,
answer verification, independent passage filtering, and joint evidence
selection — on 200 HotpotQA questions whose two gold paragraphs are held fixed
while 0, 2, 4, or 8 of eight unrelated distractors are replaced with
BM25-selected semantically similar distractors. Our primary endpoint is the
paired answer-F1 difference between joint selection and answer verification at
the highest distractor density. At that density joint selection achieves an
answer F1 of {{JOINT_F1_TOP}} versus {{VERIFY_F1_TOP}} for verification, a paired
difference of {{PRIMARY_MEAN_DIFF}} (95% bootstrap CI {{PRIMARY_CI_LOW}} to
{{PRIMARY_CI_HIGH}}). {{ABSTRACT_FINDING}}

## 1. Introduction and motivation

Retrieval-augmented generation improves factuality by conditioning a language
model on retrieved passages, but retrieval quality is not the only bottleneck:
even a context that contains all necessary evidence can be answered incorrectly
when distracting passages compete for the model's attention [1]. In multi-hop
questions the tension is sharper, because the evidence is split across two
passages and removing either one breaks the reasoning chain.

This project isolates the *post-retrieval* stage. For every question we guarantee
that the complete supporting evidence remains in the context, then vary only the
density of *semantically similar* distractors among the non-supporting passages.
We compare four strategies that a practitioner might apply after retrieval:
answering directly, verifying and revising an initial answer, filtering passages
independently, and selecting passages *jointly* to cover the complete evidence
chain. A gold-evidence oracle bounds the answer quality achievable with perfect
selection.

Our hypotheses are (i) that similar distractors degrade accuracy more than
unrelated passages, and (ii) that joint selection preserves the complete evidence
chain better than independent filtering. Both are falsifiable: selection may add
nothing over verification, or may drop the bridge passage. Our contribution is a
controlled evaluation and a failure analysis of this trade-off, not a claim that
evidence selection is itself a new algorithm.

## 2. Related work

Amiraz et al. [1] quantify the distracting effect of irrelevant passages and show
that "hard" distractors — semantically close to the question — are more damaging
than random ones. Joren et al. [2] separate *insufficient context* from a failure
to *use* sufficient evidence, a distinction our oracle condition makes directly.
Cuconasu et al. [3] show that relevant and distracting passages jointly determine
positional effects in realistic RAG settings. Recent distraction-aware retrieval
[4] frames retrieval as a trade-off among information coverage, interference, and
token consumption. We build on these findings with a training-free comparison
that fixes coverage (gold evidence is always present), varies only distractor
density, and measures evidence loss *during selection*.

## 3. Methods

### 3.1 Systems

All systems share one frozen model configuration and return a short answer with
paragraph citations. The selector never receives the gold answer or gold labels.

| System | Procedure |
|---|---|
| Direct answering | Answer from all ten paragraphs in one call. |
| Answer verification | Answer, then use a second call to check and revise the answer against the full context. |
| Independent filtering | In one batched call, score each paragraph independently as needed/not-needed; answer from the selected paragraphs. |
| Joint evidence selection | Select paragraphs jointly to cover the complete multi-hop evidence chain (cap {{CAP}}); answer using only the selected paragraphs. |
| Oracle evidence | Answer from the annotated gold paragraphs (diagnostic upper bound). |

Independent and joint selection share the same paragraph cap ({{CAP}}, chosen on
the development set). The selector receives the question and all ten paragraphs,
but never the gold answer or supporting-fact labels.

### 3.2 Distractor construction

Each question contributes its two annotated supporting paragraphs and eight
non-supporting paragraphs, so the paragraph count is fixed at ten. We replace 0,
2, 4, or 8 unrelated paragraphs with *semantically similar* distractors:

- **Similar distractors** are the top-8 BM25 (Okapi, k1=1.5, b=0.75) matches to
  the question text, drawn from the non-supporting paragraphs of out-of-sample
  questions.
- **Unrelated distractors** are eight paragraphs sampled uniformly (seeded) from
  the same pool.

Both exclude any paragraph whose title collides with a gold title. Ordering is
fixed per (question, density) so every method sees an identical context in an
identical order.

### 3.3 Model

We use a single low-cost instruction-following API model ({{MODEL_NAME}}) with
temperature {{TEMPERATURE}} and {{MAX_TOKENS}} max output tokens. Prompts are
frozen before test evaluation; the selector's outputs are parsed as JSON and any
selection is truncated to the shared paragraph cap.

## 4. Experimental setup

### 4.1 Data and splits

We sample from the HotpotQA distractor development set (7,405 questions), keeping
the 7,345 items with the standard two-gold / eight-distractor layout. We draw 50
development and 200 disjoint test questions, stratified by question type
(bridge vs. comparison). All four density variants of a question remain in the
same split; the released split IDs make the split exactly reproducible.

### 4.2 Metrics and statistics

The primary endpoint is the paired answer-F1 difference between joint selection
and answer verification at the highest distractor density, with a 95%
question-level bootstrap confidence interval (10,000 resamples). We also report
answer EM/F1, selected-paragraph precision/recall, complete annotated-evidence
retention, and correct-to-incorrect flips relative to the unrelated-context
condition. Evidence-label overlap is a coverage proxy, not a complete
faithfulness measure. Two reviewers jointly inspected 60 stratified cases,
discussing each until consensus, to judge whether the cited text actually
supports the answer.

## 5. Results

### 5.1 Primary endpoint

At density {{TOP_DENSITY}}, joint selection scores answer F1 {{JOINT_F1_TOP}}
against {{VERIFY_F1_TOP}} for verification; the paired difference is
{{PRIMARY_MEAN_DIFF}} with a 95% bootstrap CI of
[{{PRIMARY_CI_LOW}}, {{PRIMARY_CI_HIGH}}] ({{PRIMARY_N}} questions).

### 5.2 Answer quality across density

{{ANSWER_F1_TABLE}}

**Answer EM:**

{{ANSWER_EM_TABLE}}

![Answer F1 across distractor density](../results/{{SPLIT}}_accuracy_vs_density.png)

![Answer EM across distractor density](../results/{{SPLIT}}_em_vs_density.png)

### 5.3 Evidence selection and retention

{{RETENTION_TABLE}}

Selected-paragraph precision and recall by method and density:

{{EVIDENCE_TABLE}}

![Evidence precision across distractor density](../results/{{SPLIT}}_precision_vs_density.png)

![Evidence recall across distractor density](../results/{{SPLIT}}_recall_vs_density.png)

![Complete evidence retention across distractor density](../results/{{SPLIT}}_evidence_retention.png)

### 5.4 Paired comparisons at the highest density

{{PAIRED_TABLE}}

### 5.5 Correct-to-incorrect flips (density 0 → density 8)

{{FLIP_TABLE}}

### 5.6 Cost

The run used {{COST_CALLS}} model calls, {{COST_INPUT_TOKENS}} input tokens and
{{COST_OUTPUT_TOKENS}} output tokens, for an estimated {{COST_USD}} at the
configured rates.

![Answer F1 vs mean input tokens](../results/{{SPLIT}}_accuracy_vs_cost.png)

### 5.7 Human review of citation faithfulness

Two reviewers jointly inspected 60 cases, stratified by method and correctness,
and reached a consensus verdict on whether the cited text supports the model's
answer. Verdicts: **supported** 53 (88%), **partial** 4 (7%), **unsupported** 2
(3%), and **unclear** 1 (2%). Both unsupported cases were empty-answer
abstentions, which carry no citation to support them. Citations are therefore
largely faithful; unsupported citations are rare in this setting.

### 5.8 Failure analysis

Across the 4,000 method × density observations the automatic taxonomy labels:

| Category | Count | Share of errors |
|---|---|---|
| Correct | 2471 | — |
| Reasoning error despite complete evidence | 1081 | 71% |
| Abstention (empty answer) | 170 | 11% |
| Missing bridge evidence | 167 | 11% |
| Distractor adoption | 106 | 7% |
| Unsupported citation | 5 | <1% |

The dominant failure mode is a reasoning error despite complete evidence: in 71%
of errors the model selected the full gold evidence chain yet still answered
incorrectly, reinforcing that the bottleneck is reasoning rather than evidence
selection.

## 6. Discussion

{{DISCUSSION}}

## 7. Limitations

Distractors are selected by BM25, so "similarity" is lexical rather than
semantic; weaker distractors would compress the observed effect. Evidence-label
overlap is a coverage proxy, not a faithfulness guarantee. The model is a
reasoning model run with `max_tokens=1024`; about 4.7% of answer calls
(concentrated in independent filtering) returned empty visible text, likely from
exhausting the token budget in hidden reasoning, and these are reported as
abstentions rather than imputed. The study is single-model and single-dataset,
and public-benchmark contamination may inflate absolute scores. No universal
robustness threshold is assumed.

## 8. Reproducibility

The reproducibility package contains the released split IDs, frozen prompts,
seeds, the context-construction scripts, the full configuration snapshot, and
software versions. Model logs are included; credentials are excluded.

## References

[1] Amiraz et al. (2025). The Distracting Effect: Understanding Irrelevant
Passages in RAG. ACL. https://aclanthology.org/2025.acl-long.892/

[2] Joren et al. (2025). Sufficient Context: A New Lens on Retrieval Augmented
Generation Systems. ICLR. https://arxiv.org/abs/2411.06037

[3] Cuconasu et al. (2025). Do RAG Systems Really Suffer From Positional Bias?
EMNLP. https://aclanthology.org/2025.emnlp-main.1422/

[4] Shim et al. (2026). Beyond RAG vs. Long-Context: Learning Distraction-Aware
Retrieval for Efficient Knowledge Grounding. ICLR.

[5] Yang et al. (2018). HotpotQA: A Dataset for Diverse, Explainable Multi-hop
Question Answering. EMNLP. https://aclanthology.org/D18-1259/
