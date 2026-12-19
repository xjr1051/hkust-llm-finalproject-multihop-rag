# Evidence Selection under Distractors in Multi-hop RAG

**COMP 4901B Course Project — Fall 2026 · LLM Systems and Agents track**

A controlled, training-free evaluation of four post-retrieval strategies for
multi-hop question answering under increasing distractor density, using the
labeled HotpotQA distractor data.

> Research question: when complete supporting evidence remains available, does
> *joint* evidence selection improve multi-hop QA under increasing distractor
> density, compared with direct answering, answer verification, and independent
> passage filtering?

## What this repository contains

- **Data layer** — HotpotQA download, stratified dev/test sampling (50/200),
  and a controlled context builder that keeps 2 gold paragraphs fixed and swaps
  unrelated distractors for BM25-selected *similar* distractors at densities
  `{0, 2, 4, 8}`.
- **Five systems** — direct answering, answer verification, independent
  filtering, joint evidence selection, and an oracle upper bound — all returning
  a short answer plus paragraph citations.
- **Evaluation** — HotpotQA-style answer EM/F1, evidence precision/recall,
  complete-evidence retention, question-level bootstrap confidence intervals,
  correct-to-incorrect flip tables, and a failure-taxonomy + human-review
  sampling tool.
- **Reproducibility** — [split IDs](reproducibility/split_ids.json),
  [prompts](src/prompts.py), and seeds in the project configuration.
  The prepare command writes configuration, prompt, and package snapshots locally.

## Setup

```bash
python -m pip install -r requirements.txt
```

Python 3.10+. No GPU or model training is required. The only runtime dependency
that touches the network beyond the dataset download is the LLM API client.

## Quick start

Run these commands from the repository root. The first step downloads HotpotQA
and builds the local data files. Before the first `run`, follow
[Model configuration](#model-configuration) to set your API key.
Model calls may incur charges.

```bash
python run.py prepare                       # download data, build splits/contexts
python run.py run --split dev --limit 20    # 20-question cost pilot (resumable)
python run.py run --split dev               # full 50-question development run
python run.py run --split test              # full 200-question test run
python run.py evaluate --split test         # score + bootstrap + plots + analysis
python run.py report --split test           # write report/final_report.md
```

`python run.py all` prepares the data, runs and evaluates both splits, and
generates the test report.

## Model configuration

Model settings live in [`config/config.json`](config/config.json). The API key is
**never** stored in the config or logs; only the name of the environment variable
that holds it (`model.api_key_env`) is recorded. Before running, set that variable:

In Windows PowerShell, enter your key at the masked prompt.

```powershell
$env:ANTHROPIC_AUTH_TOKEN = [System.Net.NetworkCredential]::new("", (Read-Host "API key" -AsSecureString)).Password
```

In Bash, use the same environment variable.

```bash
read -rsp "API key: " ANTHROPIC_AUTH_TOKEN
export ANTHROPIC_AUTH_TOKEN
```

The default config targets an Anthropic-compatible messages endpoint
(`base_url` + `/v1/messages`). Any value can be overridden with an environment
variable using the `RAG_<SECTION>__<KEY>` scheme, e.g. `RAG_MODEL__MODEL_NAME`.

## Experiment design

| System | Procedure | Calls / context |
|---|---|---|
| Direct | Answer from all 10 paragraphs in one call | 1 |
| Verify | Answer, then revise against the full context | 2 |
| Independent filter | Score each paragraph in one batched call; answer from the selection | 2 |
| Joint selection | Select up to `cap` paragraphs covering the full chain; answer from them | 2 |
| Oracle | Answer from the annotated gold paragraphs (diagnostic) | 1 (once/question) |

Each of the 200 test questions contributes four density variants. The core matrix
is **5,800 model calls** (direct 800 + verify 1600 + independent 1600 + joint 1600
+ oracle 200), matching the proposal. Paired methods always see identical
contexts and ordering.

## Outputs

- `outputs/{dev,test}/results.jsonl` — one JSON line per (question, density, method)
  with answer, citations, tokens, latency, and per-call traces.
- `results/{split}_summary.csv` — mean answer F1/EM, evidence metrics, and cost
  per method × density.
- `results/{split}_accuracy_vs_density.png`, `_accuracy_vs_cost.png`,
  `_evidence_retention.png` — report figures.
- `results/{split}_human_review.csv` — stratified sample for the two-reviewer
  faithfulness pass.
- `reproducibility/` — split IDs, config snapshot, and frozen software versions.

## Repository layout

```
config/config.json        configuration (model, data, experiment, pricing)
src/                      data, bm25, splits, contexts, prompts, llm, methods,
                          pipeline, evaluate, stats, plots, analyze, config
run.py                    command-line driver
data/processed/           splits.json, questions.json, contexts.json
data/raw/                 canonical HotpotQA distractor JSON
```

## Data & licensing

HotpotQA is distributed under CC BY-SA 4.0 and its reference code under Apache
2.0. Reuse and releases preserve applicable attribution and license obligations.
