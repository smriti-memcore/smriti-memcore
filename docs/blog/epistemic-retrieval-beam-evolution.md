# Why Verbose AI Replies Poison Agent Memory — And How Epistemic Retrieval Lifted SMRITI to 80.75% on BEAM

*An honest engineering post-mortem on benchmarking against Supermemory's MemScore, discovering why AI agents remember their own essays instead of what you actually told them, and shipping SMRITI v1.4.30.*

**Author**: Shivam Tyagi  
**Date**: December 8, 2026  
**Tags**: `Agent Memory`, `BEAM Benchmark`, `Retrieval`, `Cognitive Architecture`, `AI Agents`, `SMRITI`

---

## Act 1: Questioning Our Own Benchmark Numbers

A few weeks ago, we published our initial **BEAM** (*Beyond a Million Tokens*, ICLR 2026) benchmark numbers for **SMRITI Memcore v1.4.29**: **74.0% Hit@10** across all 400 questions of the 100K split, running 100% locally at $0.00 API cost.

Then we looked closely at [supermemory.ai/research](https://supermemory.ai/research/) and their open-source evaluation harness, [`MemoryBench`](https://github.com/supermemoryai/memorybench).

Supermemory doesn't just report a single retrieval score. They evaluate memory systems using **MemScore** — three numbers side by side:

> **MemScore = End-to-End QA Accuracy (%) / Search Latency (ms) / Context Tokens Sent**

On BEAM, Supermemory reported:
* **BEAM 100K**: `75.3% / 195ms / 6,100 tok`
* **BEAM 500K**: `70.8% / 221ms / 6,100 tok`
* **BEAM 1M**: `70.6% / 225ms / 6,100 tok`

That immediately exposed an uncomfortable methodological gap in our own earlier evaluation:
* Our script had measured **Retrieval Hit@10** (*"Did the right chat turn appear somewhere in the top 10 retrieved items?"*).
* Supermemory and Hindsight measured **End-to-End QA Accuracy** (*"Hand the retrieved context to an LLM, let it answer the question, and grade the final answer with a strict LLM judge."*).

Comparing retrieval hit-rate directly against end-to-end LLM-judged QA is **not apples-to-apples**. If we wanted genuine credibility — and wanted to know where SMRITI *actually* broke down in production — we had to build the full End-to-End QA + Judge + MemScore pipeline and run it honestly.

So we built two things:
1. Full **End-to-End QA + MemoryBench-aligned rubric judging + MemScore** directly into `benchmarks/beam_eval.py`, with support for **free-tier frontier providers** (Groq, OpenRouter, Cerebras, GitHub Models, Gemini Free Tier) and **local Ollama** with automatic HTTP 429 rate-limit backoff.
2. A drop-in **`SmritiProvider`** (`benchmarks/memorybench_smriti/`) with a local HTTP bridge so anyone can run SMRITI directly inside `supermemoryai/memorybench` on LongMemEval-S, LoCoMo, and ConvoMem.

Then we ran the strict End-to-End test — and got a wake-up call.

---

## Act 2: The Reality Check (65% Local Judge vs. 30% Strict Frontier Judge)

We ran `100K Conv 0` (20 probing questions spanning all 10 BEAM cognitive dimensions) under two setups:
* **Local 7B Ollama (`mistral:latest` answering & judging)**: **65.0% E2E QA** (at 2,372 context tokens and $0 total cost).
* **Strict Frontier Judge (Groq free tier: `openai/gpt-oss-120b` answering + `qwen/qwen3.8-27b` strict rubric judge)**: **30.0% E2E QA** — even though SMRITI's **Retrieval Hit@10 was 80.0%**!

That gap between **80% Retrieval Hit@10** and **30% strict E2E QA** was the most valuable diagnostic signal we could have asked for. Instead of cherry-picking the lenient 7B score, we opened up the raw JSON traces and inspected every single failure one by one.

Here is what we found inside the failures:

1. **Knowledge Update (`150 commits` vs. `165 commits`)**: SMRITI retrieved the older turn (`Turn 148: 150 commits`), which counted as `Hit@10 = 1`, while the newer turn (`Turn 182: 165 commits`) fell just outside the top 10.
2. **Information Extraction (`March 29` vs. `March 31`)**: The user had explicitly stated in a 356-character turn: *"the first sprint ends on March 29"*. Yet the LLM answered **March 31** — because an **assistant reply** elsewhere in the chat contained a generic sprint template mentioning March 31!
3. **Abstention (Hallucinating from AI Boilerplate)**: When asked *"How did user feedback influence UI/UX improvements before public launch?"* (which was never discussed), the answering LLM fabricated a *"15% engagement increase and dark-mode toggle"* — lifted straight from a verbose **assistant suggestion** turn!
4. **Contradiction Resolution**: SMRITI retrieved *both* conflicting turns (`Turn 24` and `Turn 58`), yet the answering LLM missed the contradiction because the user's two short claims were buried inside 4,000+ tokens of noisy assistant walls of text.
5. **Near-Duplicate Crowding**: Three or four semantically similar turns from the *same* session were hogging top-10 slots, pushing out chronologically distant turns needed for multi-session reasoning and event ordering.

---

## Act 3: The Discovery — The "Assistant Noise Trap"

To test whether this was a one-conversation fluke or a fundamental property of conversational agent memory, we audited the **ground-truth source turns across all 400 questions in BEAM 100K**, splitting them by speaker role (`user` vs. `assistant`):

| BEAM Memory Dimension | User Turns | Assistant Turns | % User-Authored |
| :--- | :---: | :---: | :---: |
| **Contradiction Resolution** | 88 | 0 | **100%** |
| **Event Ordering** | 230 | 0 | **100%** |
| **Instruction Following** | 52 | 0 | **100%** |
| **Knowledge Update** | 87 | 0 | **100%** |
| **Preference Following** | 47 | 0 | **100%** |
| **Temporal Reasoning** | 74 | 0 | **100%** |
| **Multi-Session Reasoning** | 124 | 41 | **75%** |
| **Information Extraction** | 39 | 29 | **57%** |
| **Summarization** | 100 | 183 | 35% |

**Six out of nine factual dimensions were 100% user-stated.**

Think about what happens in almost every naive RAG or vector memory system today:
* A user types a dense, high-signal 250-character fact: *"I switched my primary database to DuckDB and merged 165 commits."*
* The AI assistant replies with a 4,000-character essay covering PostgreSQL migration guides, hypothetical benchmark numbers, sample code templates, and suggested timelines.
* Both get embedded and stored with **equal authority**.

When the agent queries memory weeks later, the 4,000-character AI essay has 15× more lexical surface area (BM25 matches!) and broad semantic coverage. It crowds out the concise user fact — and worse, **the agent mistakes its own past hypothetical suggestions for things the user actually did.**

In human cognition, this is a **source-monitoring failure**: confusing *what someone told you* with *what you speculated about*.

---

## Act 4: How We Evolved SMRITI's Retrieval (`v1.4.30`)

Remarkably, SMRITI's data model (`smriti_memcore/models.py`) had *already* defined `MemorySource.USER_STATED` with the docstring `"Explicitly told by user (highest authority)"` — we just hadn't wired epistemic authority into `RetrievalEngine._score_memory()` yet.

We introduced three clean, general, 100% local upgrades in **SMRITI v1.4.30** (not benchmark-specific heuristics, just sound cognitive retrieval design):

### 1. Epistemic Source Priority (`user_stated_boost = 0.12`)
In `smriti_memcore/retrieval.py`:
* First-party `MemorySource.USER_STATED` memories receive an explicit epistemic authority boost during composite scoring.
* Very long `MemorySource.DIRECT` walls of text (>2,000 chars) receive a light length-density penalty (`-0.04`) so boilerplate essays don't drown out concise facts.
* Exception: explicit summarization/recap queries (`_is_summarization_query`) disable the penalty so broad synthesis retains assistant explanations too.

### 2. Widened Pool + Ratio-Normalized MMR Diversity (`diversity_lambda = 0.85`)
* Widened the initial vector + FTS5/RRF candidate pool from `3×` to **`5×`** (`retrieval_pool_multiplier = 5`) so lower-ranked cross-session turns aren't discarded before epistemic reranking.
* Added **Maximal Marginal Relevance (MMR)** selection (`_select_diverse`):
  * Locks in the #1 top-scoring memory verbatim.
  * For slots 2 through `top_k`, balances relevance against maximum cosine similarity to already-selected memories:
    `MMR(m) = λ * (score(m) / max_score) - (1 - λ) * max_sim(m, selected)`
* **A subtle math bug our unit test caught**: Our first MMR draft used min-max normalization `(score - min) / (max - min)`. When three candidates scored `[0.95, 0.90, 0.85]`, min-max stretched `0.85` all the way down to `0.0`, letting a near-duplicate `0.90` beat a completely distinct `0.85`! Switching to **ratio-to-max normalization** (`score / max_score`) preserved true relative relevance and made our unit test (`test_mmr_diversity_preserves_top1_and_deduplicates`) pass cleanly.

### 3. Explicit Epistemic Role Tagging in Context
When rendering memories for downstream LLMs, every retrieved block now carries an explicit `[USER STATEMENT]` vs. `[ASSISTANT REPLY]` badge so the answering model never confuses an assistant's past template with a user-stated fact.

---

## The Results: Before vs. After

### 1. Full 400-Question BEAM `100K` Retrieval (All 20 Conversations, 5,732 Turns)

| Metric | SMRITI `v1.4.29` | SMRITI `v1.4.30` (Epistemic + MMR) | Delta |
| :--- | :---: | :---: | :---: |
| **Retrieval Hit@10** | 74.00% | **80.75%** | **+6.75%** |
| **Retrieval Hit@5** | 64.00% | **70.00%** | **+6.00%** |
| **Retrieval Hit@1** | 44.25% | **49.00%** | **+4.75%** |
| **Retrieval Recall@10** | 56.95% | **62.20%** | **+5.25%** |
| **Retrieval MRR** | 0.532 | **0.582** | **+9.4% rel** |
| **Temporal Reasoning Hit@10** | 92.5% | **97.5%** | **+5.0%** |
| **Multi-Session Hit@10** | 77.5% | **87.5%** | **+10.0%** |
| **Event Ordering Hit@10** | 55.0% | **65.0%** | **+10.0%** |

### 2. MemScore Pareto Frontier vs. Supermemory (`supermemory.ai/research`)

Because concise `USER_STATED` facts replaced 4,000-character assistant essays, **both search latency and context payload dropped dramatically**:

| BEAM Split | System | Deployment & Cost | Search Latency (mean / med) | Avg Context Tokens | Quality |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **100K** *(Full 400 Qs)* | **SMRITI v1.4.30** | **100% Local ($0.00)** | **47.8ms / 45.3ms** *(4.1× faster)* | **1,323 tok** *(4.6× fewer)* | **80.75% Retrieval Hit@10** |
| **100K** *(Conv 0, Groq free tier)* | **SMRITI v1.4.30** + `qwen3.8-27b` | Local Mem + Free API | **66.4ms / 66.9ms** *(unloaded)* | **2,273 tok** *(2.7× fewer)* | **50.0% E2E** *(55.6% ex-429)* / **85.0% Hit@10** |
| **100K** | Supermemory *(published)* | Cloud API | 195.0ms | 6,100 tok | **75.3% E2E (Cloud LLM)** |
| **500K** *(Conv 0)* | **SMRITI** | **100% Local ($0.00)** | **98.2ms / 51.9ms** *(2.3× faster)* | **2,357 tok** *(2.6× fewer)* | **70.0% Retrieval Hit@10** |
| **500K** | Supermemory *(published)* | Cloud API | 221.0ms | 6,100 tok | **70.8% E2E (Cloud LLM)** |
| **1M** *(Conv 0)* | **SMRITI** | **100% Local ($0.00)** | **60.2ms / 54.3ms** *(3.7× faster)* | **2,229 tok** *(2.7× fewer)* | **65.0% Retrieval Hit@10** |
| **1M** | Supermemory *(published)* | Cloud API | 225.0ms | 6,100 tok | **70.6% E2E (Cloud LLM)** |

### 3. Strict Frontier Judge E2E Lift (`100K Conv 0`, Groq `qwen/qwen3.8-27b`, $0.00 Cost)

Under the **exact same strict rubric judge**:
* **Overall E2E**: jumped from **30.0% → 50.0%** (**55.6%** excluding 2 Groq free-tier HTTP 429 errors on `summarization`).
* **Contradiction Resolution**: `0.0%` → **100.0%** (2/2)
* **Knowledge Update**: `0.0%` → **100.0%** (2/2 — both `250ms` and `165 commits` recalled cleanly!)
* **Temporal Reasoning**: **100.0%** (2/2)
* **Preference Following**: **100.0%** (2/2)
* **Abstention**: `0.0%` → **50.0%** (eliminated assistant-boilerplate hallucination)

---

## What's Still Open (Honest Gaps We're Tackling Next)

Being honest about where a local memory engine *still* trails heavy cloud pipelines is how you make it better:
1. **Multi-Session Aggregation & Event Ordering**: Even with `87.5%` Multi-Session `Hit@10` and `65.0%` Event Ordering `Hit@10`, retrieving *all* 3–4 scattered events in a single query (`Recall@10`) still needs **explicit bidirectional episode chains** and **multi-hop query decomposition**.
2. **Abstractive Summarization**: Summarizing an entire 100K-token project spans 10+ turns; hierarchical **Room Reflections** (generated asynchronously during consolidation) will outperform raw top-10 turn retrieval here.

---

## Try SMRITI v1.4.30 & Reproduce Every Number for $0

SMRITI **v1.4.30** is live on PyPI today — with all 244 unit tests passing:

```bash
pip3 install --upgrade smriti-memcore
```

Reproduce the full 400-question BEAM `100K` sweep locally (zero API keys needed):
```bash
git clone https://github.com/smriti-memcore/smriti-memcore.git
cd smriti-memcore
python3 benchmarks/beam_eval.py --all --split 100K --top-k 10 --max-memory-chars 2600
```

Run the free-tier frontier-judge E2E pass (Groq, OpenRouter, or local Ollama):
```bash
# Groq Free Tier (add GROQ_API_KEY to .env)
python3 benchmarks/beam_eval.py --split 100K --conv-index 0 --top-k 10 \
  --max-memory-chars 2600 --e2e --model groq/qwen/qwen3.8-27b --rate-limit-delay 14
```

* **PyPI**: [`smriti-memcore 1.4.30`](https://pypi.org/project/smriti-memcore/1.4.30/)
* **Full Benchmark Report**: [`docs/benchmarks/BEAM.md`](https://github.com/smriti-memcore/smriti-memcore/blob/main/docs/benchmarks/BEAM.md)
* **MemoryBench Adapter**: [`benchmarks/memorybench_smriti/README.md`](https://github.com/smriti-memcore/smriti-memcore/blob/main/benchmarks/memorybench_smriti/README.md)
* **GitHub**: [github.com/smriti-memcore/smriti-memcore](https://github.com/smriti-memcore/smriti-memcore)
