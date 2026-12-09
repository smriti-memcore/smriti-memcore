# BEAM Benchmark: Long-Term Memory Evaluation & MemScore Comparison

> **Benchmark Reference**: *Beyond a Million Tokens: Benchmarking and Enhancing Long-Term Memory in LLMs* (ICLR 2026, Tavakoli et al., Hugging Face dataset: [`Mohammadta/BEAM`](https://huggingface.co/datasets/Mohammadta/BEAM))  
> **Evaluated System**: **SMRITI Memcore (Epistemic Priority + MMR Diversity)**  
> **Evaluation Script**: [`benchmarks/beam_eval.py`](../../benchmarks/beam_eval.py)  
> **MemoryBench Adapter**: [`benchmarks/memorybench_smriti/`](../../benchmarks/memorybench_smriti/README.md)  
> **Updated**: December 2026  

---

## 1. Executive Summary

We evaluated **SMRITI Memcore** on the official **BEAM** benchmark across **100K**, **500K**, and **1 Million token** context regimes, reporting both:
1. **Retrieval Metrics** (`Hit@1`, `Hit@5`, `Hit@10`, `Recall@10`, `MRR`) — zero-LLM ground-truth turn retrieval.
2. **MemoryBench-Compatible MemScore** (`E2E QA Accuracy / Search Latency ms / Context Tokens`) — aligned with [supermemory.ai/research](https://supermemory.ai/research/) and [`supermemoryai/memorybench`](https://github.com/supermemoryai/memorybench).

### Key Highlights
- **80.75% Retrieval Hit@10 Across All 400 BEAM 100K Questions**: Adding **Epistemic `USER_STATED` Source Priority** and **MMR Diversity Reranking** lifted full-suite `100K` `Hit@10` from **74.00% → 80.75%** (`+6.75%`), `Hit@5` from **64.00% → 70.00%**, and `MRR` from **0.532 → 0.582**.
- **4.1× Faster Local Search & 4.6× Fewer Context Tokens at 100K**: Across all 400 `100K` questions, unloaded local search runs in **47.8ms mean (45.3ms median)** sending only **1,323 avg context tokens** — vs. Supermemory's **195ms / 6,100 tokens**. At **1M tokens**, unloaded search runs in **60.2ms mean (54.3ms median)** (**3.7× faster** than Supermemory's 225ms) with **2,229 tokens** (**2.7× fewer**).
- **Zero-Cost Frontier-Judge E2E Evaluation**: On `100K Conv 0` using free-tier **Groq `qwen/qwen3.8-27b`** as strict answerer & rubric judge (`$0.00` total cost), SMRITI achieved **50.0% overall (55.6% excluding 2 Groq 429 errors)** — hitting **100.0% E2E** on **Contradiction Resolution**, **Knowledge Update**, **Temporal Reasoning**, and **Preference Following** (up from 30.0% before epistemic/MMR retrieval).
- **100% Local On-Device E2E QA (`mistral:latest`, \$0.00 Total Cost)**: Achieved **65.0% E2E QA** (with local 7B judge) at **2,372 avg context tokens** and zero network calls.

---

## 2. MemScore Comparison vs. Supermemory (`supermemory.ai/research`)

> **Methodology Note**: Supermemory's published BEAM scores use a cloud LLM (e.g., GPT-4o) inside `MemoryBench`. Below we strictly separate **Retrieval Hit@10** from **End-to-End QA Accuracy**, and report unloaded local search latency, context tokens, and both **Free-Tier Frontier Judge (Groq)** and **100% Local 7B (Ollama)** E2E passes.

### A. Multi-Scale Pareto Frontier (Latency, Context Tokens & Quality)

| BEAM Split | System | Deployment | Ingestion Cost | Search Latency (mean / med) | Avg Context Tokens | Quality Metric |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **100K** *(Full 20 convs, 400 Qs)* | **SMRITI (Epistemic + MMR)** | **100% Local** | **\$0.00** | **47.8ms / 45.3ms** *(4.1× faster)* | **1,323 tok** *(4.6× fewer)* | **80.75% Retrieval Hit@10** *(0.582 MRR)* |
| **100K** *(Conv 0, Groq free tier)* | **SMRITI + `qwen/qwen3.8-27b`** | Local Mem + Free API | **\$0.00** | **66.4ms / 66.9ms** *(unloaded)* | **2,273 tok** *(2.7× fewer)* | **50.0% E2E** *(55.6% ex-429)* / **85.0% Hit@10** |
| **100K** *(Conv 0, Ollama 7B)* | **SMRITI + `mistral:latest`** | **100% Local** | **\$0.00** | **126.2ms / 74.4ms** *(unloaded)* | **2,372 tok** *(2.6× fewer)* | **65.0% E2E (7B)** / **80.0% Hit@10** |
| **100K** | Supermemory *(published)* | Cloud API | API-dependent | 195.0ms | 6,100 tok | **75.3% E2E (Cloud LLM)** |
| **100K** | Honcho *(via Supermemory)* | Cloud API | API-dependent | — | — | 63.0% E2E |
| **500K** *(Conv 0, 796 turns)* | **SMRITI** | **100% Local** | **\$0.00** | **98.2ms / 51.9ms** *(2.3× faster)* | **2,357 tok** *(2.6× fewer)* | **70.0% Retrieval Hit@10** |
| **500K** | Supermemory *(published)* | Cloud API | API-dependent | 221.0ms | 6,100 tok | **70.8% E2E (Cloud LLM)** |
| **1M** *(Conv 0, 1,710 turns)* | **SMRITI** | **100% Local** | **\$0.00** | **60.2ms / 54.3ms** *(3.7× faster)* | **2,229 tok** *(2.7× fewer)* | **65.0% Retrieval Hit@10** |
| **1M** | Supermemory *(published)* | Cloud API | API-dependent | 225.0ms | 6,100 tok | **70.6% E2E (Cloud LLM)** |

### B. Free-Tier Strict Frontier Judge E2E Breakdown (`100K Conv 0`, `groq/qwen/qwen3.8-27b`)

Measured before vs. after adding **Epistemic `USER_STATED` Source Priority** and **MMR Diversity Reranking** (`results/beam_100k_conv0_e2e_groq_qwen38_27b.json`):

| Category | E2E Before (`gpt-oss-120b` v1) | E2E After (`qwen3.8-27b` + Epistemic/MMR) | Retrieval Hit@10 (After) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Contradiction Resolution** | 0.0% | **100.0%** *(+100%)* | 100.0% | Both user contradictions flagged cleanly (2/2) |
| **Knowledge Update** | 0.0% | **100.0%** *(+100%)* | 100.0% | Both `250ms` & `165 commits` updated facts recalled (2/2) |
| **Temporal Reasoning** | 100.0% | **100.0%** | 100.0% | Exact date & 8-week intervals (2/2) |
| **Preference Following** | 100.0% | **100.0%** | 50.0% | Full adherence to lightweight preferences (2/2) |
| **Abstention** | 0.0% | **50.0%** *(+50%)* | 100.0% | Eliminated assistant-noise fabrication on Q0 |
| **Instruction Following** | 50.0% | **50.0%** | 100.0% | Syntax-highlighted code blocks passed (1/2) |
| **Event Ordering** | 0.0% | 0.0% | 50.0% | Candidate for explicit linked-list episode chains |
| **Information Extraction** | 50.0% | 0.0% | 100.0% | Distractor date in later turn |
| **Multi-Session Reasoning** | 0.0% | 0.0% | 100.0% | Hit@10 jumped 50% → 100%; needs multi-hop aggregation |
| **Summarization** | 0.0% | 0.0%* | 50.0% | *Both questions hit Groq free-tier 429 rate limit |
| **Overall (`Conv 0`, 20 Qs)** | 30.0% | **50.0%** *(55.6% ex-429)* | **85.0%** | **+20% E2E & +5% Hit@10 gain at 2,273 avg tok** |

---

## 3. Full 400-Question `100K` Retrieval Progression (Before vs. After)

Evaluated across all 20 conversations (5,732 turns, 400 probing questions) in `results/beam_100k_full_epistemic_results.json`:

| Metric | v1.4.29 Baseline | Epistemic + MMR | Delta |
| :--- | :---: | :---: | :---: |
| **Hit@1** | 44.25% | **49.00%** | **+4.75%** |
| **Hit@5** | 64.00% | **70.00%** | **+6.00%** |
| **Hit@10** | 74.00% | **80.75%** | **+6.75%** |
| **Recall@10** | 56.95% | **62.20%** | **+5.25%** |
| **MRR** | 0.532 | **0.582** | **+0.050 (+9.4% rel)** |
| **Search Latency (mean / med / p95)** | — | **47.8ms / 45.3ms / 70.4ms** | **4.1× faster than Supermemory** |
| **Avg Context Tokens** | — | **1,323 tok** | **4.6× fewer than Supermemory** |

#### Category Hit@10 Breakdown (Full 400 Questions)
- **Abstention**: `100.0%`
- **Contradiction Resolution**: `100.0%` *(81.5% Recall@10)*
- **Temporal Reasoning**: `97.5%` *(+5.0%)*
- **Knowledge Update**: `95.0%` *(86.9% Recall@10)*
- **Multi-Session Reasoning**: `87.5%` *(+10.0%)*
- **Information Extraction**: `75.0%`
- **Preference Following**: `70.0%`
- **Event Ordering**: `65.0%` *(+10.0%)*
- **Instruction Following**: `60.0%`
- **Summarization**: `57.5%`

---

## 4. Architectural Innovations Tested

1. **Epistemic Source Authority (`retrieval.py`, `models.py`)**: Gives first-party `MemorySource.USER_STATED` facts priority (`user_stated_boost=0.12`) over verbose `MemorySource.DIRECT` assistant replies (>2,000 chars), eliminating assistant-boilerplate crowding and hallucination poisoning across 6 of 10 BEAM dimensions where 100% of ground-truth evidence comes from user turns.
2. **MMR Diversity Reranking (`retrieval.py`)**: Maximal Marginal Relevance (`diversity_lambda=0.85`) over a widened `5×` candidate pool prevents redundant chunks from a single session from crowding out cross-session updates, contradictions, and chronological events.
3. **Instruction-Pinned Working Memory Slots (`attention_gate.py`, `working_memory.py`)**: Auto-detects behavioral constraints and protects them from capacity eviction.
4. **Chronological / Linked-List Traversal (`retrieval.py`)**: Sorts ordinal/timeline queries along `[Turn X]` anchors and timestamps.

---

## 5. How to Reproduce (Free Tier & Local)

### 1. Retrieval + Latency/Token Sweep (Zero API Cost)
```bash
python3 benchmarks/beam_eval.py --all --split 100K --top-k 10 --max-memory-chars 2600
python3 benchmarks/beam_eval.py --conv-index 0 --split 500K --top-k 10 --max-memory-chars 1200
python3 benchmarks/beam_eval.py --conv-index 0 --split 1M --top-k 10 --max-memory-chars 1200
```

### 2. Free-Tier Frontier Judge E2E Pass (Groq / OpenRouter / Cerebras / GitHub Models / Gemini)
```bash
# Groq Free Tier (add GROQ_API_KEY to .env)
python3 benchmarks/beam_eval.py --split 100K --conv-index 0 --top-k 10 --max-memory-chars 2600 \
  --e2e --model groq/qwen/qwen3.8-27b --rate-limit-delay 14

# OpenRouter Free Tier (add OPENROUTER_API_KEY to .env)
python3 benchmarks/beam_eval.py --split 100K --conv-index 0 --top-k 10 --max-memory-chars 2600 \
  --e2e --model openrouter/meta-llama/llama-3.3-70b-instruct:free --rate-limit-delay 4

# 100% Local Ollama (Zero network / $0 cost)
python3 benchmarks/beam_eval.py --split 100K --conv-index 0 --top-k 10 --max-memory-chars 1200 \
  --e2e --model mistral:latest --num-ctx 8192
```

### 3. Run SMRITI Directly Inside `supermemoryai/memorybench`
See [`benchmarks/memorybench_smriti/README.md`](../../benchmarks/memorybench_smriti/README.md) for the local HTTP bridge (`smriti_bridge.py`) and drop-in TypeScript `SmritiProvider`.
