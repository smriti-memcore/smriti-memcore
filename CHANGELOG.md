# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.4.30] - 2026-12-08

### Added
- **Epistemic Source Priority (`retrieval.py`, `models.py`)**: Gives first-party `MemorySource.USER_STATED` facts priority (`user_stated_boost=0.12`) over verbose `MemorySource.DIRECT` assistant replies (>2,000 chars), lifting full 400-question BEAM 100K retrieval Hit@10 from `74.00%` to `80.75%` (`+6.75%`) and MRR from `0.532` to `0.582` while cutting average context payload to `1,323` tokens at `47.8ms` mean local search latency.
- **MMR Diversity Reranking (`retrieval.py`, `models.py`)**: Widened candidate pool (`retrieval_pool_multiplier=5`) with ratio-normalized Maximal Marginal Relevance (`diversity_lambda=0.85`) to prevent single-session near-duplicates from crowding out cross-session updates, contradictions, and chronological events.
- **BEAM End-to-End QA + MemScore & Free-Tier Frontier Evaluators (`benchmarks/beam_eval.py`)**: Added `--e2e` QA + MemoryBench-aligned judge grading, `MemScore` (`Quality% / Search ms / Context Tokens`), and free-tier frontier provider support (`groq/`, `openrouter/`, `cerebras/`, `sambanova/`, `github/`, `gemini-*`, custom `--api-base`) with HTTP 429 `Retry-After` backoff.
- **MemoryBench `SmritiProvider` Adapter (`benchmarks/memorybench_smriti/`)**: Local container-isolated HTTP bridge (`smriti_bridge.py`) and TypeScript `Provider` for head-to-head evaluations inside `supermemoryai/memorybench`.

## [1.4.29] - 2026-11-04

### Added
- **BEAM Benchmark Evaluation Harness**: Comprehensive benchmark runner in `benchmarks/beam_eval.py` evaluating long-term agent memory across 100K, 500K, and 1M token splits on the BEAM benchmark (ICLR 2026, Tavakoli et al.).
- **Instruction Pinned Slots**: Automatic behavioral constraint and formatting rule detection during Attention Gate processing (`attention_gate.py`), pinned to working memory with capacity eviction protection (`working_memory.py`) and retrieval prioritization (`retrieval.py`).
- **Chronological / Linked-List Traversal**: Sequence and ordinal intent detection (`_is_chronological_query`) in `retrieval.py` that sorts candidate memories along temporal anchors (`[Turn X]` headers, metadata, creation timestamps) for accurate timeline reasoning.

## [1.4.28] - 2026-10-22

### Added
- **Smriti Webapp Graph Visualization**: Modernized `smriti ui` memory graph with Category Room hub nodes, memory satellite clustering, curved quadratic Bézier synapses, and real-time neural impulse particle dot flow.
- **Interactive Dual Inspector**: Inspect category rooms and memory nodes with retention strength bars, status indicators, and background dimming.
- **Living Mentors Hub**: Multimodal coursework bundle compiler (`smriti pack`), interactive terminal chat, and real-time token streaming.

### Fixed
- **UI Server Test Architecture**: Zero-socket in-memory handler testing for deterministic CI runs and sandboxed environments.

## [1.4.27] - 2026-10-22

### Fixed
- **MCP Registry Alignment**: Updated server namespace to `io.github.smriti-memcore/smriti-memory`
- **CI Publishing**: Added `skip-existing: true` for PyPI publishing workflow

## [1.4.26] - 2026-10-22

### Added
- **Unified `smriti` CLI**: single command-line tool with subcommands `pull`, `list`, `chat`, `ui`, `consolidate`, `install`, and `stats`
- **Persona Palaces & On-Demand Hub**: pre-curated cognitive memory palaces (Albert Einstein bundle) and interactive terminal chat (`smriti_chat`)
- Direct argument passing to visual graph UI server (`smriti ui`)

## [1.3.1] - 2026-06-02

### Fixed
- **Installation Script**: Fixed missing `warn` helper function definition which caused installer to crash if Ollama wasn't running.
- **Installation Script**: Fixed install-time evaluation of `$(pwd)` in SessionStart hook by escaping it to evaluate at runtime.
- **Installation Script**: Bumped minimum Python version to 3.10+ and improved executable discovery to prevent using incompatible Python 3.9 (as the `mcp` dependency requires 3.10+).

## [1.3.0] - 2026-05-26

### Added
- **`Visibility` enum** (`private` / `shared`) on `Memory` and `Room` — controls team consolidation sync eligibility
- `private=True` parameter on `smriti_encode` and `amp.encode` — Claude marks a memory private when the user requests it
- `smriti_create_private_room(topic)` MCP tool — creates a room with `visibility=PRIVATE`; memories placed in it are personal and excluded from team sync
- `SemanticPalace.shared_memories()` helper — returns only `ACTIVE` + `SHARED` memories for safe use by team consolidation
- Visibility counts (`private_memories`, `shared_memories`) in `smriti_stats` output
- **Encoding discipline guidance** baked into the MCP `instructions` string and the `smriti_encode` / `amp.encode` tool docstrings — tells consumer LLMs to label unverified diagnoses as hypotheses, cite evidence (file:line, sha, tool-output id) for factual claims, and re-label or remove memories that turn out wrong. Addresses a real failure mode where confidently-worded but unverified diagnoses encoded by one session became liabilities for later sessions

### Changed
- `PALACE_SCHEMA_VERSION` bumped to `2`; v1→v2 migration sets all existing memories and rooms to `shared` on first load
- Conflict resolution in consolidation skips private memories (personal context is not subject to cross-memory contradiction resolution)

### Performance
- `PALACE_SCHEMA_VERSION` bumped to `3`; embeddings are stripped from `palace.json` on save and lazily recomputed on load — ~10x reduction in on-disk palace size

### Note
- Team sync enforcement (blocking private memories from flowing to a team palace) is an enterprise feature; the privacy primitives (`Visibility` enum, `private=True`, `shared_memories()`) are open source

## [1.2.0] - 2026-05-13

### Added
- **AMP v1.0 Full conformance** — MCP server now exposes 6 AMP alias tools (`amp.encode`, `amp.recall`, `amp.forget`, `amp.stats`, `amp.pin`, `amp.consolidate`) alongside the existing 12 `smriti_*` tools. All AMP verbs accept `agent_id` (accepted, ignored — single-tenant). Passes all 25 AMP compliance tests (Core + Full conformance levels).
- `amp.encode`: `force=True` bypasses the salience gate; returns `{status, id}` schema
- `amp.recall`: returns `{results: [{id, content, score, timestamp, status}]}` wrapper
- `amp.forget`: returns `{status: "forgotten" | "not_found"}` instead of error-on-not-found
- `amp.pin`: returns `{status: "pinned" | "not_found"}` instead of error-on-not-found
- `amp.consolidate`: returns `{status: "ok", memories_processed: int}`
- `amp.stats`: returns `{memory_count: int, ...}` with count at top level

### Changed
- FastMCP server description updated to reflect 18 total tools and AMP conformance level

## [1.1.0] - 2026-05-13

### Added
- **Hybrid FTS5+RRF Search** — `FTSIndex` SQLite FTS5 wrapper with idempotent rebuild and atomic writes; `RetrievalEngine` fuses FTS and vector results via Reciprocal Rank Fusion; FTS connection closed cleanly on `smriti.close()`; FTS index resynced after consolidation
- Stop-word filtering and FTS5 operator sanitisation for natural-language query strings
- Hybrid search benchmark (`benchmarks/bench_hybrid_search.py`) comparing vector-only vs FTS+RRF modes
- `--llm`/`--llm-model` flags for `longmem_eval` to support remote LLM providers alongside Ollama

## [1.0.1] - 2026-04-05

### Fixed
- **MCP Server**: Fixed `smriti_consolidate` response key mismatch — previously always returned `processed: 0` and a bare depth string instead of actual process count and status. Now correctly reports successful process count, process names, and handles the deferred case explicitly

### Changed
- **README**: Updated benchmark tables with validated v1.0.0 results across 4 models (gpt-4o-mini, Mistral 7B, CodeLlama 7B, Llama 3.2 3B). Added local model comparison section and "What's New in v1.0.0" section

## [1.0.0] - 2026-04-05

### Fixed
- **Consolidation Scheduling**: Added high-salience trigger — any unconsolidated episode with composite salience ≥ 0.55 now immediately triggers FULL consolidation, instead of waiting for 50+ episodes to accumulate
- **Singleton Episode Leak**: Episodes that don't cluster with others during chunking are now properly marked as consolidated, preventing them from blocking the buffer indefinitely
- **Contradiction Detection**: Updated LLM prompt to explicitly distinguish between genuine contradictions and mere similarity/redundancy — prevents Mistral from incorrectly superseding agreeing memories
- **Reflection on Single Episodes**: Highly salient single episodes (≥ 0.7) can now generate reflections on their own, instead of requiring groups of 3+
- **Reflection Buffer Cleanup**: Episodes processed by reflection are now marked consolidated so they don't re-trigger consolidation cycles

### Changed
- **Heuristic Salience Scoring**: Overhauled `score_fast` to produce differentiated scores based on content type — personal facts, knowledge updates, instructions, and code now score significantly higher than generic content. User-stated facts score 0.65–0.73 (full encoding) vs trivial messages at 0.24 (summary)
- **Chunking Minimum Removed**: `_process_chunking` no longer requires 3+ episodes to run — works with any number of episodes

### Benchmarked
- Validated across 4 models (gpt-4o-mini, Mistral 7B, CodeLlama 7B, Llama 3.2 3B) on LoCoMo dataset with consolidation enabled
- Unconsolidated episode leak eliminated (11 → 0 across all models)
- Best local model: CodeLlama 7B (F1=0.317, Exact Match=0.200)

## [0.1.14] - 2026-03-27

### Fixed
- **Claude Code Hooks**: Fixed JSON schema for hooks in `install_smriti_mcp.sh` — now uses the correct two-level nesting with matcher groups so `smriti_recall`, `smriti_encode`, and `smriti_get_context` hooks trigger properly
- **Install Script**: Added required `"matcher"` field to all hook definitions

### Changed
- **README**: Promoted MCP-based Claude Code setup to a top-level "Quick Start" section for better discoverability

## [0.1.13] - 2026-03-19

### Added
- **MCP Server** (`smriti/integrations/mcp_server.py`): Exposes SMRITI as a Claude Code MCP server via stdio transport
  - 10 tools: `smriti_encode`, `smriti_recall`, `smriti_get_context`, `smriti_how_well_do_i_know`, `smriti_knowledge_gaps`, `smriti_pin`, `smriti_forget`, `smriti_consolidate`, `smriti_stats`, `smriti_get_suggestions`
  - LLM provider auto-detected from model name prefix (`claude-*` → Anthropic, `gpt-*` → OpenAI, `gemini*` → Gemini, else Ollama)
  - Configured via environment variables: `SMRITI_STORAGE_PATH`, `SMRITI_LLM_MODEL`, `SMRITI_LLM_API_KEY`
- **Install script** (`install_smriti_mcp.sh`): One-command setup that installs `smriti-memory[mcp]` in a dedicated venv, sets up git hooks, adds a `SessionStart` hook for Claude Code, patches `~/.claude.json` safely, and validates Ollama models
- **31 MCP server tests** covering all tools, routing logic, error handling, and edge cases
- LongMemEval benchmark integration and updated benchmark results in README

### Changed
- **LangChain Integration**: `SmritiLangChainHistory.messages` now injects both **System 2** (abstract knowledge from the Semantic Palace) and **System 1** (raw episodic events from the Episode Buffer) into the LLM context, achieving true Dual-Process memory recall.
- **LLM Interface**: `generate_json()` now accepts and forwards a `max_tokens` parameter (default `4096`) for finer control over JSON generation responses.

### Fixed
- **Episode Buffer**: `search_semantic` now falls back to SQLite for consolidated episodes by using `self.get()` instead of `self._episodes.get()`, which previously missed any episode that had been consolidated out of memory. Also over-fetches candidates and truncates to correctly respect `top_k`.

## [0.1.1] - 2025-03-03

### Added
- **FAISS Backend**: Optional FAISS accelerated vector search — auto-detected, falls back to NumPy
- New `backend` parameter for `VectorStore`: `"auto"` (default), `"faiss"`, `"numpy"`
- Vector benchmark script (`benchmarks/vector_benchmark.py`)
- §5.4 Vector Backend Performance Analysis in research paper
- 5 new backend tests (159 total)

### Changed
- `pip install smriti-memory[faiss]` now installs FAISS support

## [0.1.0] - 2025-03-03

### Added
- **Core Architecture**: SMRITI orchestrator with encode/recall/consolidate lifecycle
- **Semantic Palace**: Graph-based memory clustering with typed edges, room auto-creation, and multi-hop associative retrieval
- **Working Memory**: Capacity-bounded (7±2 slots) priority queue with deduplication, active/peripheral context split
- **Attention Gate**: Dual scoring (heuristic + LLM) with 5-dimension salience filter
- **Episode Buffer**: SQLite-backed temporal log with lazy-loading for unconsolidated episodes
- **Consolidation Engine**: Async background processes — chunking, spaced repetition, skill extraction, conflict resolution, reflection generation
- **Retrieval Engine**: Multi-factor scoring (recency × relevance × strength × salience) with spreading activation
- **Meta-Memory**: Confidence mapping, knowledge gap detection, failed-retrieval tracking
- **Vector Store**: Sentence-transformer embeddings with add/search/remove, persistence (`.npy` + `.json`)
- **LLM Interface**: Multi-provider support — Ollama (default), OpenAI, Anthropic, Google Gemini — with retry + exponential backoff
- **Metrics & Observability**: Thread-safe counters, gauges, histograms with JSON snapshot and Prometheus text export
- **Test Suite**: 154 tests across 13 files covering all 12 modules
- **Production Hardening**: Thread safety (locks on all shared state), atomic saves, crash recovery (atexit hooks), input validation, bounded data structures, idempotent close

### Security
- Prompt injection guardrails (`<content>` tag wrapping)
- API key environment variable fallbacks
- Content length limits
- Input validation on all config parameters
