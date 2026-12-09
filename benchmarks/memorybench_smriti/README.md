# SMRITI Provider for Supermemory's MemoryBench

Run **SMRITI Memcore** directly inside [`supermemoryai/memorybench`](https://github.com/supermemoryai/memorybench) for strict apples-to-apples comparisons on **LongMemEval-S**, **LoCoMo**, and **ConvoMem** using the exact same prompts, judges, and **MemScore** (`Quality% / Search Latency ms / Context Tokens`) reported at [supermemory.ai/research](https://supermemory.ai/research/).

---

## Architecture

```
MemoryBench (Bun / TypeScript)
   └── src/providers/smriti/index.ts   ──HTTP/JSON──▶  smriti_bridge.py (Python)
       (implements Provider interface)                     └── Isolated SMRITI instance per containerTag
                                                           └── 100% local embeddings + SQLite FTS5/RRF ($0 API)
```

---

## Quick Setup (3 Steps)

### 1. Start the Local SMRITI Bridge

From the `smriti-memcore` repository root:

```bash
python3 benchmarks/memorybench_smriti/smriti_bridge.py --port 8765
```

Verify health:
```bash
curl -s http://127.0.0.1:8765/health
# {"status": "ok", "provider": "smriti", "mode": "100% local"}
```

### 2. Copy the Provider into `memorybench`

```bash
git clone https://github.com/supermemoryai/memorybench.git
cd memorybench
bun install

mkdir -p src/providers/smriti
cp /path/to/smriti-memcore/benchmarks/memorybench_smriti/provider/* src/providers/smriti/
```

Register `smriti` in three files inside `memorybench`:

1. **`src/types/provider.ts`**:
   ```ts
   export type ProviderName = "supermemory" | "mem0" | "zep" | "filesystem" | "rag" | "smriti"
   ```
2. **`src/providers/index.ts`**:
   ```ts
   import { SmritiProvider } from "./smriti"
   // Add to providers map:
   smriti: SmritiProvider,
   ```
3. **`src/utils/config.ts`**:
   ```ts
   case "smriti":
     return { apiKey: "local", baseUrl: process.env.SMRITI_BASE_URL || "http://127.0.0.1:8765" }
   ```

### 3. Run Benchmarks with MemScore

```bash
# LongMemEval-S (500 questions)
bun run src/index.ts run -p smriti -b longmemeval -j openai -m gpt-4o -r smriti-lme-run1

# LoCoMo
bun run src/index.ts run -p smriti -b locomo -j openai -m gpt-4o -r smriti-locomo-run1

# ConvoMem
bun run src/index.ts run -p smriti -b convomem -j openai -m gpt-4o -r smriti-convomem-run1
```

MemoryBench automatically outputs **MemScore** (`Quality% / Search Latency ms / Context Tokens`) alongside full per-question-type latency and retrieval breakdowns.
