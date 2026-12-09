import type {
  Provider,
  ProviderConfig,
  IngestOptions,
  IngestResult,
  SearchOptions,
  IndexingProgressCallback,
} from "../../types/provider"
import type { UnifiedSession } from "../../types/unified"
import { logger } from "../../utils/logger"
import { SMRITI_PROMPTS } from "./prompts"

/**
 * SMRITI Memcore Provider for MemoryBench (supermemoryai/memorybench)
 *
 * Connects to the local Python SMRITI bridge (`smriti_bridge.py`) running on
 * http://127.0.0.1:8765 (configurable via SMRITI_BASE_URL or providerConfig.baseUrl).
 *
 * Key characteristics:
 * - 100% local on-device ingestion and retrieval ($0 cloud ingestion API cost)
 * - Attention gating with Instruction-Pinned Working Memory Slots
 * - Hybrid semantic + FTS5/RRF search with chronological linked-list traversal
 */
export class SmritiProvider implements Provider {
  name = "smriti"
  prompts = SMRITI_PROMPTS
  concurrency = {
    default: 8,
    ingest: 4,
    indexing: 8,
  }

  private baseUrl = "http://127.0.0.1:8765"

  async initialize(config: ProviderConfig): Promise<void> {
    if (config.baseUrl) {
      this.baseUrl = config.baseUrl.replace(/\/$/, "")
    } else if (process.env.SMRITI_BASE_URL) {
      this.baseUrl = process.env.SMRITI_BASE_URL.replace(/\/$/, "")
    }

    const res = await fetch(`${this.baseUrl}/health`)
    if (!res.ok) {
      throw new Error(
        `SMRITI bridge unreachable at ${this.baseUrl}/health (${res.status}). ` +
          `Start it first: python3 benchmarks/memorybench_smriti/smriti_bridge.py`
      )
    }
    logger.info(`Initialized SMRITI Memcore local provider (${this.baseUrl})`)
  }

  async ingest(sessions: UnifiedSession[], options: IngestOptions): Promise<IngestResult> {
    const res = await fetch(`${this.baseUrl}/ingest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        containerTag: options.containerTag,
        sessions,
      }),
    })
    if (!res.ok) {
      const errText = await res.text()
      throw new Error(`SMRITI ingest failed (${res.status}): ${errText}`)
    }
    const data = (await res.json()) as { documentIds: string[] }
    return { documentIds: data.documentIds }
  }

  async awaitIndexing(
    result: IngestResult,
    _containerTag: string,
    onProgress?: IndexingProgressCallback
  ): Promise<void> {
    // SMRITI indexes synchronously on-device during ingest (~40+ turns/sec)
    onProgress?.({
      completedIds: result.documentIds,
      failedIds: [],
      total: result.documentIds.length,
    })
  }

  async search(query: string, options: SearchOptions): Promise<unknown[]> {
    const res = await fetch(`${this.baseUrl}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        containerTag: options.containerTag,
        query,
        limit: options.limit ?? 10,
      }),
    })
    if (!res.ok) {
      const errText = await res.text()
      throw new Error(`SMRITI search failed (${res.status}): ${errText}`)
    }
    const data = (await res.json()) as { results: unknown[] }
    return data.results
  }

  async clear(containerTag: string): Promise<void> {
    const res = await fetch(`${this.baseUrl}/clear`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ containerTag }),
    })
    if (!res.ok) {
      const errText = await res.text()
      throw new Error(`SMRITI clear failed (${res.status}): ${errText}`)
    }
  }
}

export default SmritiProvider
