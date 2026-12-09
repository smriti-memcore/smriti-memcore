"""
SMRITI v2 — Retrieval Engine.
Multi-hop associative retrieval through the Semantic Palace with
retrieval strengthening (testing effect) and effort-based desirable
difficulty bonus.
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from smriti_memcore.fts_index import FTSIndex

from smriti_memcore.models import Memory, MemorySource, SmritiConfig, MemoryStatus
from smriti_memcore.palace import SemanticPalace
from smriti_memcore.working_memory import WorkingMemory
from smriti_memcore.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RetrievalEngine:
    """
    Active retrieval that strengthens memories (the testing effect).
    
    The key innovation: every retrieval is a WRITE operation.
    This implements the most powerful human memory principle — retrieval
    practice — which no existing AI system uses.
    """

    def __init__(
        self,
        palace: SemanticPalace,
        working_memory: WorkingMemory,
        vector_store: VectorStore,
        config: SmritiConfig,
        fts_index: Optional[FTSIndex] = None,
    ):
        self.palace = palace
        self.working_memory = working_memory
        self.vector_store = vector_store
        self.config = config
        self.fts_index = fts_index

        # Retrieval log (for salience weight learning, bounded to prevent memory leaks)
        self.retrieval_log: deque = deque(maxlen=1000)

    def retrieve(
        self,
        query: str,
        context: str = "",
        top_k: Optional[int] = None,
        max_hops: int = 1,
    ) -> List[Memory]:
        """
        Full retrieval pipeline:
        1. Navigate the Semantic Palace (multi-hop)
        2. Multi-factor scoring
        3. Retrieval strengthening (testing effect)
        4. Effort-based desirable difficulty bonus
        5. Admit top results to Working Memory
        """
        top_k = top_k or self.config.retrieval_top_k
        start_time = time.time()

        # Step 1a — vector search (wider candidate pool before epistemic & diversity reranking)
        pool_mult = max(3, int(getattr(self.config, "retrieval_pool_multiplier", 5)))
        vector_candidates = self.palace.search(query, top_k=top_k * pool_mult, max_hops=max_hops)

        if self.fts_index is not None:
            # Step 1b — FTS keyword search
            try:
                fts_results = self.fts_index.search(query, top_k=top_k * pool_mult)
            except Exception:
                logger.warning("FTS search failed — falling back to vector-only retrieval")
                fts_results = []

            # Step 1c — RRF merge → ordered list of IDs
            merged_ids = self._rrf_merge(
                vector_candidates, fts_results, pool_size=top_k * max(2, pool_mult - 1)
            )

            # Step 1d — reconstruct Memory objects; fetch FTS-only IDs from palace
            id_map: Dict[str, Memory] = {m.id: m for m in vector_candidates}
            candidates: List[Memory] = []
            for mid in merged_ids:
                if mid in id_map:
                    candidates.append(id_map[mid])
                else:
                    mem = self.palace.get_memory(mid)
                    if mem is not None:
                        candidates.append(mem)
        else:
            candidates = vector_candidates[: top_k * max(2, pool_mult - 1)]

        if not candidates:
            logger.debug(f"No memories found for query: {query[:60]}...")
            return []

        # 2. Multi-factor scoring (with epistemic source authority)
        query_embedding = self.vector_store.embed(query)
        now = datetime.now()
        is_summary = self._is_summarization_query(query)

        for memory in candidates:
            memory.retrieval_score = self._score_memory(
                memory, query_embedding, now, apply_source_priority=not is_summary
            )

        # Sort by composite retrieval score
        candidates.sort(key=lambda m: m.retrieval_score, reverse=True)

        # Diversity-aware selection (MMR) to prevent single-session near-duplicates
        # from crowding out cross-session updates, contradictions, and timeline events
        diversity_lambda = float(getattr(self.config, "diversity_lambda", 0.85))
        if diversity_lambda < 1.0 and len(candidates) > top_k:
            selected = self._select_diverse(candidates, top_k=top_k, lambda_mult=diversity_lambda)
        else:
            selected = candidates[:top_k]

        # Chronological / Linked-List Traversal for timeline or sequence queries
        if self._is_chronological_query(query):
            selected.sort(key=self._extract_timeline_key)

        # Instruction Pinned Slots: surface active behavioral constraints if queried
        if self._is_instruction_query(query):
            pinned_instructions = [
                s.memory for s in self.working_memory._slots
                if s.memory.status == MemoryStatus.PINNED or s.memory.metadata.get("is_instruction", False)
            ]
            for pin_mem in reversed(pinned_instructions):
                if pin_mem not in selected:
                    selected.insert(0, pin_mem)
            selected = selected[:top_k]

        # 3. THE KEY INNOVATION: Retrieval strengthens the memory
        for memory in selected:
            memory.reinforce(self.config.reinforcement_factor)
            # Recalculate spaced repetition interval
            memory.consecutive_successful_reviews += 1
            memory.next_review = self._next_review_interval(memory)

        # 4. Desirable difficulty: EFFORT-based bonus
        for memory in selected:
            retrieval_effort = self._compute_effort(memory, now)
            if retrieval_effort > self.config.effort_threshold:
                # Hard but found — extra reinforcement
                memory.strength *= self.config.difficulty_bonus
                logger.debug(
                    f"Difficulty bonus applied to {memory.id} "
                    f"(effort={retrieval_effort:.2f})"
                )

        # 5. Admit to working memory
        for memory in selected:
            self.working_memory.admit(memory)

        # Log for salience weight learning
        elapsed_ms = (time.time() - start_time) * 1000
        self.retrieval_log.append({
            "query": query,
            "results": [m.id for m in selected],
            "scores": [m.retrieval_score for m in selected],
            "latency_ms": elapsed_ms,
            "timestamp": now.isoformat(),
        })

        logger.info(
            f"Retrieved {len(selected)} memories for '{query[:40]}...' "
            f"({elapsed_ms:.0f}ms)"
        )
        return selected

    def retrieve_by_id(self, memory_id: str) -> Optional[Memory]:
        """Direct retrieval by ID — still strengthens the memory."""
        memory = self.palace.get_memory(memory_id)
        if memory:
            memory.reinforce(self.config.reinforcement_factor)
        return memory

    @staticmethod
    def _is_chronological_query(query: str) -> bool:
        """Detect whether query asks for chronological order, event sequences, or timelines."""
        patterns = [
            r"\bin what order\b",
            r"\border in which\b",
            r"\bchronological\b",
            r"\bsequence of events\b",
            r"\bwalk me through the order\b",
            r"\bfirst.*second.*third\b",
            r"\btimeline\b",
            r"\border of events\b",
            r"\blist the order\b",
            r"\bprogression of\b",
            r"\bwhat happened first\b",
            r"\bwhat order did\b",
        ]
        q_lower = query.lower()
        return any(re.search(p, q_lower) for p in patterns)

    @staticmethod
    def _extract_timeline_key(m: Memory) -> float:
        """Extract a chronological timestamp or turn order key from a memory."""
        # 1. Explicit metadata
        if "turn_id" in m.metadata:
            try:
                return float(m.metadata["turn_id"])
            except (ValueError, TypeError):
                pass
        # 2. Pattern [Turn 42 | ...]
        match = re.search(r"\[Turn\s+(\d+)", m.content)
        if match:
            return float(match.group(1))
        # 3. Fallback to creation_time timestamp
        if m.creation_time:
            return m.creation_time.timestamp()
        return 0.0

    @staticmethod
    def _is_instruction_query(query: str) -> bool:
        """Detect if the query asks for instructions, formatting rules, or operational constraints."""
        patterns = [
            r"\b(how to implement|how do i|how should i|show me how|what rules|instructions?)\b",
            r"\b(format|table|json|markdown|syntax|code blocks?)\b",
            r"\b(what libraries|what tools|dependencies)\b",
        ]
        q_lower = query.lower()
        return any(re.search(p, q_lower) for p in patterns)

    @staticmethod
    def _is_summarization_query(query: str) -> bool:
        """Detect broad summarization/recap queries where assistant turns are equally relevant."""
        patterns = [
            r"\bsummariz(e|ation|ing)\b",
            r"\bsummary\b",
            r"\brecap\b",
            r"\boverview of\b",
            r"\bkey takeaways\b",
        ]
        q_lower = query.lower()
        return any(re.search(p, q_lower) for p in patterns)

    @staticmethod
    def _select_diverse(
        candidates: List[Memory], top_k: int, lambda_mult: float = 0.85
    ) -> List[Memory]:
        """
        Maximal Marginal Relevance (MMR) selection over already-scored candidates.
        Preserves top-1 verbatim, then penalizes redundant near-duplicate memories
        so multi-session facts, updates, and chronological events stay represented.
        """
        if not candidates or top_k <= 0:
            return []
        if len(candidates) <= top_k:
            return list(candidates)

        # Precompute unit-normalized embedding vectors where available
        vecs: Dict[str, Optional[np.ndarray]] = {}
        for m in candidates:
            if m.embedding:
                arr = np.asarray(m.embedding, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                vecs[m.id] = arr / norm if norm > 1e-8 else None
            else:
                vecs[m.id] = None

        max_score = max(m.retrieval_score for m in candidates)
        scale = max(abs(max_score), 1e-6)

        selected: List[Memory] = [candidates[0]]
        remaining: List[Memory] = list(candidates[1:])

        while len(selected) < top_k and remaining:
            best_idx = 0
            best_mmr = -1e9

            for idx, cand in enumerate(remaining):
                norm_rel = cand.retrieval_score / scale
                c_vec = vecs.get(cand.id)
                max_sim = 0.0
                if c_vec is not None:
                    for sel in selected:
                        s_vec = vecs.get(sel.id)
                        if s_vec is not None:
                            sim = float(np.dot(c_vec, s_vec))
                            if sim > max_sim:
                                max_sim = sim

                mmr = lambda_mult * norm_rel - (1.0 - lambda_mult) * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx

            selected.append(remaining.pop(best_idx))

        return selected

    # ── Scoring ──────────────────────────────────────────

    def _score_memory(
        self,
        memory: Memory,
        query_embedding: np.ndarray,
        now: datetime,
        apply_source_priority: bool = True,
    ) -> float:
        """Multi-factor retrieval scoring with epistemic source authority."""
        # Relevance (cosine similarity)
        if memory.embedding:
            relevance = float(np.dot(query_embedding, np.array(memory.embedding)))
        else:
            relevance = 0.0

        # Recency (exponential decay)
        days_since = (now - memory.last_accessed).total_seconds() / 86400
        recency = self.config.decay_rate ** days_since

        # Strength
        strength = min(memory.strength / 5.0, 1.0)  # Normalize to [0, 1]

        # Salience
        salience = memory.salience.composite

        # Composite score
        score = (
            self.config.relevance_weight * relevance +
            self.config.recency_weight * recency +
            self.config.strength_weight * strength +
            self.config.salience_weight * salience
        )

        # Epistemic authority: first-party USER_STATED facts carry higher trust
        # than verbose DIRECT observations/assistant suggestions.
        if apply_source_priority:
            user_boost = float(getattr(self.config, "user_stated_boost", 0.12))
            if memory.source == MemorySource.USER_STATED:
                score += user_boost
            elif memory.source == MemorySource.DIRECT and len(memory.content) > 2000:
                score -= min(0.04, user_boost * 0.35)

        return score

    def _rrf_merge(
        self,
        vector_candidates: List[Memory],
        fts_results: List[Tuple[str, float]],
        pool_size: int,
        k: int = 60,
    ) -> List[str]:
        scores: Dict[str, float] = defaultdict(float)
        for rank, memory in enumerate(vector_candidates):
            scores[memory.id] += 1.0 / (k + rank + 1)
        for rank, (memory_id, _) in enumerate(fts_results):
            scores[memory_id] += 1.0 / (k + rank + 1)
        return sorted(scores.keys(), key=lambda mid: scores[mid], reverse=True)[:pool_size]

    def _compute_effort(self, memory: Memory, now: datetime) -> float:
        """
        Compute retrieval effort — NOT the same as low relevance.
        
        High effort = multi-hop traversal + long time since access + low strength.
        This is what "desirable difficulty" actually measures.
        """
        hop_effort = memory.hops * 0.5  # Each hop = 0.5 effort
        time_effort = min(
            (now - memory.last_accessed).total_seconds() / (30 * 86400),  # months
            1.0
        )
        weakness_effort = max(0, 1.0 - memory.strength)

        return hop_effort + time_effort + weakness_effort

    def _next_review_interval(self, memory: Memory) -> datetime:
        """Calculate next spaced repetition review time."""
        from datetime import timedelta

        # Base interval expands exponentially with successful reviews
        base_days = 2 ** memory.consecutive_successful_reviews

        # Cap at 180 days
        base_days = min(base_days, 180)

        # Context-shift factor would compress the interval
        # (for now, use strength as a proxy)
        shift_factor = max(0.5, memory.strength / 2.0)

        interval_days = base_days * shift_factor
        return datetime.now() + timedelta(days=interval_days)

    # ── Stats ────────────────────────────────────────────

    def stats(self) -> dict:
        """Retrieval engine statistics."""
        if not self.retrieval_log:
            return {"total_retrievals": 0}

        latencies = [r["latency_ms"] for r in self.retrieval_log]
        return {
            "total_retrievals": len(self.retrieval_log),
            "avg_latency_ms": sum(latencies) / len(latencies),
            "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0,
            "avg_results_per_query": sum(
                len(r["results"]) for r in self.retrieval_log
            ) / len(self.retrieval_log),
        }
