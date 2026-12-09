"""Tests for smriti.retrieval — multi-hop search, spreading activation."""

import pytest
from smriti_memcore.models import SmritiConfig, Memory, MemorySource, SalienceScore
from smriti_memcore.retrieval import RetrievalEngine


class TestBasicRetrieval:
    def test_retrieve_finds_memories(self, palace, vector_store, working_memory, make_memory):
        config = SmritiConfig()
        engine = RetrievalEngine(
            palace=palace, working_memory=working_memory,
            vector_store=vector_store, config=config,
        )

        m = make_memory("Python is a programming language")
        palace.place_memory(m)

        results = engine.retrieve("what is Python?", top_k=5)
        assert len(results) > 0
        assert any("Python" in r.content for r in results)

    def test_retrieve_empty_palace(self, palace, vector_store, working_memory):
        config = SmritiConfig()
        engine = RetrievalEngine(
            palace=palace, working_memory=working_memory,
            vector_store=vector_store, config=config,
        )
        results = engine.retrieve("nothing here", top_k=5)
        assert results == []


class TestRetrievalStats:
    def test_stats(self, palace, vector_store, working_memory):
        config = SmritiConfig()
        engine = RetrievalEngine(
            palace=palace, working_memory=working_memory,
            vector_store=vector_store, config=config,
        )
        s = engine.stats()
        assert "total_retrievals" in s


class TestMultipleMemories:
    def test_top_k_respected(self, palace, vector_store, working_memory, make_memory):
        config = SmritiConfig()
        engine = RetrievalEngine(
            palace=palace, working_memory=working_memory,
            vector_store=vector_store, config=config,
        )

        for i in range(10):
            palace.place_memory(make_memory(f"memory about topic {i}"))

        results = engine.retrieve("topic", top_k=3)
        assert len(results) <= 3


class TestEpistemicAndDiversityRetrieval:
    def test_user_stated_outranks_verbose_direct(self, palace, vector_store, working_memory, make_memory):
        config = SmritiConfig(user_stated_boost=0.15)
        engine = RetrievalEngine(
            palace=palace, working_memory=working_memory,
            vector_store=vector_store, config=config,
        )

        direct_mem = make_memory("Sprint deadline planning details. " * 100, source=MemorySource.DIRECT)
        user_mem = make_memory("My sprint deadline is March 29.", source=MemorySource.USER_STATED)
        palace.place_memory(direct_mem)
        palace.place_memory(user_mem)

        results = engine.retrieve("When is my sprint deadline?", top_k=2)
        assert len(results) == 2
        assert results[0].source == MemorySource.USER_STATED

    def test_mmr_diversity_preserves_top1_and_deduplicates(self, make_memory):
        m1 = make_memory("alpha event", embedding=[1.0, 0.0, 0.0])
        m1.retrieval_score = 0.95
        m2 = make_memory("alpha duplicate", embedding=[0.999, 0.01, 0.0])
        m2.retrieval_score = 0.90
        m3 = make_memory("beta distinct event", embedding=[0.0, 1.0, 0.0])
        m3.retrieval_score = 0.85

        selected = RetrievalEngine._select_diverse([m1, m2, m3], top_k=2, lambda_mult=0.7)
        assert selected[0].id == m1.id
        assert selected[1].id == m3.id
