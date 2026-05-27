"""patricIA Course Assistant — Integration Tests"""

import os
import sys
import tempfile
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_embedding():
    """Test embedding engine loads and produces correct dimensions."""
    from embedding import EmbeddingEngine
    engine = EmbeddingEngine()

    # Single query
    vec = engine.embed_query("O que é machine learning?")
    assert len(vec) == 384, f"Expected 384 dims, got {len(vec)}"
    assert all(isinstance(v, float) for v in vec)

    # Batch
    vecs = engine.embed_texts(["texto 1", "texto 2"])
    assert len(vecs) == 2
    assert all(len(v) == 384 for v in vecs)

    print("✅ test_embedding passed")


def test_rag_ingest_and_query():
    """Test RAG pipeline: ingest markdown → query → retrieve."""
    from rag import RAGPipeline

    # Use temp directory for test ChromaDB
    tmpdir = tempfile.mkdtemp()
    os.environ["PATRICIA_CHROMA_DIR"] = tmpdir

    # Create test markdown files
    data_dir = Path(tmpdir) / "data"
    data_dir.mkdir()
    (
        data_dir / "test1.md"
    ).write_text(
        "# Machine Learning\n\n"
        + "Machine learning é um subcampo da IA que permite sistemas aprenderem com dados.",
        encoding="utf-8",
    )
    (
        data_dir / "test2.md"
    ).write_text(
        "# Redes Neurais\n\n"
        + "Redes neurais são inspiradas no cérebro humano e processam informações em camadas.",
        encoding="utf-8",
    )

    pipeline = RAGPipeline()
    count = pipeline.ingest_directory(data_dir)
    assert count > 0, "No chunks ingested"

    # Query
    docs = pipeline.query("O que é machine learning?", top_k=2)
    assert len(docs) > 0, "No documents retrieved"
    assert any("machine learning" in doc.content.lower() for doc in docs), "Relevant doc not found"

    # Format context
    context = pipeline.format_context(docs)
    assert "Fonte" in context, "Context missing source attribution"

    print(
        f"✅ test_rag_ingest_and_query passed (ingested {count} chunks, retrieved {len(docs)} docs)"
    )


def test_tts_engine_construction():
    """Test TTS engine construction (no actual synthesis)."""
    from tts import TTSEngine
    engine = TTSEngine(engine="edge")
    assert engine.engine_name == "edge"

    # Test sentence splitting
    from tts import _split_sentences
    sentences = _split_sentences("Primeira frase. Segunda frase! Terceira?")
    assert len(sentences) == 3

    print("✅ test_tts_engine_construction passed")


def test_orb_state():
    """Test orb state transitions."""
    from orb import OrbStateManager, PipelineState

    manager = OrbStateManager()
    assert manager.current_state == PipelineState.IDLE

    # Simulate full cycle
    import asyncio

    async def test():
        await manager.set_state(PipelineState.LISTENING)
        assert manager.current_state == PipelineState.LISTENING

        await manager.set_state(PipelineState.THINKING)
        assert manager.current_state == PipelineState.THINKING

        await manager.set_state(PipelineState.SPEAKING)
        assert manager.current_state == PipelineState.SPEAKING

        await manager.set_state(PipelineState.IDLE)
        assert manager.current_state == PipelineState.IDLE

    asyncio.run(test())
    print("✅ test_orb_state passed")


def test_llm_adapter_mock():
    """Test LLM adapter with mocked generation to verify history behavior."""
    from llm import LLMAdapter
    import config

    # Mock class to avoid real API calls
    class MockLLMAdapter(LLMAdapter):
        def __init__(self, *args, **kwargs):
            self.history = []
            self.max_history_turns = 10

        def generate(self, system_prompt: str, user_prompt: str, stream: bool = False):
            # Override generate to test history without making requests
            response = f"Mock response to: {user_prompt}"
            self._add_to_history(user_prompt, response)
            return response

    adapter = MockLLMAdapter()

    # Test generation and history
    adapter.generate(config.SYSTEM_PROMPT, "Hello 1")
    assert len(adapter.history) == 2
    assert adapter.history[0]["role"] == "user"
    assert adapter.history[1]["role"] == "assistant"

    # Fill history to test rotation
    adapter.max_history_turns = 2
    adapter.generate(config.SYSTEM_PROMPT, "Hello 2")
    adapter.generate(config.SYSTEM_PROMPT, "Hello 3")
    assert len(adapter.history) == 4 # max 2 turns * 2 (user+assistant)
    assert "Hello 2" in adapter.history[0]["content"]
    assert "Hello 3" in adapter.history[2]["content"]

    print("✅ test_llm_adapter_mock passed")


def test_mock_pipeline():
    """Test mock full pipeline: text input → RAG → LLM mock → TTS."""
    # This test only runs with a real Ollama server or mocked LLM
    # For now, just test the pipeline flow without actual LLM call
    from rag import RAGPipeline, Document

    pipeline = RAGPipeline()
    docs = [
        Document(
            content="Test content",
            source="test.md",
            chunk_index=0,
            title="Test")]
    context = pipeline.format_context(docs)
    assert "Test content" in context

    print("✅ test_mock_pipeline passed")


if __name__ == "__main__":
    print("Running patricIA integration tests...\n")

    tests = [
        test_embedding,
        test_rag_ingest_and_query,
        test_llm_adapter_mock,
        test_tts_engine_construction,
        test_orb_state,
        test_mock_pipeline,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"❌ {test.__name__} failed: {e}")
            failed += 1

    print(f"\n{'=' * 40}")
    print(f"Results: {passed} passed, {failed} failed")
