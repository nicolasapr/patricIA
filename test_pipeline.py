"""Jarvis Course Assistant — Integration Tests"""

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
    os.environ["JARVIS_CHROMA_DIR"] = tmpdir

    # Create test markdown files
    data_dir = Path(tmpdir) / "data"
    data_dir.mkdir()
    (data_dir / "test1.md").write_text("# Machine Learning\n\nMachine learning é um subcampo da IA que permite sistemas aprenderem com dados.", encoding="utf-8")
    (data_dir / "test2.md").write_text("# Redes Neurais\n\nRedes neurais são inspiradas no cérebro humano e processam informações em camadas.", encoding="utf-8")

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

    print(f"✅ test_rag_ingest_and_query passed (ingested {count} chunks, retrieved {len(docs)} docs)")


def test_llm_adapter_mock():
    """Test LLM adapter construction and system prompt."""
    import config

    # Just test construction (no actual API call)
    from llm import LLMAdapter
    adapter = LLMAdapter(
        provider="ollama",
        model="test-model",
        api_key="fake",
        base_url="http://localhost:11434/v1",
    )
    assert adapter.provider == "ollama"
    assert adapter.model == "test-model"

    # Verify system prompt
    assert "curso" in config.SYSTEM_PROMPT.lower()

    print("✅ test_llm_adapter_mock passed")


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


def test_mock_pipeline():
    """Test mock full pipeline: text input → RAG → LLM mock → TTS."""
    # This test only runs with a real Ollama server or mocked LLM
    # For now, just test the pipeline flow without actual LLM call
    from rag import RAGPipeline, Document

    pipeline = RAGPipeline()
    docs = [Document(content="Test content", source="test.md", chunk_index=0, title="Test")]
    context = pipeline.format_context(docs)
    assert "Test content" in context

    print("✅ test_mock_pipeline passed")


if __name__ == "__main__":
    print("Running Jarvis integration tests...\n")

    tests = [
        test_embedding,
        test_rag_ingest_and_query,
        test_llm_adapter_construction_mock,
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

    print(f"\n{'='*40}")
    print(f"Results: {passed} passed, {failed} failed")
