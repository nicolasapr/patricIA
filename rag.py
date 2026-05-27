"""RAG Pipeline — ChromaDB retrieval with local embeddings"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb

import config
from embedding import get_engine

logger = logging.getLogger(__name__)


@dataclass
class Document:
    content: str
    source: str
    chunk_index: int
    title: str


class RAGPipeline:
    """ChromaDB-backed RAG pipeline for course content."""

    def __init__(self):
        self.engine = get_engine()
        self.client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.collection = self.client.get_or_create_collection(
            name="course_content",
            metadata={"hnsw:space": "cosine"},
        )

    def _chunk_text(self, text: str, source: str) -> list[dict]:
        """Split text into chunks with overlap. Simple recursive splitter."""
        chunks = []
        size = config.CHUNK_SIZE
        overlap = config.CHUNK_OVERLAP

        # Extract title from first H1 or use filename
        title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else Path(source).stem

        # Split by paragraphs first, then by character limit
        paragraphs = re.split(r"\n\s*\n", text)
        current_chunk = ""
        chunk_index = 0

        for para in paragraphs:
            if len(current_chunk) + len(para) > size and current_chunk:
                chunks.append({
                    "content": current_chunk.strip(),
                    "source": source,
                    "chunk_index": chunk_index,
                    "title": title,
                })
                chunk_index += 1
                # Keep overlap from previous chunk
                words = current_chunk.split()
                overlap_text = (
                    " ".join(words[-overlap_words:])
                    if (overlap_words := min(len(words), overlap // 5)) > 0
                    else ""
                )
                current_chunk = overlap_text + "\n\n" + para if overlap_text else para
            else:
                current_chunk = current_chunk + "\n\n" + para if current_chunk else para

        # Final chunk
        if current_chunk.strip():
            chunks.append({
                "content": current_chunk.strip(),
                "source": source,
                "chunk_index": chunk_index,
                "title": title,
            })

        return chunks

    def ingest_file(self, filepath: Path) -> int:
        """Ingest a single markdown file into ChromaDB. Returns chunk count."""
        text = filepath.read_text(encoding="utf-8")
        chunks = self._chunk_text(text, filepath.name)

        if not chunks:
            logger.warning("No chunks from %s", filepath)
            return 0

        # Generate embeddings
        texts = [c["content"] for c in chunks]
        embeddings = self.engine.embed_texts(texts)

        # Build IDs and metadata
        ids = [f"{filepath.stem}_{c['chunk_index']}" for c in chunks]
        metadatas = [{"source": c["source"],
                      "chunk_index": c["chunk_index"],
                      "title": c["title"]} for c in chunks]

        # Upsert into collection
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        logger.info("Ingested %d chunks from %s", len(chunks), filepath.name)
        return len(chunks)

    def ingest_directory(self, dirpath: Path | None = None) -> int:
        """Ingest all .md files from a directory. Returns total chunks."""
        dirpath = dirpath or config.DATA_DIR
        total = 0

        for md_file in sorted(dirpath.glob("*.md")):
            try:
                total += self.ingest_file(md_file)
            except Exception as e:
                logger.error("Failed to ingest %s: %s", md_file, e)

        logger.info("Total ingested: %d chunks", total)
        return total

    def query(self, question: str, top_k: int | None = None) -> list[Document]:
        """Query the RAG pipeline. Returns top-k relevant documents."""
        top_k = top_k or config.RAG_TOP_K
        query_embedding = self.engine.embed_query(question)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = []
        if results and results["documents"]:
            for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
                documents.append(Document(
                    content=doc,
                    source=meta.get("source", "unknown"),
                    chunk_index=meta.get("chunk_index", 0),
                    title=meta.get("title", "unknown"),
                ))

        return documents

    def format_context(self, docs: list[Document]) -> str:
        """Format retrieved documents into a context string for the LLM."""
        if not docs:
            return "Nenhum conteúdo relevante encontrado."

        parts = []
        for i, doc in enumerate(docs, 1):
            parts.append(f"[Fonte: {doc.source} | {doc.title}]\n{doc.content}")

        return "\n\n---\n\n".join(parts)

    @property
    def chunk_count(self) -> int:
        return self.collection.count()
