"""Embedding Engine — Local sentence-transformers wrapper"""

import logging
from typing import Union

from sentence_transformers import SentenceTransformer

import config

logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """Local embedding engine using all-MiniLM-L6-v2."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.dimension = config.EMBEDDING_DIMENSION
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded (dim=%d)", self.dimension)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns list of float vectors."""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string. Returns one float vector."""
        embedding = self.model.encode([text], show_progress_bar=False)
        return embedding.tolist()[0]

    def __call__(self, texts: Union[str, list[str]]
                 ) -> Union[list[float], list[list[float]]]:
        if isinstance(texts, str):
            return self.embed_query(texts)
        return self.embed_texts(texts)


# Singleton for reuse across modules
_engine: EmbeddingEngine | None = None


def get_engine() -> EmbeddingEngine:
    global _engine
    if _engine is None:
        _engine = EmbeddingEngine()
    return _engine
