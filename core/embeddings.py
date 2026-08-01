"""Embeddings Manager — local sentence-transformers embedder."""

from functools import lru_cache
from typing import List

from config.settings import EMBEDDING_MODEL


class LocalEmbeddings:
    """Simple wrapper around sentence-transformers for local embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "Install sentence-transformers (and torch) to use local embeddings: pip install sentence-transformers"
            ) from exc

        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        emb = self.model.encode(texts, show_progress_bar=False)
        # SentenceTransformer returns numpy arrays; convert to lists
        try:
            return emb.tolist()
        except Exception:
            return [list(e) for e in emb]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]


@lru_cache(maxsize=1)
def get_embeddings():
    return LocalEmbeddings()
