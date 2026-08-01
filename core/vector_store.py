"""Vector Store — embedding-based semantic retrieval."""

import os
import pickle
import numpy as np

import logging

from config.settings import DEFAULT_NAMESPACE, DATA_DIR
from core.embeddings import LocalEmbeddings, get_embeddings
from core.text_splitter import get_text_splitter

logger = logging.getLogger(__name__)


def _index_paths(namespace: str):
    idx_dir = os.path.join(DATA_DIR, "semantic_index", namespace)
    os.makedirs(idx_dir, exist_ok=True)
    return {
        "dir": idx_dir,
        "embeddings": os.path.join(idx_dir, "embeddings.npz"),
        "chunks": os.path.join(idx_dir, "chunks.pkl"),
    }


def get_vectorstore(namespace: str = DEFAULT_NAMESPACE):
    """Return the loaded semantic embeddings and document chunks."""
    paths = _index_paths(namespace)
    if os.path.exists(paths["embeddings"]) and os.path.exists(paths["chunks"]):
        data = np.load(paths["embeddings"])
        embeddings = data["embeddings"]
        with open(paths["chunks"], "rb") as f:
            chunks = pickle.load(f)
        return embeddings, chunks
    return None


def ingest_documents(documents, namespace: str = DEFAULT_NAMESPACE, max_docs: int = None):
    """Split documents and embed them semantically."""
    if max_docs:
        documents = documents[:max_docs]

    splitter = get_text_splitter()
    chunks = splitter.split_documents(documents)

    texts = []
    for chunk in chunks:
        title = chunk.metadata.get("title", "")
        speaker = chunk.metadata.get("main_speaker", "")
        combined = f"{title} {speaker} {chunk.page_content}".strip()
        texts.append(combined)

    try:
        embeddings = np.array(get_embeddings().embed_texts(texts), dtype=np.float32)
    except Exception as exc:
        logger.warning(
            "GROQ embedding failed during ingestion, falling back to local embeddings: %s",
            exc,
        )
        embeddings = np.array(LocalEmbeddings().embed_texts(texts), dtype=np.float32)

    paths = _index_paths(namespace)
    np.savez_compressed(paths["embeddings"], embeddings=embeddings)
    with open(paths["chunks"], "wb") as f:
        pickle.dump(chunks, f)

    return len(chunks)


def search_similar_chunks(query: str, namespace: str = DEFAULT_NAMESPACE, k: int = 4):
    """Return the top-k most similar document chunks for a query."""
    loaded = get_vectorstore(namespace)
    if loaded is None:
        return []

    embeddings, chunks = loaded
    if embeddings.size == 0:
        return []

    try:
        query_vector = np.array(get_embeddings().embed_query(query), dtype=np.float32)
    except Exception as exc:
        logger.warning(
            "GROQ query embedding failed, falling back to local embeddings: %s",
            exc,
        )
        query_vector = np.array(LocalEmbeddings().embed_query(query), dtype=np.float32)
    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return []

    doc_norms = np.linalg.norm(embeddings, axis=1)
    valid = doc_norms > 0
    if not np.any(valid):
        return []

    normalized_query = query_vector / query_norm
    normalized_embeddings = embeddings[valid] / doc_norms[valid, None]
    similarities = np.zeros(len(embeddings), dtype=np.float32)
    similarities[valid] = normalized_embeddings.dot(normalized_query)

    topk = np.argsort(similarities)[-k:][::-1]
    results = []
    for idx in topk:
        if similarities[idx] <= 0:
            continue
        results.append((chunks[idx], float(similarities[idx])))
    return results


def get_index_stats(namespace: str = DEFAULT_NAMESPACE):
    """Return local semantic collection statistics."""
    paths = _index_paths(namespace)
    if os.path.exists(paths["chunks"]):
        try:
            with open(paths["chunks"], "rb") as f:
                chunks = pickle.load(f)
            return {
                "total_vector_count": len(chunks),
                "collection_name": namespace,
            }
        except Exception:
            return None
    return None
