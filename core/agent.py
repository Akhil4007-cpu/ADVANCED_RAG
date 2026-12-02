"""Local RAG agent for the TEDx knowledge base."""

from config.settings import DEFAULT_NAMESPACE
from core.vector_store import search_similar_chunks


class RAGAgent:
    """Semantic retrieval agent that answers questions from the knowledge base."""

    def __init__(self, namespace: str = DEFAULT_NAMESPACE, llm=None):
        self.namespace = namespace
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            from core.llm import get_llm

            self._llm = get_llm()
        return self._llm

    def query(self, user_query: str):
        hits = search_similar_chunks(user_query, namespace=self.namespace, k=4)
        if not hits:
            return (
                "I couldn't find any matching TEDx content in the knowledge base.",
                [],
            )

        context_items = []
        sources = []
        for i, (hit, score) in enumerate(hits, 1):
            metadata = getattr(hit, "metadata", None) or hit.get("metadata", {})
            title = metadata.get("title") or f"Result {i}"
            text = getattr(hit, "page_content", None) or hit.get("text", "")
            context_items.append(f"Title: {title}\nText: {text}")
            sources.append({"title": title, "score": float(score)})

        context = "\n\n".join(context_items)
        answer = self.llm.generate(user_query, context)
        return answer, sources


def build_agent(namespace: str = DEFAULT_NAMESPACE):
    return RAGAgent(namespace)
