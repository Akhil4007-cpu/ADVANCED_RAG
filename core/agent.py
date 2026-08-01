"""Local RAG agent for the TEDx knowledge base."""

from config.settings import DEFAULT_NAMESPACE
from core.vector_store import search_similar_chunks


# Defer importing heavy modules until build_agent is called so Streamlit
# can import UI modules without triggering model/vectorstore loads.
def _import_runtime_deps():
    from core.llm import get_llm

    return get_llm


class RAGAgent:
    def __init__(self, namespace: str = DEFAULT_NAMESPACE):
        self.namespace = namespace
        self.llm = None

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
            if hasattr(hit, "metadata"):
                meta = hit.metadata or {}
            else:
                meta = hit.get("metadata", {})

            title = meta.get("title") or f"Result {i}"
            if hasattr(hit, "page_content"):
                text = hit.page_content
            else:
                text = hit.get("text", "")
            context_items.append(f"Title: {title}\nText: {text}")
            sources.append({"title": title, "score": score})

        context = "\n\n".join(context_items)
        answer = self.llm.generate(user_query, context)
        return answer, sources


def build_agent(namespace: str = DEFAULT_NAMESPACE):
    get_llm = _import_runtime_deps()
    agent = RAGAgent(namespace)
    agent.llm = get_llm()
    return agent
