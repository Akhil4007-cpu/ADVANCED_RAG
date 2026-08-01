"""Text Splitter — chunks documents for embedding."""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP, TIKTOKEN_MODEL


def get_text_splitter():
    """Return a tiktoken-aware recursive character text splitter."""
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        model_name=TIKTOKEN_MODEL,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
