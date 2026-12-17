"""Split extracted document text into retrieval-friendly chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Default cut points, tried in priority order (most → least structural).
# The splitter breaks on the first separator that keeps a chunk near chunk_size.
DEFAULT_SEPARATORS = ["\n\n", "\n", " ", ""]


def split_documents(documents, chunk_size: int = 800, chunk_overlap: int = 120):
    """Split documents while preserving source and page metadata.

    Each input Document (one per PDF page, from Phase 2) is broken into one or
    more smaller chunks. Every chunk inherits the original page's metadata
    (source, filename, page, total_pages) so retrieval can cite where text came
    from. A ``chunk_index`` is added so you can tell which piece of a page a
    chunk is.

    Args:
        documents: List of LangChain Documents (one per PDF page).
        chunk_size: Target max size of a chunk (in characters by default).
        chunk_overlap: Tokens/characters repeated between consecutive chunks.

    Returns:
        List of chunk Documents with preserved + augmented metadata.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=DEFAULT_SEPARATORS,
        length_function=len,  # count characters (swap for a token len if needed)
    )

    chunks = splitter.split_documents(documents)

    # Augment each chunk with a per-page chunk index for easier debugging.
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    return chunks
