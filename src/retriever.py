"""Retrieve relevant policy passages for a user question."""


def retrieve_context(vector_store, question: str, k: int = 4):
    """Retrieve the top-k chunks most relevant to the question.

    This is the entire RAG "R" (Retrieval). It does NOT generate an answer —
    it only finds the chunks most likely to contain one. The LLM-based
    answer generation happens in Phase 6 (src/chatbot.py).

    Args:
        vector_store: A persisted Chroma vector store (from Phase 4).
        question: The employee's natural-language question.
        k: How many chunks to return. Default 4; pass 3 for the Phase 5
            test harness per the task spec.

    Returns:
        A list of LangChain ``Document`` objects, most-relevant first.
        Each has:
            - ``.page_content`` — the chunk text
            - ``.metadata`` — dict with ``source``, ``filename``, ``page``,
              ``total_pages``, ``chunk_index`` (the Phase 3 metadata, intact).
    """
    return vector_store.similarity_search(question, k=k)
