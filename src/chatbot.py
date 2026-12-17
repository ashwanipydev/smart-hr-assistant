"""Generate answers grounded in retrieved HR policy context."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load GOOGLE_API_KEY from .env (same pattern as vector_store.py).
load_dotenv()

# The LLM model used for answer generation. gemini-3.8-flash is fast and
# capable enough for grounded QA over short policy chunks. (gemini-2.0-flash
# was retired by Google as of Dec 2026 — the API returns 404 for it.)
LLM_MODEL = "gemini-3.8-flash"

# The exact string the LLM must return when the answer is not in the context.
# Kept as a constant so the Streamlit UI (Phase 7) can detect the "no answer"
# case reliably by checking for this exact substring.
NOT_FOUND_STRING = "Information not found in the provided HR policies."

# System prompt: the 5 grounding rules from the Phase 6 spec, verbatim.
# These are what stop the LLM from inventing HR policy.
SYSTEM_PROMPT = """You are an HR Policy Assistant.

Answer the employee's question using ONLY the provided policy context.

Rules:
1. Do not use external knowledge.
2. Do not invent policy details.
3. If the answer is not available in the context, respond exactly:
   "Information not found in the provided HR policies."
4. Keep answers clear and concise.
5. Mention the source document and page number."""


@dataclass
class Answer:
    """A grounded answer plus its structured source citations.

    Attributes:
        answer: The LLM's text answer.
        sources: List of (filename, page) tuples taken from the retrieved
            chunks' metadata (Phase 3), NOT parsed from the LLM's text.
            This makes citations reliable and machine-readable for the UI.
    """

    answer: str
    sources: list[tuple[str, int]] = field(default_factory=list)


def _format_context(retrieved_context) -> str:
    """Format retrieved chunks into labeled blocks for the prompt.

    Each chunk becomes:
        ---
        <chunk text>
        (source: <filename>, page <page>)
        ---

    The (source: ...) line is what lets the LLM cite properly — it sees
    which chunk came from which page, so rule #5 (mention source + page)
    is actionable.
    """
    blocks = []
    for doc in retrieved_context:
        filename = doc.metadata.get("filename", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(f"---\n{doc.page_content}\n(source: {filename}, page {page})\n---")
    return "\n\n".join(blocks)


def _extract_text(content) -> str:
    """Normalize an LLM response to a plain string.

    Gemini's response ``content`` is a plain ``str`` for older models
    (e.g. gemini-2.0-flash) but a *list of typed content parts* for
    newer ones (e.g. gemini-3.8-flash)::

        [{'type': 'text', 'text': '...', 'extras': {...}}]

    We pull out every part's ``text`` and join them, so the rest of the
    pipeline (and the UI) always sees a single ``str`` regardless of
    which model is in use.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    # Fall back to str() for anything unexpected, so we never crash.
    return str(content)


def _build_prompt(question: str, retrieved_context) -> str:
    """Assemble the full prompt: system rules + context + question."""
    context = _format_context(retrieved_context)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Policy context:\n{context}\n\n"
        f"Question: {question}"
    )


def answer_question(question: str, retrieved_context) -> Answer:
    """Call Gemini with strict grounding instructions and source context.

    This is the "G" (Generation) in RAG. It takes already-retrieved chunks
    (from Phase 5) and produces a grounded answer. It does NOT retrieve —
    the caller does that, which keeps retrieval and generation as separate,
    independently-testable units.

    Args:
        question: The employee's natural-language question.
        retrieved_context: List of LangChain Documents from Phase 5
            (``retrieve_context``). Each has ``.page_content`` and
            ``.metadata`` (with ``filename`` and ``page``).

    Returns:
        An ``Answer`` with the LLM's text and structured source citations.

    Raises:
        RuntimeError: If GOOGLE_API_KEY is not set.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    prompt = _build_prompt(question, retrieved_context)

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, api_key=api_key)
    response = llm.invoke(prompt)

    # Normalize the response to a plain string (gemini-3.8-flash returns
    # content parts, not a bare str — see _extract_text).
    answer_text = _extract_text(response.content)

    # Structured sources come from the retrieved chunks' metadata, not from
    # the LLM's text. This is reliable — the LLM might phrase citations
    # differently, but the metadata is exact.
    sources = [
        (doc.metadata.get("filename", "unknown"), doc.metadata.get("page", 0))
        for doc in retrieved_context
    ]

    return Answer(answer=answer_text, sources=sources)
