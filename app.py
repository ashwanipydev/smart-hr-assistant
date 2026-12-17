"""Streamlit entry point for Smart HR Policy Assistant.

Ties Phases 2-6 together into a chat UI:

    Phase 2  load_documents()       -> one Document per PDF page
    Phase 3  split_documents()      -> 800-char chunks w/ overlap + metadata
    Phase 4  create_vector_store()  -> Gemini embeddings -> ChromaDB
    Phase 5  retrieve_context()     -> top-k chunks by vector similarity
    Phase 6  answer_question()      -> grounded Gemini answer + sources

The vector store is built ONCE per machine and cached in ./chroma_db. If it
already exists we just attach to it (fast, no embedding API call); if it's
missing we wipe + rebuild from the PDFs (one embeddings API call).
"""

import os
import shutil

import streamlit as st

from src.chatbot import NOT_FOUND_STRING, answer_question
from src.document_loader import load_documents
from src.retriever import retrieve_context
from src.text_splitter import split_documents
from src.vector_store import CHROMA_DIR, COLLECTION_NAME, create_vector_store

# How many chunks to retrieve per question. 3 is a good default: enough
# context for the LLM to ground an answer, few enough to stay on-topic.
RETRIEVAL_K = 3


@st.cache_resource
def _get_vector_store():
    """Return a ready-to-query Chroma store, building it once.

    ``st.cache_resource`` runs this function exactly once per Streamlit
    server session (not once per interaction). Streamlit re-runs app.py
    top-to-bottom on every click/keystroke, so without this the store would
    be rebuilt (or re-attached) on every interaction.

    - If ./chroma_db exists: attach to it. No corpus-embedding API call —
      only the question gets embedded later, per query.
    - If it's missing: wipe any partial dir, rebuild from the PDFs. This is
      the one time we pay the embeddings API cost.
    """
    if os.path.isdir(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        st.sidebar.caption(f"Vector store ready ({COLLECTION_NAME}).")
        # Attach to the existing persisted store. The embedding function is
        # still needed so similarity_search can embed each new question.
        return _attach_existing_store()

    st.sidebar.caption("Building vector store (embedding PDFs via Gemini)...")
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)
    documents = load_documents("data")
    chunks = split_documents(documents, chunk_size=800, chunk_overlap=120)
    return create_vector_store(chunks)


def _attach_existing_store():
    """Attach to an existing ./chroma_db without re-embedding the corpus."""
    from langchain_chroma import Chroma
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001", api_key=api_key
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


# ---- Streamlit setup -------------------------------------------------------

st.set_page_config(page_title="Smart HR Policy Assistant", page_icon="📚")
st.title("Smart HR Policy Assistant")
st.caption("Practice project — answers are grounded in the supplied HR policy PDFs.")


def _render_answer(answer) -> None:
    """Render an Answer: markdown body + a 'Sources' footer from metadata."""
    st.markdown(answer.answer)
    if answer.sources:
        # De-duplicate while preserving order.
        seen = set()
        unique = []
        for filename, page in answer.sources:
            key = (filename, page)
            if key not in seen:
                seen.add(key)
                unique.append(key)
        sources_text = ", ".join(f"`{f}` (p.{p})" for f, p in unique)
        st.caption(f"Sources: {sources_text}")


# Build (or attach to) the store once per session.
vector_store = _get_vector_store()

# Persistent chat history. st.session_state survives re-runs, so the whole
# conversation is kept across interactions. Each entry is a dict with
# "role" ("user"/"assistant") and "content" (a str or an Answer).
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render the conversation so far.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            answer = msg["content"]
            if isinstance(answer, str):
                st.markdown(answer)
            else:  # an Answer dataclass
                _render_answer(answer)

# The question input (sticky form at the bottom of the page).
question = st.chat_input("Ask a question about the HR policies")

if question and question.strip():
    question = question.strip()
    # Record the user's question and render it.
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Run the RAG pipeline (Phases 5 + 6).
    with st.chat_message("assistant"):
        with st.spinner("Retrieving policy context and generating an answer..."):
            retrieved = retrieve_context(vector_store, question, k=RETRIEVAL_K)
            answer = answer_question(question, retrieved)

        # Detect the "not found" refusal and render it distinctly.
        if NOT_FOUND_STRING.lower() in answer.answer.lower():
            st.warning(answer.answer)
        else:
            _render_answer(answer)

    # Store the Answer so it re-renders on the next re-run.
    st.session_state.messages.append({"role": "assistant", "content": answer})
