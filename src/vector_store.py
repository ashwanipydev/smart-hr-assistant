"""Create and manage the ChromaDB vector store."""

import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Load GOOGLE_API_KEY from .env (first place in the project that reads it).
load_dotenv()

# Where the vector database is persisted and how the collection is named.
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "hr_policies"
EMBEDDING_MODEL = "gemini-embedding-001"


def create_vector_store(chunks):
    """Embed chunks with Gemini and persist them in a local ChromaDB.

    Args:
        chunks: List of LangChain Documents produced by Phase 3
            (``split_documents``). Each carries source/page metadata.

    Returns:
        A persisted ``Chroma`` vector store ready for Phase 5 retrieval.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL, api_key=api_key
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )
    return vector_store
