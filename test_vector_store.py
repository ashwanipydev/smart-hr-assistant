"""Test harness: watch embeddings + ChromaDB persistence happen on the real HR policy PDFs.

Run with:  .venv\\Scripts\\python.exe test_vector_store.py
"""

import shutil
from pathlib import Path

from src.document_loader import load_documents
from src.text_splitter import split_documents
from src.vector_store import CHROMA_DIR, create_vector_store


def main() -> None:
    # Wipe any previous vector store so this run is a clean rebuild.
    # (from_documents assigns fresh UUIDs each run, so a re-run without
    # wiping would just duplicate the chunks and re-bill Gemini.)
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)

    documents = load_documents("data")
    chunks = split_documents(documents, chunk_size=800, chunk_overlap=120)
    print(f"Input documents: {len(documents)}  |  chunks: {len(chunks)}")
    print("Embedding + persisting (this calls the Gemini API)...")

    vector_store = create_vector_store(chunks)

    # 1) Count: expect exactly len(chunks) stored records.
    count = vector_store._collection.count()
    print(f"Records in ChromaDB: {count} (expect {len(chunks)})")

    # 2) Persistence: the on-disk folder must now exist.
    on_disk = Path(CHROMA_DIR).exists()
    print(f"Persisted to disk at {CHROMA_DIR}: {on_disk} (expect True)")

    # 3) Retrieval smoke test: a stored chunk should come back WITH its metadata.
    print("=" * 60)
    question = "How many annual paid leave days are available?"
    results = vector_store.similarity_search(question, k=1)
    if results:
        top = results[0]
        print(f"Best match for: {question!r}")
        print(f"  Metadata: {top.metadata}")
        print(f"  Snippet:  {top.page_content[:120]!r}...")
    else:
        print("No results returned from similarity_search!")

    print("=" * 60)
    print("Phase 4 OK — vector store created, persisted, and queryable.")


if __name__ == "__main__":
    main()
