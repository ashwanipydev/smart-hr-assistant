"""Test harness: verify retrieval accuracy on the 4 spec questions.

Run with:  .venv\\Scripts\\python.exe test_retriever.py

Unlike Phases 1-4 (smoke tests), this one checks that retrieval is RIGHT,
not just working: for each question, the top-1 chunk must come from the
expected policy file.
"""

import shutil

from src.document_loader import load_documents
from src.retriever import retrieve_context
from src.text_splitter import split_documents
from src.vector_store import CHROMA_DIR, create_vector_store

# (question, expected filename) from the Phase 5 spec.
TEST_QUESTIONS = [
    ("How many annual paid leave days are available?", "leave_policy.pdf"),
    ("What is the office start time?", "attendance_policy.pdf"),
    ("When is salary credited?", "salary_policy.pdf"),
    ("Can employees carry forward casual leave?", "leave_policy.pdf"),
]


def main() -> None:
    # Clean rebuild so this run is deterministic (same wipe as test_vector_store.py).
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)

    documents = load_documents("data")
    chunks = split_documents(documents, chunk_size=800, chunk_overlap=120)
    print(f"Input documents: {len(documents)}  |  chunks: {len(chunks)}")
    print("Building vector store (Gemini API call)...")
    vector_store = create_vector_store(chunks)
    print()

    passed = 0
    for question, expected_file in TEST_QUESTIONS:
        results = retrieve_context(vector_store, question, k=3)
        print(f"Q: {question}")
        for rank, doc in enumerate(results, start=1):
            marker = ""
            if rank == 1:
                marker = "  <-- top-1"
            print(f"  rank {rank}: {doc.metadata['filename']:30s}  "
                  f"p{doc.metadata['page']}  "
                  f"{doc.page_content[:60]!r}...{marker}")
        top1_file = results[0].metadata["filename"] if results else None
        # Also report where the expected chunk actually ranked (if present).
        expected_rank = next(
            (r for r, d in enumerate(results, 1)
             if d.metadata["filename"] == expected_file),
            None,
        )
        ok = top1_file == expected_file
        status = "PASS" if ok else "FAIL"
        rank_info = f"expected at rank {expected_rank}" if expected_rank else "expected NOT in top-3"
        print(f"  [{status}] top-1={top1_file}  (expected {expected_file}; {rank_info})")
        print()
        if ok:
            passed += 1

    print("=" * 60)
    print(f"Retrieval accuracy: {passed}/{len(TEST_QUESTIONS)} top-1 correct.")
    if passed == len(TEST_QUESTIONS):
        print("Phase 5 OK — retriever returns the right policy for every question.")
    else:
        print("Phase 5 INCOMPLETE — at least one question retrieved the wrong policy.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
