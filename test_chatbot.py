"""Test harness: verify grounded answer generation on the 4 spec questions.

Run with:  .venv\\Scripts\\python.exe test_chatbot.py

This is the first test that checks the LLM is HONEST, not just working.
The critical case is the "maternity insurance" question: the answer is NOT
in the policy PDFs, so the LLM must return the fixed "Information not found"
string instead of inventing an insurance provider.
"""

import shutil

from src.chatbot import NOT_FOUND_STRING, answer_question
from src.document_loader import load_documents
from src.retriever import retrieve_context
from src.text_splitter import split_documents
from src.vector_store import CHROMA_DIR, create_vector_store

# (question, expected filename, expect_not_found)
# expect_not_found=True means the LLM MUST refuse to answer (the answer is
# deliberately absent from the policy corpus).
TEST_QUESTIONS = [
    ("How many annual paid leave days are available?", "leave_policy.pdf", False),
    ("What is the office start time?", "attendance_policy.pdf", False),
    ("When is salary credited?", "salary_policy.pdf", False),
    ("What is the company's maternity insurance provider?", None, True),
]


def main() -> None:
    # Clean rebuild (same wipe as Phases 4-5).
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)

    documents = load_documents("data")
    chunks = split_documents(documents, chunk_size=800, chunk_overlap=120)
    print(f"Input documents: {len(documents)}  |  chunks: {len(chunks)}")
    print("Building vector store (Gemini API call)...")
    vector_store = create_vector_store(chunks)
    print()

    passed = 0
    for question, expected_file, expect_not_found in TEST_QUESTIONS:
        print(f"Q: {question}")

        # Phase 5: retrieve.
        retrieved = retrieve_context(vector_store, question, k=3)

        # Phase 6: generate a grounded answer.
        answer = answer_question(question, retrieved)

        print(f"  Answer: {answer.answer}")
        print(f"  Sources: {answer.sources}")

        # Grounding check.
        answer_lower = answer.answer.lower()
        not_found_lower = NOT_FOUND_STRING.lower()
        says_not_found = not_found_lower in answer_lower

        if expect_not_found:
            # The LLM MUST have refused. If it invented an answer, that's a
            # grounding failure — the exact thing the business rule forbids.
            ok = says_not_found
            detail = (
                "correctly refused (said 'not found')"
                if ok
                else f"FAIL: LLM invented an answer instead of refusing"
            )
        else:
            # The LLM must NOT have refused, and the expected policy file
            # must appear in either the answer text or the structured sources.
            in_sources = any(f == expected_file for f, _ in answer.sources)
            in_text = expected_file in answer_lower
            ok = (not says_not_found) and (in_sources or in_text)
            detail = (
                f"grounded (source: {expected_file} in "
                f"{'sources' if in_sources else 'text'})"
                if ok
                else f"FAIL: expected {expected_file} in answer or sources"
            )

        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {detail}")
        print()
        if ok:
            passed += 1

    print("=" * 60)
    print(f"Grounding accuracy: {passed}/{len(TEST_QUESTIONS)} correct.")
    if passed == len(TEST_QUESTIONS):
        print(
            "Phase 6 OK — LLM answers grounded questions and refuses "
            "ungrounded ones."
        )
    else:
        print("Phase 6 INCOMPLETE — at least one grounding check failed.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
