"""Test harness: watch chunking happen on the real HR policy PDFs.

Run with:  .venv\\Scripts\\python.exe test_splitter.py
"""

from src.document_loader import load_documents
from src.text_splitter import split_documents


def main() -> None:
    documents = load_documents("data")
    print(f"Input documents (one per page): {len(documents)}")

    chunks = split_documents(documents, chunk_size=800, chunk_overlap=120)
    print(f"Output chunks: {len(chunks)}")
    print("=" * 60)

    # Show the first few chunks so you can SEE the concepts.
    for i, chunk in enumerate(chunks[:4]):
        text = chunk.page_content
        print(f"\n--- Chunk {i} ---")
        print(f"Length: {len(text)} chars")
        print(f"Metadata: {chunk.metadata}")
        print(f"Text preview: {text[:120]!r}...")

    print("\n" + "=" * 60)

    # Verify every chunk preserved the page-level metadata from Phase 2.
    missing = [
        i
        for i, c in enumerate(chunks)
        if not all(k in c.metadata for k in ("source", "filename", "page", "total_pages"))
    ]
    print(f"Chunks missing source/page metadata: {len(missing)} (expect 0)")

    # Show the distribution of chunk sizes.
    sizes = [len(c.page_content) for c in chunks]
    print(f"Chunk size range: {min(sizes)}–{max(sizes)} chars (target ~800)")

    # Show which PDF each chunk came from.
    by_file: dict[str, int] = {}
    for c in chunks:
        by_file[c.metadata["filename"]] = by_file.get(c.metadata["filename"], 0) + 1
    print("Chunks per file:")
    for name, count in sorted(by_file.items()):
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
