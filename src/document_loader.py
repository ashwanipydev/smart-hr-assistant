"""Load and extract text from HR policy PDFs."""

from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfReader


def load_documents(data_dir: str | Path) -> list[Document]:
    """Read PDFs from data_dir and return one LangChain Document per page."""
    directory = Path(data_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory path, got: {directory}")

    documents: list[Document] = []

    for pdf_path in sorted(directory.glob("*.pdf"), key=lambda p: p.name.lower()):
        if not pdf_path.is_file():
            continue

        try:
            reader = PdfReader(pdf_path)
        except Exception as exc:
            print(f"Skipping unreadable PDF '{pdf_path.name}': {exc}")
            continue

        total_pages = len(reader.pages)
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(pdf_path),
                        "filename": pdf_path.name,
                        "page": page_idx,
                        "total_pages": total_pages,
                    },
                )
            )

    return documents