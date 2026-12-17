from src.document_loader import load_documents

documents = load_documents("data")

print("Total documents:", len(documents))

for doc in documents:
    print("Source:", doc.metadata["source"])
    print("Page:", doc.metadata["page"])
    print("Text:", doc.page_content[:150])
    print("-" * 50)