# Smart HR Policy Assistant

A guided practice project: build a document-grounded HR chatbot using Python, Streamlit, LangChain, ChromaDB, and Google Gemini.

> The PDFs in `data/` are fictional training documents. They are not real company policies.

## Project goals
- Load HR policy PDFs.
- Extract and split document text.
- Create embeddings and store them in ChromaDB.
- Retrieve relevant passages for a question.
- Generate an answer grounded in retrieved context.
- Show source document and page information.
- Later, add BM25 retrieval and compare it with vector retrieval.

## Setup

### 1. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and add your Gemini API key.

### 4. Run the app
```bash
streamlit run app.py
```

The app is intentionally a starter scaffold. Complete the TODOs in each module as you work through the phases.

## Folder structure
```text
smart-hr-assistant/
├── data/                  # Sample HR policy PDFs
├── src/
│   ├── document_loader.py # PDF text extraction
│   ├── text_splitter.py   # Chunking
│   ├── vector_store.py    # Embeddings and ChromaDB
│   ├── retriever.py       # Relevant context retrieval
│   └── chatbot.py         # LLM answer generation
├── app.py                 # Streamlit interface
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Grounding rule
If the provided documents do not contain the answer, the assistant must say:

`Information not found in the provided HR policies.`

Do not invent policy details.

## Suggested test questions
1. How many annual paid leave days are available?
2. Can casual leave be carried forward?
3. What is the standard office start time?
4. When is an attendance correction request due?
5. When is salary normally credited?
6. How many days does an employee have to raise a payroll query?

## Practice phases
1. Environment and project setup.
2. PDF loading and text extraction.
3. Text chunking.
4. Embeddings and vector storage.
5. Retrieval.
6. LLM integration and grounded prompting.
7. Streamlit chat UI and source display.
8. BM25-based vectorless retrieval and comparison.

## Instructor materials
- [Open the instructor materials](https://ashwanipydev.github.io/smart-hr-assistant/#) — both the complete teaching guide and the instructor quick start.
