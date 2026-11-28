
# VeriRAG

Local Document Intelligence and Evidence-Grounded AI

VeriRAG is a local Retrieval-Augmented Generation (RAG)
application that allows users to upload PDF documents,
ask natural-language questions, and receive answers
grounded in document evidence.

The application uses Ollama for local LLM inference.

## Features

- PDF text extraction
- Page-aware text chunking
- Semantic search
- BM25 keyword retrieval
- Hybrid retrieval using Reciprocal Rank Fusion
- Optional cross-encoder reranking
- Evidence-grounded answer generation
- Source passage display
- Multi-PDF question answering
- Retrieval evaluation
- Automated tests

## Architecture

PDF Upload
    |
PDF Extraction
    |
Text Chunking
    |
Semantic Search + BM25
    |
Reciprocal Rank Fusion
    |
Optional Reranking
    |
Ollama LLM
    |
Answer + Sources

## Technology Stack

- Python
- Streamlit
- Ollama
- Llama 3.2 3B
- Sentence Transformers
- BM25
- FAISS planned for persistent indexing
- PyPDF
- Pytest

## Requirements

- Python 3.10, 3.11 or 3.12
- Ollama
- Llama 3.2 3B model

## Installation

Clone the repository:

```bash
git clone https://github.com/jawad-ipynb/Local-PDF-Intelligence.git
cd Local-PDF-Intelligence
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the Ollama model:

```bash
ollama pull llama3.2:3b
```

## Run the Application

```bash
streamlit run app.py
```

Upload one or more PDFs and click Process documents.

## Run Tests

```bash
pytest -q
```

## Limitations

- Scanned PDFs require OCR.
- Generated answers may contain errors.
- Retrieval quality depends on chunking and document quality.
- The current application uses in-memory indexing.
- Persistent vector storage is planned.

## Future Improvements

- OCR support
- Persistent vector database
- Advanced retrieval evaluation
- Improved citation validation
- Docker deployment
- GitHub Actions
- Document management

## License

MIT License
