
# Local PDF Intelligence

A local PDF question-answering application using:

- Python
- Streamlit
- Ollama
- Llama 3.2
- Sentence Transformers
- BM25
- Reciprocal Rank Fusion

## Features

- PDF text extraction
- Page-aware chunking
- Document identity extraction
- Semantic search
- Keyword search
- Hybrid retrieval
- Local LLM question answering
- Source passage references

## Requirements

- Python 3.10+
- Ollama
- A local Ollama model

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Download the model if necessary:

```powershell
ollama pull llama3.2:3b
```

Start the application:

```powershell
streamlit run app.py
```

## Tests

```powershell
pytest -q
```

## Limitations

- Scanned PDFs require OCR.
- Model-generated answers can still be incorrect.
- Always verify important answers against cited source passages.
- Retrieval scores are ranking scores, not probabilities of correctness.
