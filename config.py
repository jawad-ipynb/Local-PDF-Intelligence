from dotenv import load_dotenv
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
INDEX_DIR = DATA_DIR / "indexes"

DATA_DIR.mkdir(exist_ok=True)
DOCUMENTS_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

# Ollama
OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "llama3.2:3b"
)

# Embeddings
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)

# Chunking
CHUNK_SIZE = int(
    os.getenv("CHUNK_SIZE", "250")
)

CHUNK_OVERLAP = int(
    os.getenv("CHUNK_OVERLAP", "40")
)

# Retrieval
SEMANTIC_TOP_K = int(
    os.getenv("SEMANTIC_TOP_K", "5")
)

BM25_TOP_K = int(
    os.getenv("BM25_TOP_K", "5")
)

FINAL_TOP_K = int(
    os.getenv("FINAL_TOP_K", "5")
)

RRF_K = int(
    os.getenv("RRF_K", "60")
)

# Reranking
RERANKER_ENABLED = (
    os.getenv("RERANKER_ENABLED", "false").lower()
    == "true"
)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# LLM
LLM_TEMPERATURE = float(
    os.getenv("LLM_TEMPERATURE", "0.1")
)

LLM_TIMEOUT = int(
    os.getenv("LLM_TIMEOUT", "120")
)

# Validation
if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be positive")

if CHUNK_OVERLAP < 0:
    raise ValueError("CHUNK_OVERLAP cannot be negative")

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"
    )

if FINAL_TOP_K <= 0:
    raise ValueError("FINAL_TOP_K must be positive")
