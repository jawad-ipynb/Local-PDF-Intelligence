
"""Hybrid PDF retrieval using semantic search and BM25 keyword search."""

import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class Retriever:
    def __init__(
        self,
        chunks: list[dict] | list[str],
        model_name: str = MODEL_NAME
    ):
        if not chunks:
            raise ValueError("Cannot create a retriever with no chunks.")

        # Support both structured chunks and older plain-text chunks.
        self.chunks = []

        for index, chunk in enumerate(chunks):
            if isinstance(chunk, dict):
                self.chunks.append({
                    "chunk_id": chunk.get("chunk_id", index),
                    "page": chunk.get("page", None),
                    "text": chunk.get("text", "")
                })
            else:
                self.chunks.append({
                    "chunk_id": index,
                    "page": None,
                    "text": str(chunk)
                })

        self.texts = [chunk["text"] for chunk in self.chunks]

        if any(not text.strip() for text in self.texts):
            raise ValueError("One or more chunks contain empty text.")

        self.model = SentenceTransformer(model_name)

        # Only plain text is passed to the embedding model.
        self.embeddings = self.model.encode(
            self.texts,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        tokenized_chunks = [tokenize(text) for text in self.texts]
        self.bm25 = BM25Okapi(tokenized_chunks)

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not query.strip():
            return []

        if k <= 0:
            return []

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]

        semantic_scores = self.embeddings @ query_embedding

        keyword_scores = self.bm25.get_scores(tokenize(query))

        semantic_order = np.argsort(semantic_scores)[::-1]
        keyword_order = np.argsort(keyword_scores)[::-1]

        # Reciprocal Rank Fusion.
        fused_scores = {}

        for rank, index in enumerate(semantic_order):
            fused_scores[index] = fused_scores.get(index, 0) + (
                1 / (60 + rank + 1)
            )

        for rank, index in enumerate(keyword_order):
            fused_scores[index] = fused_scores.get(index, 0) + (
                1 / (60 + rank + 1)
            )

        top_indices = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )[:k]

        results = []

        for index in top_indices:
            results.append({
                "chunk_id": self.chunks[index]["chunk_id"],
                "page": self.chunks[index]["page"],
                "text": self.texts[index],
                "score": float(fused_scores[index]),
                "semantic_score": float(semantic_scores[index]),
                "keyword_score": float(keyword_scores[index])
            })

        return results
