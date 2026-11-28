
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL,
    SEMANTIC_TOP_K,
    BM25_TOP_K,
    FINAL_TOP_K,
    RRF_K
)


def tokenize(text):
    """
    Simple tokenizer for BM25.
    """

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


class HybridRetriever:

    def __init__(self, chunks):

        if not chunks:
            raise ValueError(
                "Cannot create retriever without chunks."
            )

        self.chunks = chunks

        self.texts = [
            chunk["text"]
            for chunk in chunks
        ]

        self.tokenized_texts = [
            tokenize(text)
            for text in self.texts
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_texts
        )

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        self.embeddings = (
            self.embedding_model.encode(
                self.texts,
                normalize_embeddings=True,
                show_progress_bar=False
            )
        )

    def semantic_search(
        self,
        query,
        top_k=SEMANTIC_TOP_K
    ):

        query_embedding = (
            self.embedding_model.encode(
                [query],
                normalize_embeddings=True
            )[0]
        )

        scores = np.dot(
            self.embeddings,
            query_embedding
        )

        ranked_indices = np.argsort(
            scores
        )[::-1][:top_k]

        results = []

        for index in ranked_indices:

            result = dict(
                self.chunks[index]
            )

            result["semantic_score"] = float(
                scores[index]
            )

            results.append(result)

        return results

    def keyword_search(
        self,
        query,
        top_k=BM25_TOP_K
    ):

        query_tokens = tokenize(query)

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = np.argsort(
            scores
        )[::-1][:top_k]

        results = []

        for index in ranked_indices:

            if scores[index] <= 0:
                continue

            result = dict(
                self.chunks[index]
            )

            result["bm25_score"] = float(
                scores[index]
            )

            results.append(result)

        return results

    def reciprocal_rank_fusion(
        self,
        semantic_results,
        keyword_results,
        k=RRF_K
    ):

        fused_scores = {}

        chunk_lookup = {}

        for rank, result in enumerate(
            semantic_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0)
                + 1 / (k + rank)
            )

            chunk_lookup[chunk_id] = result

        for rank, result in enumerate(
            keyword_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0)
                + 1 / (k + rank)
            )

            chunk_lookup[chunk_id] = result

        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        fused_results = []

        for chunk_id in ranked_ids:

            result = dict(
                chunk_lookup[chunk_id]
            )

            result["rrf_score"] = (
                fused_scores[chunk_id]
            )

            fused_results.append(result)

        return fused_results

    def retrieve(
        self,
        query,
        top_k=FINAL_TOP_K
    ):

        semantic_results = (
            self.semantic_search(query)
        )

        keyword_results = (
            self.keyword_search(query)
        )

        fused_results = (
            self.reciprocal_rank_fusion(
                semantic_results,
                keyword_results
            )
        )

        return fused_results[:top_k]
