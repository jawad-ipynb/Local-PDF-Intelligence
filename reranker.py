
from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL


class PassageReranker:

    def __init__(
        self,
        model_name=RERANKER_MODEL
    ):

        self.model = CrossEncoder(
            model_name
        )

    def rerank(
        self,
        query,
        passages,
        top_k=5
    ):

        if not passages:
            return []

        pairs = [
            (
                query,
                passage["text"]
            )
            for passage in passages
        ]

        scores = self.model.predict(
            pairs
        )

        reranked = []

        for passage, score in zip(
            passages,
            scores
        ):

            result = dict(passage)

            result["reranker_score"] = float(
                score
            )

            reranked.append(result)

        reranked.sort(
            key=lambda item: item["reranker_score"],
            reverse=True
        )

        return reranked[:top_k]
