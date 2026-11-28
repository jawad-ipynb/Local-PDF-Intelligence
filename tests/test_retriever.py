
from retriever import (
    tokenize,
    HybridRetriever
)


def test_tokenize():

    result = tokenize(
        "Artificial Intelligence 2026!"
    )

    assert result == [
        "artificial",
        "intelligence",
        "2026"
    ]


def test_rrf():

    retriever = HybridRetriever.__new__(
        HybridRetriever
    )

    semantic = [
        {
            "chunk_id": 1,
            "text": "first"
        },
        {
            "chunk_id": 2,
            "text": "second"
        }
    ]

    keyword = [
        {
            "chunk_id": 2,
            "text": "second"
        },
        {
            "chunk_id": 3,
            "text": "third"
        }
    ]

    results = (
        retriever.reciprocal_rank_fusion(
            semantic,
            keyword,
            k=60
        )
    )

    assert results[0]["chunk_id"] == 2

    assert len(results) == 3
