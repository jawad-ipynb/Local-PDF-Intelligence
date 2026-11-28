
def evaluate_retrieval(
    retriever,
    questions,
    top_k=5
):
    """
    Evaluate whether expected source chunks
    are retrieved for a list of questions.

    Each question should contain:
    {
        "question": "...",
        "expected_chunk_ids": [0, 1]
    }
    """

    total_questions = len(
        questions
    )

    if total_questions == 0:

        return {
            "total_questions": 0,
            "hit_rate": 0.0
        }

    hits = 0
    reciprocal_ranks = []

    for item in questions:

        query = item["question"]

        expected_ids = set(
            item["expected_chunk_ids"]
        )

        results = retriever.retrieve(
            query,
            top_k=top_k
        )

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        found = False

        for rank, chunk_id in enumerate(
            retrieved_ids,
            start=1
        ):

            if chunk_id in expected_ids:

                hits += 1

                reciprocal_ranks.append(
                    1 / rank
                )

                found = True

                break

        if not found:

            reciprocal_ranks.append(
                0.0
            )

    hit_rate = (
        hits / total_questions
    )

    mrr = (
        sum(reciprocal_ranks)
        / total_questions
    )

    return {
        "total_questions": total_questions,
        "hit_rate": hit_rate,
        "mean_reciprocal_rank": mrr
    }
