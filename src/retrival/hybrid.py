def reciprocal_rank_fusion(result_lists, k: int = 60, top_k: int = 10):
    """Fuse ranked result lists using Reciprocal Rank Fusion."""
    if k < 0:
        raise ValueError("k must be non-negative")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    fused_scores = {}
    chunks_by_id = {}

    for results in result_lists:
        for result in results:
            chunk = result["chunk"]
            chunk_id = chunk["id"]
            rank = result["rank"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            )
            chunks_by_id.setdefault(chunk_id, chunk)

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: (
            fused_scores[chunk_id],
            chunk_id,
        ),
        reverse=True,
    )

    return [
        {
            "chunk": chunks_by_id[chunk_id],
            "rrf_score": fused_scores[chunk_id],
            "rank": rank,
        }
        for rank, chunk_id in enumerate(ranked_ids[:top_k], start=1)
    ]
