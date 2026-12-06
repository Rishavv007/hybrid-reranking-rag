from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Rerank fused candidates by directly scoring query/chunk pairs."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates, top_k: int = 5):
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not candidates:
            return []

        pairs = [
            (query, candidate["chunk"]["text"])
            for candidate in candidates
        ]
        scores = self.model.predict(pairs)

        reranked = []
        for candidate, score in zip(candidates, scores):
            reranked.append({
                "chunk": candidate["chunk"],
                "rerank_score": float(score),
            })

        reranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        for rank, item in enumerate(reranked[:top_k], start=1):
            item["rank"] = rank

        return reranked[:top_k]
