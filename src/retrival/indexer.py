import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class ChunkIndex:
    """Stores processed chunks for BM25 and dense FAISS retrieval."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.chunks = []
        self.bm25 = None
        self.faiss_index = None

    @staticmethod
    def tokenize(text: str):
        return re.findall(r"[a-z0-9]+", text.lower())

    def build(self, chunks):
        if not chunks:
            raise ValueError("Cannot build an index from an empty chunk list")

        self.chunks = chunks

        tokenized_corpus = [self.tokenize(chunk["text"]) for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        embeddings = self.model.encode(
            [chunk["text"] for chunk in chunks],
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")

        dimension = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dimension)
        self.faiss_index.add(embeddings)

        return self

    def save(self, directory: str):
        if self.faiss_index is None:
            raise RuntimeError("Build the index before saving")

        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.faiss_index, str(output / "vectors.faiss"))
        with (output / "chunks.pkl").open("wb") as file:
            pickle.dump(self.chunks, file)
        with (output / "bm25.pkl").open("wb") as file:
            pickle.dump(self.bm25, file)

    @classmethod
    def load(cls, directory: str, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        source = Path(directory)

        index = cls(model_name=model_name)
        index.faiss_index = faiss.read_index(str(source / "vectors.faiss"))

        with (source / "chunks.pkl").open("rb") as file:
            index.chunks = pickle.load(file)
        with (source / "bm25.pkl").open("rb") as file:
            index.bm25 = pickle.load(file)

        return index

    def bm25_search(self, query: str, top_k: int = 10):
        """Return the highest-ranked chunks using keyword matching."""
        if self.bm25 is None:
            raise RuntimeError("Build or load the index before searching")

        scores = self.bm25.get_scores(self.tokenize(query))
        ranked_positions = np.argsort(scores)[::-1][:top_k]

        return [
            {
                "chunk": self.chunks[position],
                "score": float(scores[position]),
                "rank": rank,
            }
            for rank, position in enumerate(ranked_positions, start=1)
        ]

    def dense_search(self, query: str, top_k: int = 10):
        """Return the highest-ranked chunks using semantic similarity."""
        if self.faiss_index is None:
            raise RuntimeError("Build or load the index before searching")

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
        ).astype("float32")

        scores, positions = self.faiss_index.search(query_embedding, top_k)

        results = []
        for rank, (position, score) in enumerate(
            zip(positions[0], scores[0]),
            start=1,
        ):
            if position < 0:
                continue

            results.append({
                "chunk": self.chunks[int(position)],
                "score": float(score),
                "rank": rank,
            })

        return results
