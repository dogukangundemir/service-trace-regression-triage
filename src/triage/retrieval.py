"""Search over past incidents with embeddings and Qdrant in local mode."""

import re
import zlib
from collections.abc import Callable, Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

Embedder = Callable[[Sequence[str]], np.ndarray]


def hashing_embedder(texts: Sequence[str]) -> np.ndarray:
    """Return normalised word-count vectors; used by the tests instead of a model."""
    vectors = np.zeros((len(texts), 512))
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()) or [""]:
            vectors[row, zlib.crc32(word.encode()) % 512] += 1
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def load_embedder(name: str) -> Embedder:
    """Return the test embedder for "hashing", otherwise load the given model folder."""
    if name == "hashing":
        return hashing_embedder
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device="cpu")
    return lambda texts: np.asarray(
        model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))


class IncidentIndex:
    """An in-memory Qdrant collection of past incidents."""

    def __init__(self, incidents: Sequence[dict], embed: Embedder) -> None:
        self._embed, self._client = embed, QdrantClient(":memory:")
        vectors = embed([f"{item['title']}. {item['summary']}" for item in incidents])
        parameters = VectorParams(size=vectors.shape[1], distance=Distance.COSINE)
        self._client.create_collection("incidents", vectors_config=parameters)
        self._client.upsert("incidents", points=[
            PointStruct(id=number, vector=vector.tolist(), payload=dict(item))
            for number, (vector, item) in enumerate(zip(vectors, incidents, strict=True))])

    def search(self, query: str, limit: int = 3) -> list[dict]:
        """Return the most similar incidents with their cosine score."""
        vector = self._embed([query])[0].tolist()
        hits = self._client.query_points("incidents", query=vector, limit=int(limit)).points
        names = ("incident_id", "cause", "title", "next_check")
        return [{**{name: hit.payload[name] for name in names}, "score": round(hit.score, 3)}
                for hit in hits]
