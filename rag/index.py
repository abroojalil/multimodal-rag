"""In-memory vector index: numpy matrix + item list, saved to disk."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag.loaders import Item


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12, None)


class Index:
    def __init__(self, items: list[Item], vectors: np.ndarray):
        self.items = items
        self.vectors = _normalize(np.asarray(vectors, dtype=np.float32))

    @classmethod
    def build(cls, items: list[Item], embedder) -> "Index":
        vecs = np.zeros((len(items), 0), dtype=np.float32)
        text_ids = [i for i, it in enumerate(items) if it.kind == "text"]
        img_ids = [i for i, it in enumerate(items) if it.kind == "image"]
        parts = {}
        if text_ids:
            parts.update(zip(text_ids, embedder.embed_documents(
                [f"title: {items[i].source} | text: {items[i].content}" for i in text_ids])))
        if img_ids:
            parts.update(zip(img_ids, embedder.embed_images([items[i].content for i in img_ids])))
        if parts:
            vecs = np.stack([parts[i] for i in range(len(items))])
        return cls(items, vecs)

    def search(self, query: str, embedder, k: int = 5) -> list[tuple[Item, float]]:
        if not self.items:
            return []
        q = _normalize(np.asarray(embedder.embed_query(query), dtype=np.float32))
        scores = self.vectors @ q
        order = np.argsort(-scores)[:k]
        return [(self.items[i], float(scores[i])) for i in order]

    def save(self, folder: Path | str) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "items.json").write_text(json.dumps([asdict(i) for i in self.items], indent=1))

    @classmethod
    def load(cls, folder: Path | str) -> "Index":
        folder = Path(folder)
        items = [Item(**d) for d in json.loads((folder / "items.json").read_text())]
        return cls(items, np.load(folder / "vectors.npy"))
