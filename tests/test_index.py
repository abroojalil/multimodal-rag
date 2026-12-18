import numpy as np

from rag.index import Index
from rag.loaders import Item

VOCAB = ["latte", "refund", "seats", "manager"]


class FakeEmbedder:
    """Bag-of-words over a tiny vocab; images map to 'seats'."""

    def _vec(self, text):
        v = np.array([text.lower().count(w) for w in VOCAB], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v)

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_images(self, paths):
        return np.stack([self._vec("seats") for _ in paths])

    def embed_query(self, text):
        return self._vec(text)


ITEMS = [
    Item("a.docx", "text", "refund within 30 days refund"),
    Item("b.json", "text", "oat latte costs 5.25 latte"),
    Item("c.png", "image", "c.png"),
    Item("d.sql", "text", "manager Priya"),
]


def test_search_ranks_best_match_first():
    idx = Index.build(ITEMS, FakeEmbedder())
    hits = idx.search("how much is a latte", FakeEmbedder(), k=2)
    assert hits[0][0].source == "b.json"
    assert len(hits) == 2


def test_image_items_are_searchable():
    idx = Index.build(ITEMS, FakeEmbedder())
    hits = idx.search("how many seats", FakeEmbedder(), k=1)
    assert hits[0][0].source == "c.png"


def test_save_and_load_round_trip(tmp_path):
    idx = Index.build(ITEMS, FakeEmbedder())
    idx.save(tmp_path)
    loaded = Index.load(tmp_path)
    assert loaded.items == idx.items
    assert np.allclose(loaded.vectors, idx.vectors)
