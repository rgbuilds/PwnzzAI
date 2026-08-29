"""FAISS neighbor payload for the Misinformation lab (ranking unchanged)."""
import numpy as np
import pytest

from application.vulnerabilities.ollama_misinformation import _retrieved_hits


def test_misinfo_retrieved_hits_preserve_faiss_order():
    distances = np.array([[0.12, 0.40, 0.88]])
    indices = np.array([[2, 0, 1]])
    chunks = ["first", "second", "third"]
    hits = _retrieved_hits(distances, indices, chunks)
    assert [h["snippet"] for h in hits] == ["third", "first", "second"]
    assert hits[0]["rank"] == 1
    assert hits[0]["index"] == 2
    assert hits[0]["distance"] == pytest.approx(0.12)
