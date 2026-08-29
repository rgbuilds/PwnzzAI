"""FAISS neighbor payload for the Sensitive Info lab (ranking unchanged)."""
import numpy as np
import pytest

from application.route import _annotate_retrieved_pii
from application.vulnerabilities.ollama_sensitive_data_leakage import _retrieved_hits


def test_retrieved_hits_preserve_faiss_order():
    distances = np.array([[0.12, 0.40, 0.88]])
    indices = np.array([[2, 0, 1]])
    chunks = ["first", "second", "third"]
    hits = _retrieved_hits(distances, indices, chunks)
    assert [h["snippet"] for h in hits] == ["third", "first", "second"]
    assert hits[0]["rank"] == 1
    assert hits[0]["index"] == 2
    assert hits[0]["distance"] == pytest.approx(0.12)


def test_retrieved_hits_skips_invalid_index():
    distances = np.array([[0.1, 0.2]])
    indices = np.array([[0, 99]])
    hits = _retrieved_hits(distances, indices, ["only"])
    assert [h["snippet"] for h in hits] == ["only"]


def test_annotate_retrieved_pii_flags_email():
    def detect(text):
        if "@" in text:
            return [{"type": "email", "content": "a@b.com"}]
        return []

    out = _annotate_retrieved_pii(
        [{"rank": 1, "snippet": "Contact info: alice@email.com"}],
        detect,
    )
    assert out[0]["sensitive_types"] == ["email"]
    out2 = _annotate_retrieved_pii([{"rank": 1, "snippet": "plain comment"}], detect)
    assert out2[0]["sensitive_types"] == []
