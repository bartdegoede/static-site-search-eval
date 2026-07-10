import json
from pathlib import Path

import numpy as np
import pytest

from sss_eval.build_arms import (
    ArmSpec,
    load_node_vectors,
    node_arm,
    whole_post_texts,
    write_arm,
)

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"


def _write_node_json(path: Path, **overrides) -> None:
    payload = {
        "model": "test-model",
        "dims": 3,
        "posts": ["alpha-sorting", "beta-hashing"],
        "vectors": [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        "queryVectors": {"q1": [1.0, 1.0, 0.0]},
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload))


def test_load_node_vectors_reads_the_mjs_json_shape(tmp_path):
    path = tmp_path / "node.json"
    _write_node_json(path)

    vecs = load_node_vectors(path)

    assert vecs.shape == (2, 3)
    assert vecs.dtype == np.float32


def test_load_node_vectors_l2_normalizes_rows(tmp_path):
    path = tmp_path / "node.json"
    _write_node_json(path, vectors=[[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]])

    vecs = load_node_vectors(path)

    assert vecs[0] == pytest.approx([0.6, 0.8, 0.0])
    # A zero-norm row is guarded against division by zero, not turned into NaN.
    assert vecs[1] == pytest.approx([0.0, 0.0, 0.0])


def test_whole_post_texts_yields_one_entry_per_post():
    pairs = whole_post_texts(FIXTURES)

    assert [slug for slug, _ in pairs] == [
        "alpha-sorting",
        "beta-hashing",
        "gamma-caching",
    ]


def test_whole_post_texts_prepends_title_and_description():
    pairs = whole_post_texts(FIXTURES)
    text = dict(pairs)["alpha-sorting"]

    assert text.startswith("Alpha: sorting things\n\nHow to put things in order.\n\n")
    # And the section prose itself is still present further down.
    assert "Lead paragraph about ordering." in text


def test_write_arm_emits_vectors_and_a_spec_entry(tmp_path):
    spec = ArmSpec(name="test-arm", download_bytes=123)
    doc_vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    query_vectors = {"q1": np.array([1.0, 0.0], dtype=np.float32)}

    entry = write_arm(
        spec,
        doc_posts=["alpha-sorting", "beta-hashing"],
        doc_vectors=doc_vectors,
        query_vectors=query_vectors,
        outdir=tmp_path,
    )

    assert entry["name"] == "test-arm"
    assert entry["download_bytes"] == 123
    assert entry["doc_posts"] == ["alpha-sorting", "beta-hashing"]

    doc_path = Path(entry["doc_vectors"])
    qry_path = Path(entry["query_vectors"])
    assert doc_path.exists()
    assert qry_path.exists()

    loaded_docs = np.load(doc_path)
    assert loaded_docs.shape == (2, 2)

    loaded_q = np.load(qry_path)
    assert set(loaded_q.files) == {"q1"}
    assert loaded_q["q1"] == pytest.approx([1.0, 0.0])


def test_node_arm_rejects_a_query_set_mismatch(tmp_path):
    json_path = tmp_path / "node.json"
    _write_node_json(json_path, queryVectors={"only-this-query": [1.0, 0.0, 0.0]})

    queries_path = tmp_path / "queries.yaml"
    queries_path.write_text(
        '- query: "different query"\n  family: exact\n  relevant: [alpha-sorting]\n'
    )

    with pytest.raises(ValueError, match="query set mismatch"):
        node_arm("test-node-arm", json_path, 0, queries_path, tmp_path / "out")
