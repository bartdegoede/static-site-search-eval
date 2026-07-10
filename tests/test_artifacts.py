import json

import numpy as np

from sss_eval.artifacts import ArtifactSet, write_artifacts


def _fixture():
    return ArtifactSet(
        model_id="minishlab/potion-base-8M",
        dims=4,
        chunk_size=1000,
        chunk_overlap=200,
        title_prefix=True,
        chunker_version="1",
        sss_eval_version="0.1.0",
        chunks=[
            {
                "post": "p",
                "title": "T",
                "href": "/p/",
                "snippet": "s",
                "heading": None,
                "anchor": None,
            }
        ],
        doc_vectors=np.array([[1, 2, 3, 4]], dtype=np.int8),
        token_table=np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int8),
        token_scales=np.array([0.5, 0.25], dtype=np.float32),
        vocab=["[PAD]", "hello"],
    )


def test_write_artifacts_emits_every_file_named_in_the_manifest(tmp_path):
    write_artifacts(_fixture(), tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    for key in ("chunks", "docs", "tokens", "scales", "vocab"):
        assert (tmp_path / manifest["files"][key]).exists()


def test_manifest_records_model_and_chunker_configuration(tmp_path):
    write_artifacts(_fixture(), tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["model_id"] == "minishlab/potion-base-8M"
    assert manifest["dims"] == 4
    assert manifest["vocab_size"] == 2
    assert manifest["n_chunks"] == 1
    assert manifest["chunk_size"] == 1000
    assert manifest["title_prefix"] is True
    assert manifest["sss_eval_version"] == "0.1.0"


def test_filenames_carry_a_content_hash(tmp_path):
    write_artifacts(_fixture(), tmp_path)
    name = json.loads((tmp_path / "manifest.json").read_text())["files"]["docs"]
    assert (
        name.startswith("docs.") and name.endswith(".bin") and len(name.split(".")) == 3
    )


def test_identical_content_produces_identical_filenames(tmp_path):
    write_artifacts(_fixture(), tmp_path / "a")
    write_artifacts(_fixture(), tmp_path / "b")
    a = json.loads((tmp_path / "a" / "manifest.json").read_text())["files"]
    b = json.loads((tmp_path / "b" / "manifest.json").read_text())["files"]
    assert a == b


def test_binaries_round_trip_through_raw_bytes(tmp_path):
    art = _fixture()
    write_artifacts(art, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    tokens = np.frombuffer(
        (tmp_path / manifest["files"]["tokens"]).read_bytes(), dtype=np.int8
    )
    np.testing.assert_array_equal(tokens.reshape(2, 4), art.token_table)

    scales = np.frombuffer(
        (tmp_path / manifest["files"]["scales"]).read_bytes(), dtype="<f4"
    )
    np.testing.assert_array_equal(scales, art.token_scales)

    vocab = json.loads((tmp_path / manifest["files"]["vocab"]).read_text())
    assert vocab == ["[PAD]", "hello"]


def test_binary_lengths_agree_with_manifest_dimensions(tmp_path):
    art = _fixture()
    write_artifacts(art, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    dims = manifest["dims"]
    vocab_size = manifest["vocab_size"]
    n_chunks = manifest["n_chunks"]

    docs_bytes = (tmp_path / manifest["files"]["docs"]).read_bytes()
    tokens_bytes = (tmp_path / manifest["files"]["tokens"]).read_bytes()
    scales_bytes = (tmp_path / manifest["files"]["scales"]).read_bytes()

    assert len(docs_bytes) == n_chunks * dims
    assert len(tokens_bytes) == vocab_size * dims
    assert len(scales_bytes) == vocab_size * 4


def test_chunk_count_agrees_across_chunks_json_and_docs_bin(tmp_path):
    art = _fixture()
    write_artifacts(art, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    chunks_json = json.loads((tmp_path / manifest["files"]["chunks"]).read_text())
    docs_bytes = (tmp_path / manifest["files"]["docs"]).read_bytes()

    assert (
        manifest["n_chunks"] == len(chunks_json) == len(docs_bytes) // manifest["dims"]
    )


def test_chunk_key_order_does_not_change_the_content_hash(tmp_path):
    art_a = _fixture()
    art_b = _fixture()
    # Same semantic content, different key insertion order.
    art_b.chunks = [
        {
            "heading": None,
            "anchor": None,
            "snippet": "s",
            "href": "/p/",
            "title": "T",
            "post": "p",
        }
    ]

    write_artifacts(art_a, tmp_path / "a")
    write_artifacts(art_b, tmp_path / "b")

    a_name = json.loads((tmp_path / "a" / "manifest.json").read_text())["files"][
        "chunks"
    ]
    b_name = json.loads((tmp_path / "b" / "manifest.json").read_text())["files"][
        "chunks"
    ]
    assert a_name == b_name


def test_vocab_round_trips_non_ascii_and_embedded_quote_tokens(tmp_path):
    art = _fixture()
    art.vocab = ["[PAD]", 'hello "there"', "##é"]
    write_artifacts(art, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    raw = (tmp_path / manifest["files"]["vocab"]).read_bytes()
    # ensure_ascii=False means the non-ASCII token is stored as literal UTF-8,
    # not a \uXXXX escape.
    assert "é".encode("utf-8") in raw

    vocab = json.loads(raw.decode("utf-8"))
    assert vocab == ["[PAD]", 'hello "there"', "##é"]


def test_empty_chunk_set_writes_successfully_with_zero_length_docs(tmp_path):
    art = _fixture()
    art.chunks = []
    art.doc_vectors = np.zeros((0, art.dims), dtype=np.int8)

    write_artifacts(art, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    assert manifest["n_chunks"] == 0
    docs_bytes = (tmp_path / manifest["files"]["docs"]).read_bytes()
    assert docs_bytes == b""
    assert json.loads((tmp_path / manifest["files"]["chunks"]).read_text()) == []


def test_scales_bytes_are_little_endian_regardless_of_source_byte_order(tmp_path):
    import struct

    art = _fixture()
    # Force a big-endian source array to prove the writer normalizes to <f4.
    art.token_scales = np.array([1.5, -2.25], dtype=">f4")
    write_artifacts(art, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    raw = (tmp_path / manifest["files"]["scales"]).read_bytes()
    expected = struct.pack("<ff", 1.5, -2.25)
    assert raw == expected
