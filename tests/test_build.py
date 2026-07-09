import json
from pathlib import Path

import numpy as np
import pytest

from sss_eval.build import build

pytestmark = pytest.mark.slow

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"


def test_build_writes_a_loadable_artifact_set(tmp_path):
    manifest = build(
        corpus=FIXTURES,
        model_id="minishlab/potion-base-2M",  # smallest; keeps the test quick
        outdir=tmp_path,
        cache_root=tmp_path / "cache",
        chunk_size=1000,
        chunk_overlap=200,
        title_prefix=True,
    )
    assert manifest["dims"] == 64
    assert manifest["vocab_size"] == 29528
    assert manifest["n_chunks"] >= 3
    assert manifest["sss_eval_version"] == "0.1.0"

    chunks = json.loads((tmp_path / manifest["files"]["chunks"]).read_text())
    assert len(chunks) == manifest["n_chunks"]
    assert {"post", "title", "href", "snippet", "heading", "anchor"} <= set(chunks[0])
    assert "text" not in chunks[0]  # the title-prefixed embedded text must not ship

    docs = np.frombuffer(
        (tmp_path / manifest["files"]["docs"]).read_bytes(), dtype=np.int8
    )
    assert docs.size == manifest["n_chunks"] * manifest["dims"]


def test_the_shipped_token_table_reproduces_model2vec_encode(tmp_path):
    """The whole design rests on this: gather + mean + normalize over the
    quantized table must match StaticModel.encode to within quantization error."""
    from model2vec import StaticModel

    from sss_eval.quantize import dequantize_rows

    manifest = build(
        corpus=FIXTURES,
        model_id="minishlab/potion-base-2M",
        outdir=tmp_path,
        cache_root=tmp_path / "cache",
        chunk_size=1000,
        chunk_overlap=200,
        title_prefix=True,
    )
    model = StaticModel.from_pretrained("minishlab/potion-base-2M")

    tokens = np.frombuffer(
        (tmp_path / manifest["files"]["tokens"]).read_bytes(), dtype=np.int8
    )
    tokens = tokens.reshape(manifest["vocab_size"], manifest["dims"])
    scales = np.frombuffer(
        (tmp_path / manifest["files"]["scales"]).read_bytes(), dtype="<f4"
    )
    table = dequantize_rows(tokens, scales)

    for text in ["bloom filters", "how do I add search to a static site", "pydub"]:
        ids = model.tokenize([text])[0]
        if not ids:
            continue
        mine = table[ids].mean(axis=0)
        mine /= np.linalg.norm(mine)
        theirs = model.encode([text])[0]
        assert float(mine @ theirs) >= 0.999, text


def test_vocab_list_is_indexed_by_token_id(tmp_path):
    from model2vec import StaticModel

    manifest = build(
        corpus=FIXTURES,
        model_id="minishlab/potion-base-2M",
        outdir=tmp_path,
        cache_root=tmp_path / "cache",
    )
    vocab = json.loads((tmp_path / manifest["files"]["vocab"]).read_text())
    model = StaticModel.from_pretrained("minishlab/potion-base-2M")
    for token, idx in list(model.tokenizer.get_vocab().items())[:200]:
        assert vocab[idx] == token
