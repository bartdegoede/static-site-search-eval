"""Write chunk texts to JSON so the Node arms embed exactly what Python did.

Also dumps the eval queries, because the Node arms must embed those too -- with
the same model that produced their document vectors, or the two halves of the
comparison live in different vector spaces.
"""

import argparse
import json
from pathlib import Path

import yaml

from sss_eval.build import load_chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--queries", type=Path, default=None, help="also dump query texts")
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--chunk-overlap", type=int, default=200)
    ap.add_argument("--no-title-prefix", action="store_true")
    a = ap.parse_args()

    chunks = load_chunks(a.corpus, a.chunk_size, a.chunk_overlap, not a.no_title_prefix)
    payload = {"chunks": [{"post": c.post, "text": c.text} for c in chunks]}
    if a.queries:
        payload["queries"] = [q["query"] for q in yaml.safe_load(a.queries.read_text())]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"{len(chunks)} chunks, {len(payload.get('queries', []))} queries -> {a.out}")


if __name__ == "__main__":
    main()
