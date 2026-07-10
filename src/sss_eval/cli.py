"""The ``sss-eval`` console script.

``build_parser()`` is factored out of ``main()`` so tests can exercise argument
parsing without executing anything (no numpy import, no model download).
``main()`` imports ``build`` and ``verify_anchors`` lazily, inside the branch
that needs them, so `sss-eval --version` stays fast.
"""

import argparse
from pathlib import Path

from sss_eval import __version__


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sss-eval",
        description="Chunk, embed, and evaluate semantic search over a static site.",
    )
    ap.add_argument("--version", action="version", version=__version__)

    sub = ap.add_subparsers(dest="command", required=True)

    build_ap = sub.add_parser(
        "build", help="Embed a corpus with a potion static model and write artifacts."
    )
    build_ap.add_argument(
        "--corpus", type=Path, required=True, help="directory of markdown posts"
    )
    build_ap.add_argument(
        "--outdir", type=Path, required=True, help="directory to write artifacts to"
    )
    build_ap.add_argument("--model", default="minishlab/potion-base-8M")
    build_ap.add_argument(
        "--dims", type=int, default=None, help="truncate PCA components"
    )
    build_ap.add_argument("--chunk-size", type=int, default=1000, dest="chunk_size")
    build_ap.add_argument(
        "--chunk-overlap", type=int, default=200, dest="chunk_overlap"
    )
    build_ap.add_argument(
        "--cache-root", type=Path, default=Path(".embed-cache"), dest="cache_root"
    )
    build_ap.add_argument(
        "--no-title-prefix",
        action="store_false",
        dest="title_prefix",
        help="do not prefix each chunk's text with its post title",
    )

    verify_ap = sub.add_parser(
        "verify-anchors",
        help="Assert that every indexed anchor exists in the rendered HTML.",
    )
    verify_ap.add_argument("--search-dir", type=Path, required=True, dest="search_dir")
    verify_ap.add_argument("--public", type=Path, required=True)

    return ap


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "build":
        from sss_eval.build import build

        manifest = build(
            corpus=args.corpus,
            model_id=args.model,
            outdir=args.outdir,
            cache_root=args.cache_root,
            dims=args.dims,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            title_prefix=args.title_prefix,
        )
        print(
            f"{manifest['n_chunks']} chunks, {manifest['dims']}d, "
            f"vocab {manifest['vocab_size']} -> {args.outdir}"
        )
    elif args.command == "verify-anchors":
        from sss_eval.verify_anchors import run

        run(search_dir=args.search_dir, public=args.public)


if __name__ == "__main__":
    main()
