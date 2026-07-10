"""Discover and parse a directory of markdown posts.

The corpus directory is always supplied by the caller. Nothing in this package
knows what a Hugo blog looks like.
"""

from pathlib import Path

from sss_eval.post import Post, parse_post


def load_corpus(corpus_dir: Path) -> list[Post]:
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"corpus directory does not exist: {corpus_dir}")
    paths = sorted(corpus_dir.glob("*.md"))
    if not paths:
        raise ValueError(f"no markdown files in {corpus_dir}")
    return [parse_post(p) for p in paths]
