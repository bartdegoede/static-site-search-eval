import pytest

from sss_eval.cli import build_parser


def test_build_subcommand_requires_corpus_and_outdir():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["build"])


def test_build_subcommand_parses_the_happy_path():
    args = build_parser().parse_args(
        ["build", "--corpus", "content/post", "--outdir", "static/search"]
    )
    assert args.command == "build"
    assert str(args.corpus) == "content/post"
    assert args.model == "minishlab/potion-base-8M"
    assert args.chunk_size == 1000
    assert args.title_prefix is True


def test_no_title_prefix_flag_inverts_the_default():
    args = build_parser().parse_args(
        ["build", "--corpus", "c", "--outdir", "o", "--no-title-prefix"]
    )
    assert args.title_prefix is False


def test_verify_anchors_subcommand_parses():
    args = build_parser().parse_args(
        ["verify-anchors", "--search-dir", "static/search", "--public", "public"]
    )
    assert args.command == "verify-anchors"


def test_an_unknown_subcommand_exits_nonzero():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["frobnicate"])


def test_no_subcommand_exits_nonzero():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
