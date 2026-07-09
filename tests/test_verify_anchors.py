import pytest

from sss_eval.verify_anchors import extract_ids, missing_anchors, run


def test_extract_ids_finds_single_and_double_quoted_ids():
    html = '<h2 id="one">One</h2><h3 id=\'two\'>Two</h3><div id="three"></div>'
    assert extract_ids(html) == {"one", "two", "three"}


def test_extract_ids_finds_unquoted_ids_from_minified_html():
    """Hugo's minifyOutput drops the quotes. This is the real shape of public/."""
    html = "<h2 id=generating-the-index>x</h2><a id=top></a><h3 id=fn:1>y</h3>"
    assert extract_ids(html) == {"generating-the-index", "top", "fn:1"}


def test_extract_ids_does_not_swallow_the_closing_bracket_or_next_attribute():
    html = "<h2 id=one class=heading>One</h2>"
    assert extract_ids(html) == {"one"}


def test_missing_anchors_returns_empty_when_every_anchor_is_present():
    chunks = [{"post": "p", "anchor": "one"}, {"post": "p", "anchor": None}]
    assert missing_anchors(chunks, {"p": {"one"}}) == []


def test_missing_anchors_reports_the_offending_post_and_anchor():
    chunks = [{"post": "p", "anchor": "typo"}]
    assert missing_anchors(chunks, {"p": {"one"}}) == [("p", "typo")]


def test_missing_anchors_reports_a_post_with_no_rendered_html_at_all():
    chunks = [{"post": "ghost", "anchor": "one"}]
    assert missing_anchors(chunks, {}) == [("ghost", "one")]


def test_null_anchors_are_never_reported():
    assert missing_anchors([{"post": "p", "anchor": None}], {}) == []


def test_missing_anchors_deduplicates_repeated_post_anchor_pairs():
    chunks = [{"post": "p", "anchor": "typo"}] * 4
    assert missing_anchors(chunks, {"p": set()}) == [("p", "typo")]


def test_run_raises_a_comprehensible_error_when_manifest_is_missing(tmp_path):
    with pytest.raises(SystemExit, match="manifest.json"):
        run(search_dir=tmp_path, public=tmp_path)
