from pathlib import Path

import pytest

from sss_eval.corpus import load_corpus

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"


def test_load_corpus_returns_posts_sorted_by_path():
    posts = load_corpus(FIXTURES)
    assert [p.slug for p in posts] == ["alpha-sorting", "beta-hashing", "gamma-caching"]


def test_slug_is_read_from_front_matter_not_the_filename():
    posts = {p.slug: p for p in load_corpus(FIXTURES)}
    assert "gamma-caching" in posts
    assert "2020-03-03-gamma-file-name-differs" not in posts


def test_a_missing_corpus_directory_is_an_error_not_an_empty_list():
    with pytest.raises(FileNotFoundError):
        load_corpus(Path("/nonexistent/corpus"))


def test_an_empty_corpus_directory_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no markdown"):
        load_corpus(tmp_path)


def test_fixture_corpus_exercises_the_cases_it_claims_to():
    posts = {p.slug: p for p in load_corpus(FIXTURES)}

    beta = posts["beta-hashing"]
    assert len(beta.sections) == 1
    assert beta.sections[0].heading is None

    alpha = posts["alpha-sorting"]
    assert [s.anchor for s in alpha.sections] == [None, "setup", "setup-1"]
