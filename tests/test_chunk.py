import pytest

from sss_eval.chunk import CHUNKER_VERSION, _pack, chunk_post, split_sentences
from sss_eval.post import Post, Section


def _post(sections):
    return Post(slug="s", title="My Title", description="d", sections=sections)


def test_split_sentences_breaks_on_terminal_punctuation():
    assert split_sentences("One. Two! Three? Four") == [
        "One.",
        "Two!",
        "Three?",
        "Four",
    ]


def test_split_sentences_does_not_break_on_decimal_points():
    assert split_sentences("Version 3.14 shipped.") == ["Version 3.14 shipped."]


def test_short_section_yields_exactly_one_chunk():
    chunks = chunk_post(
        _post([Section(None, None, "Short prose.")]), size=1000, overlap=200
    )
    assert len(chunks) == 1
    assert chunks[0].snippet == "Short prose."


def test_chunks_carry_the_section_heading_and_anchor():
    chunks = chunk_post(
        _post([Section("Setup", "setup", "Setup\n\nBody.")]), size=1000, overlap=200
    )
    assert chunks[0].heading == "Setup"
    assert chunks[0].anchor == "setup"


def test_long_section_splits_with_overlapping_content():
    body = " ".join(f"Sentence number {i} here." for i in range(200))
    chunks = chunk_post(_post([Section(None, None, body)]), size=1000, overlap=200)
    assert len(chunks) > 1
    assert all(len(c.snippet) <= 1400 for c in chunks)
    # consecutive chunks share text
    assert chunks[0].snippet.split()[-3] in chunks[1].snippet


def test_title_prefix_affects_embedded_text_but_not_the_snippet():
    on = chunk_post(
        _post([Section(None, None, "Body.")]), size=1000, overlap=200, title_prefix=True
    )
    off = chunk_post(
        _post([Section(None, None, "Body.")]),
        size=1000,
        overlap=200,
        title_prefix=False,
    )
    assert on[0].text.startswith("My Title")
    assert on[0].snippet == "Body."
    assert off[0].text == "Body."
    assert off[0].snippet == "Body."


def test_chunks_never_straddle_a_section_boundary():
    post = _post([Section("A", "a", "Alpha."), Section("B", "b", "Beta.")])
    chunks = chunk_post(post, size=1000, overlap=200)
    assert len(chunks) == 2
    assert "Beta" not in chunks[0].snippet
    assert "Alpha" not in chunks[1].snippet


def test_href_is_derived_from_the_slug():
    chunks = chunk_post(_post([Section(None, None, "x")]), size=1000, overlap=200)
    assert chunks[0].href == "/s/"


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_post(_post([Section(None, None, "x")]), size=100, overlap=100)


def test_chunker_version_is_a_string():
    assert isinstance(CHUNKER_VERSION, str) and CHUNKER_VERSION


def test_empty_sections_are_skipped():
    chunks = chunk_post(
        _post([Section(None, None, "   "), Section("B", "b", "Beta.")]),
        size=1000,
        overlap=200,
    )
    assert len(chunks) == 1
    assert chunks[0].anchor == "b"


# -- Step 5 adversarial checks --------------------------------------------


def test_pack_terminates_with_overlap_one_less_than_size():
    # overlap is almost as large as size: the back-up step could, in a buggy
    # implementation, back up all the way to the start of the window and
    # never advance. It must still make progress and finish.
    sentences = [f"S{i}." for i in range(300)]
    out = _pack(sentences, size=50, overlap=49)
    assert len(out) > 0
    assert len(out) <= len(sentences)  # each step advances at least one sentence


def test_pack_admits_a_single_sentence_longer_than_size():
    # The `not cur` guard in _pack lets an oversized sentence through as its
    # own chunk rather than looping forever trying to shrink it further.
    long_sentence = ("word " * 100 + "end.").strip()
    out = _pack([long_sentence], size=50, overlap=10)
    assert len(out) == 1
    assert len(out[0]) > 50


def test_pack_overlap_shares_whole_sentences_and_makes_real_progress():
    body = " ".join(f"Sentence number {i} here." for i in range(200))
    sentences = split_sentences(body)
    chunks = _pack(sentences, size=1000, overlap=200)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        sent_a = set(split_sentences(a))
        sent_b = set(split_sentences(b))
        assert sent_a & sent_b, "consecutive chunks should share a whole sentence"
        assert (
            not sent_b <= sent_a
        ), "next chunk must not be a subset of the previous one"


def test_pack_with_zero_overlap_is_non_overlapping_and_terminates():
    body = " ".join(f"Sentence number {i} here." for i in range(200))
    sentences = split_sentences(body)
    chunks = _pack(sentences, size=1000, overlap=0)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        assert not set(split_sentences(a)) & set(split_sentences(b))
