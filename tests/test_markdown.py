from pathlib import Path

from sss_eval.markdown import (
    strip_front_matter,
    strip_code_blocks,
    strip_shortcodes,
    strip_html,
    strip_inline_emphasis,
    to_prose,
)

_CORPUS = Path(__file__).resolve().parent.parent / "examples" / "degoe-de" / "corpus"


def test_strip_front_matter_removes_leading_yaml_block():
    src = '---\ntitle: "Hi"\ndraft: false\n---\n\nBody text.\n'
    assert strip_front_matter(src).strip() == "Body text."


def test_strip_front_matter_leaves_later_horizontal_rules_alone():
    src = "---\ntitle: x\n---\n\nAbove.\n\n---\n\nBelow.\n"
    out = strip_front_matter(src)
    assert "Above." in out and "Below." in out and "title: x" not in out


def test_strip_code_blocks_removes_backtick_and_tilde_fences():
    src = "Prose one.\n\n```python\nimport numpy as np\n```\n\nProse two.\n\n~~~\nraw\n~~~\n\nProse three."
    out = strip_code_blocks(src)
    assert "numpy" not in out and "raw" not in out
    assert "Prose one." in out and "Prose two." in out and "Prose three." in out


def test_strip_shortcodes_removes_both_hugo_forms_and_the_more_marker():
    src = 'A {{<audio src="/audio/x.mp3" type="mp3">}} B {{% note %}}C{{% /note %}} D<!-- more -->E'
    out = strip_shortcodes(src)
    assert "audio" not in out and "{{" not in out and "<!-- more -->" not in out
    assert "A" in out and "B" in out and "D" in out and "E" in out


def test_strip_html_drops_tags_but_keeps_their_text():
    src = '<div class="x"><b>Bold</b> words</div>\n<input id="q">\nPlain.'
    out = strip_html(src)
    assert "div" not in out and "class" not in out and "input" not in out
    assert "Bold" in out and "words" in out and "Plain." in out


def test_to_prose_composes_all_four_and_keeps_link_text_drops_images():
    src = (
        "---\ntitle: t\n---\n\n"
        "See [the lunr post](/searching/) for more.\n\n"
        "![a cover image](/img/cover.jpg)\n\n"
        "```js\nconst x = 1;\n```\n\n"
        '{{<audio src="/audio/x.mp3" type="mp3">}}\n\n'
        "<b>Done.</b>\n"
    )
    out = to_prose(src)
    assert "the lunr post" in out
    assert "/searching/" not in out
    assert "cover image" not in out and "cover.jpg" not in out
    assert "const x" not in out
    assert "audio" not in out
    assert "Done." in out
    assert "<b>" not in out


# --- Regression tests for the four review defects ---


def test_strip_html_does_not_swallow_prose_between_bare_comparisons():
    # Defect 1: a bare `<` in prose must not pair with a distant `>` and eat
    # everything (including whole paragraphs) between them.
    src = (
        "If k < 3 hash functions are used, rates increase.\n\n"
        "This paragraph should survive.\n\n"
        "When n > 1000 elements are inserted, it changes."
    )
    out = strip_html(src)
    assert "This paragraph should survive." in out
    assert "hash functions are used" in out
    assert "1000 elements are inserted" in out


def test_strip_html_still_drops_real_tags():
    # The Defect 1 fix must not regress genuine tag removal.
    src = '<div class="x"><b>Bold</b> words</div>\n<input id="q">\n</p>\nPlain.'
    out = strip_html(src)
    assert "div" not in out and "class" not in out and "input" not in out
    assert "Bold" in out and "words" in out and "Plain." in out


def test_to_prose_unwraps_inline_code_containing_angle_bracket_tag_names():
    # Defect 2: `<ShortName>` etc. inside inline code must survive as prose,
    # with the backticks dropped (noise for a mean-pooled embedding).
    src = "It provides a `<ShortName>` and a `<Url>` where you do it."
    out = to_prose(src)
    assert "ShortName" in out and "Url" in out
    assert "`" not in out


def test_opensearch_corpus_post_keeps_its_inline_code_tag_names():
    # Defect 2 reproduced against the frozen eval corpus.
    out = to_prose(
        (
            _CORPUS / "2018-11-21-tab-plus-search-from-your-url-bar-with-opensearch.md"
        ).read_text()
    )
    assert "ShortName" in out
    assert "LongName" in out
    assert "Description" in out
    assert "Url" in out


def test_no_backticks_survive_in_any_corpus_post():
    for p in sorted(_CORPUS.glob("*.md")):
        assert "`" not in to_prose(p.read_text()), p.name


def test_strip_code_blocks_closer_may_be_longer_than_opener():
    # Defect 3: CommonMark allows a closing fence longer than the opener.
    src = "Prose.\n````python\ncode\n`````\nAfter."
    out = strip_code_blocks(src)
    assert "code" not in out
    assert "Prose." in out and "After." in out


def test_strip_code_blocks_unterminated_fence_swallows_rest():
    # Defect 4: an unterminated fence must fail safe -- drop the remainder
    # rather than leak code into the embedding.
    src = "Prose.\n```python\ncode that never closes\nmore code\n"
    out = strip_code_blocks(src)
    assert "Prose." in out
    assert "code that never closes" not in out
    assert "more code" not in out


def test_strip_code_blocks_nested_shorter_fence_does_not_terminate_outer():
    # The 4-backtick outer fence wrapping a 3-backtick inner fence must be
    # removed whole; the inner ``` must not close the outer ````.
    src = "Before.\n````markdown\n```bash\necho hi\n```\ninner prose\n````\nAfter."
    out = strip_code_blocks(src)
    assert "echo hi" not in out
    assert "inner prose" not in out
    assert "Before." in out and "After." in out


def test_to_prose_is_idempotent_across_the_corpus():
    for p in sorted(_CORPUS.glob("*.md")):
        once = to_prose(p.read_text())
        assert to_prose(once) == once, p.name


# --- Inline emphasis stripping (heading anchors must match Goldmark) ---


def test_strip_inline_emphasis_removes_markers_keeps_text():
    assert strip_inline_emphasis("It _most definitely_ needs supervision") == (
        "It most definitely needs supervision"
    )
    assert strip_inline_emphasis("**bold** and *ital*") == "bold and ital"
    assert strip_inline_emphasis("__strong__ here") == "strong here"


def test_strip_inline_emphasis_leaves_intraword_underscores_alone():
    """CommonMark forbids intraword `_` emphasis; `free_ssl` is a real heading word."""
    assert strip_inline_emphasis("free_ssl and re-use") == "free_ssl and re-use"
    assert strip_inline_emphasis("snake_case_name") == "snake_case_name"


def test_strip_inline_emphasis_does_not_eat_multiplication():
    assert strip_inline_emphasis("2 * 3 * 4") == "2 * 3 * 4"


def test_strip_inline_emphasis_strips_strong_before_em():
    assert strip_inline_emphasis("***both***") == "both"


def test_to_prose_strips_emphasis_from_headings():
    src = "---\ntitle: t\n---\n\n## It _most definitely_ needs supervision\n\nBody.\n"
    assert "## It most definitely needs supervision" in to_prose(src)


def test_to_prose_does_not_strip_emphasis_inside_inline_code():
    assert "a_b_c" in to_prose("Use `a_b_c` here.")
