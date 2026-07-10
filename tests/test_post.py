import textwrap

from sss_eval.post import parse_post, Section


def _write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(textwrap.dedent(body).lstrip())
    return p


def test_parses_front_matter_fields(tmp_path):
    p = _write(
        tmp_path,
        "a.md",
        """
        ---
        title: "Bloom filters"
        slug: "bloom-filters-and-bitcoin"
        description: "About bloom filters."
        ---

        Intro prose.
    """,
    )
    post = parse_post(p)
    assert post.slug == "bloom-filters-and-bitcoin"
    assert post.title == "Bloom filters"
    assert post.description == "About bloom filters."


def test_prose_before_first_heading_becomes_an_unheaded_section(tmp_path):
    p = _write(
        tmp_path,
        "a.md",
        """
        ---
        title: t
        slug: s
        ---

        Lead paragraph.

        ## First heading

        Under first.
    """,
    )
    post = parse_post(p)
    assert len(post.sections) == 2
    assert post.sections[0] == Section(
        heading=None, anchor=None, text="Lead paragraph."
    )
    assert post.sections[1].heading == "First heading"
    assert post.sections[1].anchor == "first-heading"
    assert "Under first." in post.sections[1].text


def test_heading_text_is_retained_in_the_section_prose(tmp_path):
    p = _write(
        tmp_path,
        "a.md",
        """
        ---
        title: t
        slug: s
        ---

        ## Cosine similarity

        Body.
    """,
    )
    post = parse_post(p)
    assert post.sections[0].text.startswith("Cosine similarity")


def test_duplicate_headings_get_disambiguated_anchors(tmp_path):
    p = _write(
        tmp_path,
        "a.md",
        """
        ---
        title: t
        slug: s
        ---

        ## Setup

        One.

        ## Setup

        Two.
    """,
    )
    post = parse_post(p)
    assert [s.anchor for s in post.sections] == ["setup", "setup-1"]


def test_headings_inside_code_fences_are_not_headings(tmp_path):
    p = _write(
        tmp_path,
        "a.md",
        """
        ---
        title: t
        slug: s
        ---

        Prose.

        ```bash
        # not a heading
        ## also not a heading
        ```

        More prose.
    """,
    )
    post = parse_post(p)
    assert len(post.sections) == 1
    assert post.sections[0].heading is None


def test_slug_falls_back_to_filename_stem_when_absent(tmp_path):
    p = _write(
        tmp_path,
        "2018-03-02-searching.md",
        """
        ---
        title: t
        ---

        Body.
    """,
    )
    assert parse_post(p).slug == "2018-03-02-searching"
