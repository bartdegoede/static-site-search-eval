from sss_eval.markdown import (
    strip_front_matter,
    strip_code_blocks,
    strip_shortcodes,
    strip_html,
    to_prose,
)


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
