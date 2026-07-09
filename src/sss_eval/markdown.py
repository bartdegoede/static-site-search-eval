"""Reduce a Hugo markdown post to the prose we want to embed.

A static embedding model mean-pools its token vectors, so anything that is not
prose -- code, shortcodes, raw HTML widgets -- drags the chunk vector toward
noise. Fuse.js still indexes Hugo's `.Plain`, which *does* include code, so
keyword search remains able to find `pydub` inside a fence.
"""

import re

_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_FENCE = re.compile(r"^(`{3,}|~{3,}).*?^\1[^\S\n]*$", re.DOTALL | re.MULTILINE)
_SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
_MORE = re.compile(r"<!--\s*more\s*-->", re.IGNORECASE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_BLANK_RUN = re.compile(r"\n{3,}")


def strip_front_matter(text: str) -> str:
    """Remove only a leading `---` delimited YAML block."""
    return _FRONT_MATTER.sub("", text, count=1)


def strip_code_blocks(text: str) -> str:
    """Remove fenced code blocks, both ``` and ~~~ delimited."""
    return _FENCE.sub("", text)


def strip_shortcodes(text: str) -> str:
    """Remove Hugo shortcodes and the `<!-- more -->` summary marker."""
    return _SHORTCODE.sub(" ", _MORE.sub(" ", text))


def strip_html(text: str) -> str:
    """Remove HTML comments and tags, keeping the text they wrap."""
    return _TAG.sub(" ", _COMMENT.sub(" ", text))


def to_prose(text: str) -> str:
    """Full pipeline: front matter -> fences -> shortcodes -> HTML -> links."""
    text = strip_front_matter(text)
    text = strip_code_blocks(text)
    text = strip_shortcodes(text)
    text = strip_html(text)
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    return _BLANK_RUN.sub("\n\n", text).strip()
