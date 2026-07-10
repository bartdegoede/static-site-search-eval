"""Reduce a Hugo markdown post to the prose we want to embed.

A static embedding model mean-pools its token vectors, so anything that is not
prose -- code, shortcodes, raw HTML widgets -- drags the chunk vector toward
noise. Fuse.js still indexes Hugo's `.Plain`, which *does* include code, so
keyword search remains able to find `pydub` inside a fence.

Out of scope, deliberately left in the prose: footnote markers (`[^BigO]`) and
reference-style links (`[text][ref]`). We do not strip them because the downstream
WordPiece tokenizer splits on the brackets and caret as punctuation, and the
footnote text itself is real prose worth embedding.
"""

import re

_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_FENCE_OPEN = re.compile(r"^(`{3,}|~{3,})")
_SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
_MORE = re.compile(r"<!--\s*more\s*-->", re.IGNORECASE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG = re.compile(r"</?[A-Za-z][^>\n]*>")
_INLINE_CODE = re.compile(r"`+([^`\n]+)`+")
_ANGLE = re.compile(r"[<>]")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_STASH = re.compile(r"\x00(\d+)\x00")
_BLANK_RUN = re.compile(r"\n{3,}")

# CommonMark forbids intraword `_` emphasis, which is why `free_ssl` and
# `snake_case` must survive. `*` has no such rule, so require non-space
# immediately inside the delimiters to avoid eating `2 * 3 * 4`.
_STRONG_STAR = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", re.DOTALL)
_STRONG_US = re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)", re.DOTALL)
_EM_STAR = re.compile(r"\*(?=\S)([^*]+?)(?<=\S)\*")
_EM_US = re.compile(r"(?<!\w)_(?=\S)([^_]+?)(?<=\S)_(?!\w)")


def strip_front_matter(text: str) -> str:
    """Remove only a leading `---` delimited YAML block."""
    return _FRONT_MATTER.sub("", text, count=1)


def strip_code_blocks(text: str) -> str:
    """Remove fenced code blocks (``` or ~~~), honoring CommonMark fence lengths.

    A closing fence must use the same character and be at least as long as the
    opener, so a longer fence can wrap a shorter one. An unterminated fence
    swallows the rest of the document, which is the safe direction: leaking code
    into a mean-pooled embedding is worse than losing prose.
    """
    out: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        m = _FENCE_OPEN.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
            else:
                out.append(line)
        elif (
            m
            and line.strip() == m.group(1)
            and m.group(1)[0] == fence[0]
            and len(m.group(1)) >= len(fence)
        ):
            fence = None
    return "\n".join(out)


def strip_shortcodes(text: str) -> str:
    """Remove Hugo shortcodes and the `<!-- more -->` summary marker."""
    return _SHORTCODE.sub(" ", _MORE.sub(" ", text))


def strip_html(text: str) -> str:
    """Remove HTML comments and single-line tags; keep text between paired tags.

    Only tag-like `<...>` spans are removed (an opening letter or `/`, no
    newline), so bare comparisons such as `k < 3` in prose are left alone.
    """
    return _TAG.sub(" ", _COMMENT.sub(" ", text))


def strip_inline_emphasis(text: str) -> str:
    """Remove `**strong**`, `__strong__`, `*em*`, `_em_`, keeping the inner text.

    Goldmark slugifies a heading's rendered *text content*, so `## It _most
    definitely_ needs supervision` becomes `it-most-definitely-needs-supervision`.
    Leaving the markers in produces `it-_most-definitely_-needs-supervision` and a
    dead `#fragment` link. Strong is stripped before em so `**x**` does not become `*x*`.
    """
    text = _STRONG_STAR.sub(r"\1", text)
    text = _STRONG_US.sub(r"\1", text)
    text = _EM_STAR.sub(r"\1", text)
    return _EM_US.sub(r"\1", text)


def to_prose(text: str) -> str:
    """Full pipeline: strip front matter, fenced code, shortcodes, HTML, images,
    link URLs and inline emphasis markers, returning the embeddable prose.

    Inline code spans are unwrapped (backticks dropped, content kept) after being
    protected from `strip_html` -- a span like `<ShortName>` is real prose whose
    angle brackets would otherwise be eaten as a tag. The angle brackets are then
    dropped from the restored content: they are punctuation noise for a mean-pooled
    embedding, and keeping them would reintroduce a tag-shaped token that a second
    pass of `strip_html` would delete (breaking idempotency).

    Inline emphasis (`**strong**`, `_em_`) is stripped after links (whose text can
    contain emphasis) but before inline code is restored (so code content like
    `a_b_c` is never touched), matching how Goldmark slugifies a heading's rendered
    text content -- see `strip_inline_emphasis`.
    """
    text = strip_front_matter(text)
    text = strip_code_blocks(text)
    text = strip_shortcodes(text)

    spans: list[str] = []

    def _stash(m: re.Match) -> str:
        spans.append(_ANGLE.sub("", m.group(1)))
        return f"\x00{len(spans) - 1}\x00"

    text = _INLINE_CODE.sub(_stash, text)
    text = strip_html(text)
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = strip_inline_emphasis(text)
    text = _STASH.sub(lambda m: spans[int(m.group(1))], text)
    return _BLANK_RUN.sub("\n\n", text).strip()
