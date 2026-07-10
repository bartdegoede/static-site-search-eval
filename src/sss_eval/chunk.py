"""Turn sections into overlapping, sentence-snapped chunks.

Because a static embedding model is an arithmetic mean over token vectors,
chunk size behaves like a model hyperparameter: too long and the vector drifts
toward the common-word centroid of English. The eval sweeps it.
"""

import re
from dataclasses import dataclass

from sss_eval.post import Post

CHUNKER_VERSION = "1"

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Chunk:
    post: str
    title: str
    href: str
    text: str
    snippet: str
    heading: str | None
    anchor: str | None


def split_sentences(text: str) -> list[str]:
    """Split on terminal punctuation followed by a capital-ish start."""
    text = _WS.sub(" ", text).strip()
    return [s for s in _SENTENCE_END.split(text) if s] if text else []


def _pack(sentences: list[str], size: int, overlap: int) -> list[str]:
    out: list[str] = []
    i = 0
    n_sentences = len(sentences)
    while i < n_sentences:
        cur: list[str] = []
        n = 0
        j = i
        while j < n_sentences and (not cur or n + len(sentences[j]) + 1 <= size):
            cur.append(sentences[j])
            n += len(sentences[j]) + 1
            j += 1
        out.append(" ".join(cur))
        if j >= n_sentences:
            break
        # back up over trailing sentences until we've covered `overlap` chars
        back = 0
        k = j
        while k > i + 1 and back < overlap:
            k -= 1
            back += len(sentences[k]) + 1
        i = k
    return out


def chunk_post(
    post: Post,
    size: int = 1000,
    overlap: int = 200,
    title_prefix: bool = True,
) -> list[Chunk]:
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) must be smaller than size ({size})")

    chunks: list[Chunk] = []
    for section in post.sections:
        sentences = split_sentences(section.text)
        if not sentences:
            continue
        for body in _pack(sentences, size, overlap):
            text = f"{post.title}\n\n{body}" if title_prefix else body
            chunks.append(
                Chunk(
                    post=post.slug,
                    title=post.title,
                    href=f"/{post.slug}/",
                    text=text,
                    snippet=body,
                    heading=section.heading,
                    anchor=section.anchor,
                )
            )
    return chunks
