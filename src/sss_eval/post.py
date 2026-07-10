"""Parse a markdown post into (heading, anchor, prose) sections."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from sss_eval.anchors import AnchorAllocator
from sss_eval.markdown import to_prose

_FRONT_MATTER_BODY = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Section:
    heading: str | None
    anchor: str | None
    text: str


@dataclass(frozen=True)
class Post:
    slug: str
    title: str
    description: str
    sections: list[Section]


def _front_matter(raw: str) -> dict:
    m = _FRONT_MATTER_BODY.match(raw)
    if not m:
        return {}
    return yaml.safe_load(m.group(1)) or {}


def parse_post(path: Path) -> Post:
    raw = Path(path).read_text()
    fm = _front_matter(raw)
    prose = to_prose(raw)

    alloc = AnchorAllocator()
    sections: list[Section] = []
    cursor = 0
    pending: tuple[str | None, str | None] = (None, None)

    for m in _HEADING.finditer(prose):
        body = prose[cursor : m.start()].strip()
        if body or pending[0] is not None:
            sections.append(Section(pending[0], pending[1], body))
        heading = m.group(2).strip()
        pending = (heading, alloc.allocate(heading))
        cursor = m.end()

    tail = prose[cursor:].strip()
    if tail or pending[0] is not None:
        sections.append(Section(pending[0], pending[1], tail))

    # The heading text itself is meaningful prose; prepend it to its section.
    sections = [
        Section(
            s.heading,
            s.anchor,
            f"{s.heading}\n\n{s.text}".strip() if s.heading else s.text,
        )
        for s in sections
    ]

    return Post(
        slug=str(fm.get("slug") or Path(path).stem),
        title=str(fm.get("title", "")),
        description=str(fm.get("description", "")),
        sections=sections,
    )
