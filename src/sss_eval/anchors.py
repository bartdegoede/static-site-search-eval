"""Reproduce Goldmark's GitHub-style auto heading IDs.

Verified against Hugo's rendered output by `sss_eval/verify_anchors.py` (Task 12),
which is the actual source of truth. If Goldmark's algorithm ever drifts, that
verifier fails the build instead of letting us ship dead `#fragment` links.
"""


def github_anchor(heading: str) -> str:
    """Slugify one heading. Does not handle duplicates -- see AnchorAllocator."""
    out: list[str] = []
    for ch in heading.strip():
        if ch.isalnum():
            out.append(ch.lower())
        elif ch in "-_":
            out.append(ch)
        elif ch == " ":
            out.append("-")
        # everything else is dropped
    return "".join(out)


class AnchorAllocator:
    """Hands out unique anchors within one document, matching Goldmark's
    `-1`, `-2`, ... disambiguation for repeated headings."""

    def __init__(self) -> None:
        self._seen: dict[str, int] = {}

    def allocate(self, heading: str) -> str:
        base = github_anchor(heading)
        n = self._seen.get(base, 0)
        self._seen[base] = n + 1
        return base if n == 0 else f"{base}-{n}"
