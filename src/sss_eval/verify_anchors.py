"""Assert that every anchor we indexed exists in the rendered HTML.

We index heading anchors today and ignore them at query time, so that turning on
section-level deep links later is a UI change with no re-embedding. Data that
nothing reads rots quietly; this makes it fail loudly instead.
"""

import argparse
import json
import re
import sys
from pathlib import Path

# Hugo runs with minifyOutput: true, which strips attribute quotes. Handle all
# three forms: id="x", id='x', and bare id=x.
_ID = re.compile(r"""\bid=(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""")


def extract_ids(html: str) -> set[str]:
    return {match for groups in _ID.findall(html) for match in groups if match}


def missing_anchors(
    chunks: list[dict], rendered: dict[str, set[str]]
) -> list[tuple[str, str]]:
    """Return (post, anchor) pairs that were indexed but do not exist in the HTML."""
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for chunk in chunks:
        anchor = chunk.get("anchor")
        if anchor is None:
            continue
        key = (chunk["post"], anchor)
        if key in seen:
            continue
        seen.add(key)
        if anchor not in rendered.get(chunk["post"], set()):
            out.append(key)
    return out


def run(*, search_dir: Path, public: Path) -> None:
    """Raise SystemExit if any indexed anchor is absent from the rendered HTML."""
    manifest_path = search_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"no manifest.json in {search_dir} -- run `sss_eval.build` first"
        )
    manifest = json.loads(manifest_path.read_text())
    chunks = json.loads((search_dir / manifest["files"]["chunks"]).read_text())

    rendered: dict[str, set[str]] = {}
    for post in {c["post"] for c in chunks}:
        page = public / post / "index.html"
        rendered[post] = extract_ids(page.read_text()) if page.exists() else set()

    bad = missing_anchors(chunks, rendered)
    if bad:
        for post, anchor in bad:
            print(f"MISSING  /{post}/#{anchor}", file=sys.stderr)
        raise SystemExit(f"{len(bad)} indexed anchor(s) do not exist in rendered HTML")
    print(f"OK: every indexed anchor exists in {public}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Verify indexed anchors against rendered HTML."
    )
    ap.add_argument("--search-dir", type=Path, required=True)
    ap.add_argument("--public", type=Path, required=True)
    a = ap.parse_args()
    run(search_dir=a.search_dir, public=a.public)


if __name__ == "__main__":
    main()
