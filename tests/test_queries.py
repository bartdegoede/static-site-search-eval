from pathlib import Path

import yaml

from sss_eval.corpus import load_corpus

FAMILIES = {"exact", "conceptual", "navigational"}

EXAMPLE = Path(__file__).parent.parent / "examples" / "degoe-de"
EXAMPLE_CORPUS = EXAMPLE / "corpus"


def _queries():
    return yaml.safe_load((EXAMPLE / "queries.yaml").read_text())


def _slugs():
    return {p.slug for p in load_corpus(EXAMPLE_CORPUS)}


def test_there_are_thirty_queries_ten_per_family():
    qs = _queries()
    assert len(qs) == 30
    for family in FAMILIES:
        assert sum(q["family"] == family for q in qs) == 10, family


def test_every_relevant_slug_names_a_real_post():
    slugs = _slugs()
    for q in _queries():
        assert q["relevant"], q["query"]
        for slug in q["relevant"]:
            assert slug in slugs, f"{q['query']!r} -> unknown slug {slug!r}"


def test_queries_are_unique_and_nonempty():
    qs = [q["query"] for q in _queries()]
    assert len(set(qs)) == len(qs)
    assert all(q.strip() for q in qs)


def test_families_are_from_the_known_set():
    assert {q["family"] for q in _queries()} == FAMILIES
