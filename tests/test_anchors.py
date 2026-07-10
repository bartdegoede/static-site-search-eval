from sss_eval.anchors import AnchorAllocator, github_anchor


def test_lowercases_and_hyphenates_spaces():
    assert github_anchor("Generating the Index") == "generating-the-index"


def test_drops_punctuation_but_keeps_hyphens_and_underscores():
    assert github_anchor("What's a bloom filter?") == "whats-a-bloom-filter"
    assert github_anchor("free_ssl and re-use") == "free_ssl-and-re-use"


def test_keeps_digits_and_unicode_letters():
    assert github_anchor("Part 2: cafés") == "part-2-cafés"


def test_collapses_nothing_and_preserves_internal_double_spaces_as_double_hyphens():
    assert github_anchor("a  b") == "a--b"


def test_allocator_disambiguates_repeats_with_numeric_suffixes():
    alloc = AnchorAllocator()
    assert alloc.allocate("Setup") == "setup"
    assert alloc.allocate("Setup") == "setup-1"
    assert alloc.allocate("Setup") == "setup-2"
    assert alloc.allocate("Other") == "other"
