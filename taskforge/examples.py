"""Hand-written task bank used by FakeLLM (offline mode) and the unit tests.

Four good tasks, plus two deliberately broken ones that validation must catch:
- is_palindrome: tests have no negative cases -> `return True` passes (weak tests)
- roman_to_int: golden solution ignores subtractive notation (golden fails)
Both carry a `repaired` version so the repair loop can be demonstrated.
"""

PARSE_DURATION = {
    "family": "string-parsing",
    "entry_point": "parse_duration",
    "p_solve": 0.2,
    "prompt": """Implement `parse_duration(s: str) -> int` that converts a compact duration string into total seconds.

Format rules:
- One or more components. Each component is a non-negative integer written with ASCII digits 0-9 (leading zeros allowed, no sign) immediately followed by a unit.
- Units: `d` = 86400, `h` = 3600, `m` = 60, `s` = 1.
- Units must appear in strictly descending order (d, h, m, s) and each at most once.
- No whitespace or any other character is allowed anywhere.

Raise `ValueError` for: the empty string, an unknown unit, a number without a unit, a unit without a number, a repeated or out-of-order unit, a sign, or whitespace.""",
    "starter_code": '''def parse_duration(s: str) -> int:
    """Convert a duration like '1h30m' to seconds."""
    raise NotImplementedError''',
    "golden_solution": '''import re

_UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_ORDER = "dhms"


def parse_duration(s: str) -> int:
    if not s:
        raise ValueError("empty duration")
    parts = re.findall(r"([0-9]+)([a-z])", s)
    if "".join(num + unit for num, unit in parts) != s:
        raise ValueError(f"bad format: {s!r}")
    total, last = 0, -1
    for num, unit in parts:
        if unit not in _UNITS:
            raise ValueError(f"unknown unit {unit!r}")
        idx = _ORDER.index(unit)
        if idx <= last:
            raise ValueError("units repeated or out of order")
        last = idx
        total += int(num) * _UNITS[unit]
    return total''',
    "tests": '''from solution import parse_duration


def _raises(*args):
    try:
        parse_duration(*args)
    except ValueError:
        return True
    return False


def test_basic():
    assert parse_duration("1h30m") == 5400


def test_all_units():
    assert parse_duration("2d3h4m5s") == 2 * 86400 + 3 * 3600 + 4 * 60 + 5


def test_seconds_only():
    assert parse_duration("45s") == 45


def test_leading_zeros():
    assert parse_duration("01m") == 60


def test_zero():
    assert parse_duration("0s") == 0


def test_large_number():
    assert parse_duration("100000s") == 100000


def test_empty():
    assert _raises("")


def test_out_of_order():
    assert _raises("30m1h")


def test_repeated_unit():
    assert _raises("1h1h")


def test_number_without_unit():
    assert _raises("10")


def test_unit_without_number():
    assert _raises("h")


def test_unknown_unit():
    assert _raises("5w")


def test_whitespace():
    assert _raises("1h 30m")


def test_sign():
    assert _raises("-5s")''',
}

COMPARE_VERSIONS = {
    "family": "algorithms",
    "entry_point": "compare_versions",
    "p_solve": 0.0,
    "prompt": """Implement `compare_versions(a: str, b: str) -> int` returning -1, 0 or 1 according to Semantic Versioning 2.0.0 precedence.

- A version is `MAJOR.MINOR.PATCH`, optionally followed by `-PRERELEASE`, optionally followed by `+BUILD`.
- Build metadata is ignored for precedence.
- MAJOR, MINOR and PATCH compare numerically.
- A version with a pre-release has LOWER precedence than the same version without one.
- Pre-release identifiers are dot-separated and compared left to right: identifiers consisting only of digits compare numerically; others compare lexically in ASCII order; numeric identifiers always have lower precedence than non-numeric ones; if all shared identifiers are equal, the version with more identifiers has higher precedence.
- Pre-release identifiers may contain hyphens.

You may assume all inputs are valid SemVer strings.""",
    "starter_code": '''def compare_versions(a: str, b: str) -> int:
    """Return -1 if a < b, 0 if equal, 1 if a > b (SemVer 2.0.0)."""
    raise NotImplementedError''',
    "golden_solution": '''def _parse(v):
    v = v.split("+", 1)[0]
    core, _, pre = v.partition("-")
    return tuple(int(x) for x in core.split(".")), (pre.split(".") if pre else [])


def compare_versions(a: str, b: str) -> int:
    (na, pa), (nb, pb) = _parse(a), _parse(b)
    if na != nb:
        return -1 if na < nb else 1
    if not pa and not pb:
        return 0
    if not pa:
        return 1
    if not pb:
        return -1
    for x, y in zip(pa, pb):
        if x == y:
            continue
        xd, yd = x.isdigit(), y.isdigit()
        if xd and yd:
            return -1 if int(x) < int(y) else 1
        if xd:
            return -1
        if yd:
            return 1
        return -1 if x < y else 1
    if len(pa) == len(pb):
        return 0
    return -1 if len(pa) < len(pb) else 1''',
    "tests": '''from solution import compare_versions as cmp


def test_equal():
    assert cmp("1.2.3", "1.2.3") == 0


def test_numeric_not_lexical():
    assert cmp("1.10.0", "1.9.0") == 1


def test_major():
    assert cmp("2.0.0", "10.0.0") == -1


def test_prerelease_is_lower():
    assert cmp("1.0.0-alpha", "1.0.0") == -1


def test_release_is_higher():
    assert cmp("1.0.0", "1.0.0-rc.1") == 1


def test_numeric_identifiers():
    assert cmp("1.0.0-alpha.2", "1.0.0-alpha.10") == -1


def test_numeric_below_alphanumeric():
    assert cmp("1.0.0-1", "1.0.0-alpha") == -1


def test_more_identifiers_wins():
    assert cmp("1.0.0-alpha", "1.0.0-alpha.1") == -1


def test_build_ignored():
    assert cmp("1.0.0+build.5", "1.0.0+build.9") == 0


def test_build_ignored_with_prerelease():
    assert cmp("1.0.0-beta+exp.sha", "1.0.0-beta") == 0


def test_hyphen_in_prerelease():
    assert cmp("1.0.0-x-y", "1.0.0-x-z") == -1


def test_spec_chain():
    chain = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
             "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
    for lo, hi in zip(chain, chain[1:]):
        assert cmp(lo, hi) == -1 and cmp(hi, lo) == 1''',
}

LRU_TRACE = {
    "family": "data-structures",
    "entry_point": "lru_trace",
    "p_solve": 0.9,
    "prompt": """Implement `lru_trace(capacity: int, ops: list[tuple]) -> list` that simulates an LRU cache.

- Each op is either `("get", key)` or `("put", key, value)`.
- `get`: if the key is present, append its value to the output and mark the key most recently used; otherwise append `None`.
- `put`: insert or update the key. An update also marks the key most recently used. If inserting a NEW key would exceed capacity, first evict the least recently used key. `put` appends nothing.
- Values may be any object, including `None` and `0`.
- With capacity 0 nothing is ever stored.
- Raise `ValueError` if capacity is negative or an op name is unknown.""",
    "starter_code": '''def lru_trace(capacity: int, ops: list) -> list:
    """Simulate an LRU cache and return the results of every get."""
    raise NotImplementedError''',
    "golden_solution": '''from collections import OrderedDict


def lru_trace(capacity: int, ops: list) -> list:
    if capacity < 0:
        raise ValueError("negative capacity")
    cache, out = OrderedDict(), []
    for op in ops:
        if op[0] == "get":
            key = op[1]
            if key in cache:
                cache.move_to_end(key)
                out.append(cache[key])
            else:
                out.append(None)
        elif op[0] == "put":
            _, key, value = op
            if capacity == 0:
                continue
            if key in cache:
                cache.move_to_end(key)
            elif len(cache) >= capacity:
                cache.popitem(last=False)
            cache[key] = value
        else:
            raise ValueError(f"unknown op {op[0]!r}")
    return out''',
    "tests": '''from solution import lru_trace


def test_basic_eviction():
    ops = [("put", 1, "a"), ("put", 2, "b"), ("get", 1), ("put", 3, "c"),
           ("get", 2), ("get", 3), ("get", 1)]
    assert lru_trace(2, ops) == ["a", None, "c", "a"]


def test_update_refreshes_recency():
    ops = [("put", 1, "a"), ("put", 2, "b"), ("put", 1, "A"), ("put", 3, "c"),
           ("get", 2), ("get", 1)]
    assert lru_trace(2, ops) == [None, "A"]


def test_get_refreshes_recency():
    ops = [("put", "x", 1), ("put", "y", 2), ("get", "x"), ("put", "z", 3),
           ("get", "y"), ("get", "x")]
    assert lru_trace(2, ops) == [1, None, 1]


def test_zero_capacity():
    assert lru_trace(0, [("put", 1, 1), ("get", 1)]) == [None]


def test_negative_capacity():
    try:
        lru_trace(-1, [])
    except ValueError:
        return
    assert False, "expected ValueError"


def test_unknown_op():
    try:
        lru_trace(1, [("delete", 1)])
    except ValueError:
        return
    assert False, "expected ValueError"


def test_empty_ops():
    assert lru_trace(3, []) == []


def test_falsy_values_are_stored():
    assert lru_trace(1, [("put", "k", None), ("put", "k", 0), ("get", "k")]) == [0]


def test_miss_does_not_insert():
    assert lru_trace(1, [("get", "a"), ("put", "b", 2), ("get", "b")]) == [None, 2]''',
}

LRU_TRACE["hardened"] = {
    "family": "data-structures",
    "entry_point": "lru_trace_ttl",
    "p_solve": 0.25,
    "prompt": """Implement `lru_trace_ttl(capacity: int, ops: list[tuple]) -> list` that simulates an LRU cache whose entries can expire.

Time starts at 0. Ops:
- `("tick", n)`: advance time by `n` (an integer >= 0; raise `ValueError` if negative).
- `("put", key, value, ttl)`: `ttl` is `None` (never expires) or a positive integer (raise `ValueError` if `ttl <= 0`). The entry expires at `put_time + ttl` and is expired whenever `now >= put_time + ttl`.
- `("get", key)`: append the value if the key is present and not expired (and mark it most recently used), otherwise append `None`.

Rules:
- Before every `get` and `put`, all expired entries are removed. Removed entries do not count toward capacity and are NOT considered for LRU eviction.
- `put` on an existing key replaces its value AND its expiry, and marks it most recently used.
- If inserting a NEW key would exceed capacity (after removing expired entries), evict the least recently used key first.
- With capacity 0 nothing is ever stored. `put` and `tick` append nothing.
- Raise `ValueError` if capacity is negative or an op name is unknown.""",
    "starter_code": '''def lru_trace_ttl(capacity: int, ops: list) -> list:
    """Simulate an LRU cache with per-entry TTL and return every get result."""
    raise NotImplementedError''',
    "golden_solution": '''from collections import OrderedDict


def lru_trace_ttl(capacity: int, ops: list) -> list:
    if capacity < 0:
        raise ValueError("negative capacity")
    now = 0
    cache = OrderedDict()  # key -> (value, expires_at | None)
    out = []

    def purge():
        for key in [k for k, (_, exp) in cache.items() if exp is not None and now >= exp]:
            del cache[key]

    for op in ops:
        name = op[0]
        if name == "tick":
            if op[1] < 0:
                raise ValueError("negative tick")
            now += op[1]
        elif name == "get":
            purge()
            key = op[1]
            if key in cache:
                cache.move_to_end(key)
                out.append(cache[key][0])
            else:
                out.append(None)
        elif name == "put":
            _, key, value, ttl = op
            if ttl is not None and ttl <= 0:
                raise ValueError("ttl must be positive")
            purge()
            if capacity == 0:
                continue
            if key in cache:
                cache.move_to_end(key)
            elif len(cache) >= capacity:
                cache.popitem(last=False)
            cache[key] = (value, None if ttl is None else now + ttl)
        else:
            raise ValueError(f"unknown op {name!r}")
    return out''',
    "tests": '''from solution import lru_trace_ttl as run


def _raises(*args):
    try:
        run(*args)
    except ValueError:
        return True
    return False


def test_plain_lru_without_ttl():
    ops = [("put", 1, "a", None), ("put", 2, "b", None), ("get", 1), ("put", 3, "c", None),
           ("get", 2), ("get", 1)]
    assert run(2, ops) == ["a", None, "a"]


def test_expires_at_exact_boundary():
    ops = [("put", "k", 1, 5), ("tick", 4), ("get", "k"), ("tick", 1), ("get", "k")]
    assert run(2, ops) == [1, None]


def test_expired_entry_frees_capacity_instead_of_evicting_lru():
    ops = [("put", "b", "B", 1), ("put", "a", "A", None), ("get", "b"),
           ("tick", 1), ("put", "c", "C", None), ("get", "a"), ("get", "c")]
    assert run(2, ops) == ["B", "A", "C"]


def test_update_resets_expiry():
    ops = [("put", "k", 1, 2), ("tick", 1), ("put", "k", 2, 2), ("tick", 1), ("get", "k")]
    assert run(1, ops) == [2]


def test_update_to_none_ttl_never_expires():
    ops = [("put", "k", 1, 1), ("put", "k", 2, None), ("tick", 100), ("get", "k")]
    assert run(1, ops) == [2]


def test_get_on_expired_does_not_refresh():
    ops = [("put", "x", 1, 2), ("put", "y", 2, None), ("tick", 2), ("get", "x"),
           ("put", "z", 3, None), ("get", "y")]
    assert run(2, ops) == [None, 2]


def test_zero_tick_is_allowed():
    assert run(1, [("put", "k", 1, 1), ("tick", 0), ("get", "k")]) == [1]


def test_zero_capacity():
    assert run(0, [("put", 1, 1, None), ("get", 1)]) == [None]


def test_negative_tick():
    assert _raises(1, [("tick", -1)])


def test_non_positive_ttl():
    assert _raises(1, [("put", "k", 1, 0)])


def test_negative_capacity():
    assert _raises(-1, [])


def test_unknown_op():
    assert _raises(1, [("delete", 1)])''',
}

WRAP_TEXT = {
    "family": "string-parsing",
    "entry_point": "wrap_text",
    "p_solve": 0.5,
    "prompt": """Implement `wrap_text(text: str, width: int) -> list[str]`.

- Split `text` into words on runs of whitespace; leading and trailing whitespace is ignored.
- A word longer than `width` is first split into chunks of exactly `width` characters (the last chunk may be shorter). Chunks are then treated exactly like separate words.
- Greedily pack words into lines, joined by single spaces, so that no line is longer than `width`.
- Return `[]` if there are no words.
- Raise `ValueError` if `width < 1`.""",
    "starter_code": '''def wrap_text(text: str, width: int) -> list[str]:
    """Greedy word wrap."""
    raise NotImplementedError''',
    "golden_solution": '''def wrap_text(text: str, width: int) -> list[str]:
    if width < 1:
        raise ValueError("width must be >= 1")
    pieces = []
    for word in text.split():
        pieces.extend(word[i:i + width] for i in range(0, len(word), width))
    lines, current = [], ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= width:
            current += " " + piece
        else:
            lines.append(current)
            current = piece
    if current:
        lines.append(current)
    return lines''',
    "tests": '''from solution import wrap_text


def test_basic():
    assert wrap_text("the quick brown fox", 10) == ["the quick", "brown fox"]


def test_exact_fit():
    assert wrap_text("aaa bbb", 7) == ["aaa bbb"]


def test_one_over():
    assert wrap_text("aaa bbbb", 7) == ["aaa", "bbbb"]


def test_whitespace_runs():
    assert wrap_text("  a \\n\\t b  ", 5) == ["a b"]


def test_no_words():
    assert wrap_text("   ", 3) == []


def test_long_word():
    assert wrap_text("abcdefghij", 4) == ["abcd", "efgh", "ij"]


def test_chunk_tail_packs_with_next_word():
    assert wrap_text("abcdefg hi", 5) == ["abcde", "fg hi"]


def test_width_one():
    assert wrap_text("ab c", 1) == ["a", "b", "c"]


def test_bad_width():
    try:
        wrap_text("a", 0)
    except ValueError:
        return
    assert False, "expected ValueError"''',
}

# --- deliberately broken tasks ------------------------------------------------

IS_PALINDROME = {
    "family": "string-parsing",
    "entry_point": "is_palindrome",
    "p_solve": 0.95,
    "prompt": """Implement `is_palindrome(s: str) -> bool`: return True if `s` reads the same forwards and backwards when only alphanumeric characters are considered, ignoring case. The empty string is a palindrome.""",
    "starter_code": '''def is_palindrome(s: str) -> bool:
    raise NotImplementedError''',
    "golden_solution": '''def is_palindrome(s: str) -> bool:
    chars = [c.lower() for c in s if c.isalnum()]
    return chars == chars[::-1]''',
    # WEAK: only positive cases, so `return True` passes everything.
    "tests": '''from solution import is_palindrome


def test_simple():
    assert is_palindrome("racecar")


def test_phrase():
    assert is_palindrome("A man, a plan, a canal: Panama")


def test_single_char():
    assert is_palindrome("x")


def test_mixed_case():
    assert is_palindrome("Abba")


def test_digits():
    assert is_palindrome("12321")''',
    "repaired": {
        "tests": '''from solution import is_palindrome


def test_simple():
    assert is_palindrome("racecar") is True


def test_phrase():
    assert is_palindrome("A man, a plan, a canal: Panama") is True


def test_not_palindrome():
    assert is_palindrome("hello") is False


def test_punctuation_only_differs():
    assert is_palindrome("ab@a") is True


def test_near_miss():
    assert is_palindrome("abca") is False


def test_empty():
    assert is_palindrome("") is True''',
    },
}

ROMAN_TO_INT = {
    "family": "algorithms",
    "entry_point": "roman_to_int",
    "p_solve": 0.7,
    "prompt": """Implement `roman_to_int(s: str) -> int` converting a valid Roman numeral (1 to 3999) to an integer, including subtractive forms such as IV, IX, XL, XC, CD and CM.""",
    "starter_code": '''def roman_to_int(s: str) -> int:
    raise NotImplementedError''',
    # BROKEN: ignores subtractive notation, so the golden solution fails its own tests.
    "golden_solution": '''VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def roman_to_int(s: str) -> int:
    return sum(VALUES[c] for c in s)''',
    "tests": '''from solution import roman_to_int


def test_simple():
    assert roman_to_int("III") == 3


def test_subtractive_four():
    assert roman_to_int("IV") == 4


def test_subtractive_nine():
    assert roman_to_int("IX") == 9


def test_mixed():
    assert roman_to_int("MCMXCIV") == 1994


def test_max():
    assert roman_to_int("MMMCMXCIX") == 3999''',
    "repaired": {
        "golden_solution": '''VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def roman_to_int(s: str) -> int:
    total = 0
    for i, c in enumerate(s):
        v = VALUES[c]
        if i + 1 < len(s) and VALUES[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total''',
    },
}

BANK = [PARSE_DURATION, COMPARE_VERSIONS, LRU_TRACE, WRAP_TEXT, IS_PALINDROME, ROMAN_TO_INT]
GOOD = [PARSE_DURATION, COMPARE_VERSIONS, LRU_TRACE, WRAP_TEXT]
