import math

import pytest

from thaki_lang_control.dynamic import (
    DynamicConfig,
    ProtectRules,
    Schedule,
    char_script,
    effective_strength,
    foreign_ratio,
    protected_at_end,
    script_ratio,
    selective_active,
    strength_at,
)


# ---------------- (a) schedules
def test_constant_and_bounds():
    s = Schedule("constant", s0=0.7)
    assert all(strength_at(p, s) == 0.7 for p in (0, 10, 10_000))
    with pytest.raises(ValueError):
        strength_at(-1, s)
    with pytest.raises(ValueError):
        Schedule("constant", s0=1.5)
    with pytest.raises(ValueError):
        Schedule("bogus")


def test_linear():
    s = Schedule("linear", s0=1.0, s_min=0.2, horizon=100)
    assert strength_at(0, s) == 1.0
    assert math.isclose(strength_at(50, s), 0.6)
    assert math.isclose(strength_at(100, s), 0.2) and math.isclose(strength_at(5000, s), 0.2)


def test_exp_half_life_and_monotone():
    s = Schedule("exp", s0=1.0, s_min=0.0, half_life=64)
    assert math.isclose(strength_at(64, s), 0.5)
    vals = [strength_at(p, s) for p in range(0, 1000, 7)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_step_and_start():
    s = Schedule("step", s0=1.0, s_min=0.0, step_at=10, start=5)
    assert strength_at(0, s) == 1.0 and strength_at(14, s) == 1.0 and strength_at(15, s) == 0.0


# ---------------- (b) selective
def test_selective():
    banned = {100, 101}
    assert foreign_ratio([], banned) == 0.0
    assert not selective_active([1, 2, 3], banned)
    assert selective_active([1, 2, 100], banned, window=4)
    # switches off once the foreign token leaves the window
    assert not selective_active([100] + [1] * 4, banned, window=4)
    assert not selective_active([1, 100, 2, 3], banned, window=4, threshold=0.25)
    assert selective_active([1, 100, 101, 3], banned, window=4, threshold=0.25)
    with pytest.raises(ValueError):
        selective_active([1], banned, window=0)


def test_script_ratio():
    assert char_script("한") == "hangul" and char_script("カ") == "kana" and char_script("漢") == "han"
    assert char_script("a") == "latin" and char_script("1") is None
    assert script_ratio("한국어 文章", {"han"}) == pytest.approx(2 / 5)
    assert script_ratio("", {"han"}) == 0.0
    assert script_ratio("漢漢한한한", {"han"}, last_chars=3) == 0.0


# ---------------- (c) protected spans
R = ProtectRules()


@pytest.mark.parametrize("text,expected", [
    ("일반 문장", False),
    ("코드:\n```python\nx = 1", True),
    ("코드:\n```python\nx = 1\n```\n끝", False),
    ("인라인 `foo", True),
    ("인라인 `foo` 끝", False),
    ("수식 $$a+b", True),
    ("수식 $$a+b$$ 끝", False),
    ("수식 \\(x", True),
    ("가격 $5 정도", False),          # single-dollar math is off by default
    ("그는 「東京", True),
    ("그는 「東京」에", False),
    ('He said "hello', True),
    ('He said "hello" ok', False),
    ("“quoted", True),
    ("`코드 안 「괄호` 밖", False),     # quotes inside code are not counted
])
def test_protected(text, expected):
    assert protected_at_end(text, R) is expected


def test_single_dollar_opt_in():
    r = ProtectRules(math_single_dollar=True)
    assert protected_at_end("값 $x+", r)
    assert not protected_at_end("값 $x$ 끝", r)


def test_terms():
    r = ProtectRules(terms=("東京タワー",), min_term_prefix=2)
    assert protected_at_end("내일 東京タ", r)
    assert not protected_at_end("내일 東", r)          # 1-char prefix < min_term_prefix 2
    assert not protected_at_end("내일 東京タワー", r)  # released once the term is complete


# ---------------- combined
def test_effective_strength():
    banned = {9}
    assert effective_strength(0, DynamicConfig("static")) == 1.0
    cfg = DynamicConfig("schedule", schedule=Schedule("linear", 1.0, 0.0, horizon=10))
    assert effective_strength(5, cfg) == pytest.approx(0.5)
    sel = DynamicConfig("selective", window=3)
    assert effective_strength(0, sel, [1, 9], banned) == 1.0
    assert effective_strength(0, sel, [9, 1, 1, 1], banned) == 0.0
    prot = DynamicConfig("static", protect=ProtectRules())
    assert effective_strength(0, prot, text="```\ncode") == 0.0
    assert effective_strength(0, prot, text="plain") == 1.0
    with pytest.raises(ValueError):
        effective_strength(0, prot, [1])
    assert effective_strength(0, prot, [1], decode=lambda ids: "`x") == 0.0
