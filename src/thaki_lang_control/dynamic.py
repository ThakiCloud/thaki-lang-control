"""Dynamic (experimental) mask-strength variants — pure functions, standard library only.

A mask strength s in [0, 1] is chosen from the generation position, the recent tokens and the
generated text. Applying it to logits lives in `ops.py`.
  s = 0 -> identity (logits untouched), s = 1 -> banned tokens = -inf (the static hard mask),
  0 < s < 1 -> banned tokens get -s * max_penalty.

(a) position schedule   `strength_at(pos, Schedule)`
(b) selective masking   `selective_active(generated_ids, banned, window, threshold)` - turn the mask on
                        only when the share of banned (foreign-script) tokens in the last `window`
                        tokens exceeds `threshold`. Text-based alternative: `script_ratio`.
(c) protected spans     `protected_at_end(text, ProtectRules)` - True inside code fences, inline code,
                        math, quotes, or while a dictionary term is being written -> s = 0 for that step.
combined                `effective_strength(...)`.

Every definition is a function of "what has been generated so far" only (stateless), so the
Transformers and vLLM paths produce the same values.
The effect of these variants on language mixing or preservation has NOT been measured.
"""
from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- (a) schedule


@dataclass(frozen=True)
class Schedule:
    """kind: constant | linear | exp | step.

    constant: s0
    linear:   linear decay s0 -> s_min over `horizon` tokens, then s_min
    exp:      s_min + (s0 - s_min) * 2^(-pos/half_life)
    step:     s0 if pos < step_at else s_min
    Positions before `start` use s0.
    """

    kind: str = "constant"
    s0: float = 1.0
    s_min: float = 0.0
    horizon: int = 512
    half_life: float = 256.0
    step_at: int = 256
    start: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("constant", "linear", "exp", "step"):
            raise ValueError(f"unknown schedule kind {self.kind!r}")
        for v in (self.s0, self.s_min):
            if not (0.0 <= v <= 1.0):
                raise ValueError("strengths must be in [0, 1]")
        if self.horizon <= 0 or self.half_life <= 0 or self.step_at < 0 or self.start < 0:
            raise ValueError("horizon/half_life must be > 0, step_at/start >= 0")


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else 1.0 if x >= 1.0 else x


def strength_at(pos: int, sched: Schedule) -> float:
    """Mask strength at generation position `pos` (0 = first generated token)."""
    if pos < 0:
        raise ValueError("pos must be >= 0")
    p = pos - sched.start
    if sched.kind == "constant" or p < 0:
        return _clamp01(sched.s0)
    if sched.kind == "linear":
        frac = min(1.0, p / sched.horizon)
        return _clamp01(sched.s0 + (sched.s_min - sched.s0) * frac)
    if sched.kind == "exp":
        return _clamp01(sched.s_min + (sched.s0 - sched.s_min) * math.pow(2.0, -p / sched.half_life))
    return _clamp01(sched.s0 if p < sched.step_at else sched.s_min)


# --------------------------------------------------------------------------- (b) selective


def foreign_ratio(recent_ids: Sequence[int], banned: Collection[int]) -> float:
    """Share of `recent_ids` that are in the banned set. Empty input -> 0."""
    if not recent_ids:
        return 0.0
    return sum(1 for t in recent_ids if t in banned) / len(recent_ids)


def selective_active(generated_ids: Sequence[int], banned: Collection[int],
                     window: int = 16, threshold: float = 0.0) -> bool:
    """True (mask on) if the banned-token share of the last `window` generated tokens > threshold.

    Once on, no further banned tokens are produced, so the mask switches off again when the last
    foreign token leaves the window (the window is the hold length). By design the first foreign
    token passes through; that cost has not been evaluated.
    """
    if window <= 0:
        raise ValueError("window must be > 0")
    if not (0.0 <= threshold < 1.0):
        raise ValueError("threshold must be in [0, 1)")
    tail = generated_ids[-window:]
    return foreign_ratio(tail, banned) > threshold


# Text-based detection (alternative). It cannot tell Simplified from Traditional Chinese.
FOREIGN_SCRIPTS: dict[str, frozenset[str]] = {
    "ko": frozenset({"han", "kana"}),
    "ja": frozenset({"hangul"}),
    "zh-Hant": frozenset({"hangul", "kana"}),
    "zh-TW": frozenset({"hangul", "kana"}),
}


def char_script(ch: str) -> str | None:
    """Coarse script class (hangul/kana/han/latin/other); None for non-letters."""
    o = ord(ch)
    if 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F or 0xA960 <= o <= 0xA97F \
            or 0xD7B0 <= o <= 0xD7FF:
        return "hangul"
    if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9D:
        return "kana"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x3134F or 0xF900 <= o <= 0xFAFF:
        return "han"
    if not unicodedata.category(ch).startswith("L"):
        return None
    if o < 0x250 or 0x1E00 <= o <= 0x1EFF or 0xFF21 <= o <= 0xFF5A:
        return "latin"
    return "other"


def script_ratio(text: str, foreign: Collection[str], last_chars: int | None = None) -> float:
    """Share of letters in `text` (or its last `last_chars` chars) whose script is in `foreign`."""
    if last_chars is not None:
        text = text[-last_chars:]
    n = k = 0
    for ch in text:
        s = char_script(ch)
        if s is None:
            continue
        n += 1
        k += s in foreign
    return k / n if n else 0.0


# --------------------------------------------------------------------------- (c) protected spans

DEFAULT_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (("“", "”"), ("「", "」"), ("『", "』"), ("《", "》"), ("〈", "〉"))


@dataclass(frozen=True)
class ProtectRules:
    code_fence: bool = True          # between lines starting with ``` or ~~~
    inline_code: bool = True         # `...` outside fences
    math: bool = True                # $$...$$, \( \), \[ \]
    math_single_dollar: bool = False  # $...$ - off by default (clashes with currency)
    quotes: bool = True              # inside paired quotes
    ascii_double_quote: bool = True  # odd number of ASCII double quotes
    quote_pairs: tuple[tuple[str, str], ...] = DEFAULT_QUOTE_PAIRS
    terms: tuple[str, ...] = field(default_factory=tuple)  # proper-noun dictionary
    min_term_prefix: int = 1         # protect once this many chars of a term are written


def _scan_code_and_math(text: str, r: ProtectRules) -> tuple[bool, bool, bool, str]:
    """Return (in_fence, in_inline_code, in_math, text_outside_code_math)."""
    in_fence = in_inline = False
    math_close: str | None = None
    outside: list[str] = []
    i, n = 0, len(text)
    at_line_start = True
    while i < n:
        if r.code_fence and at_line_start and not in_inline and math_close is None:
            j = i
            while j < n and text[j] in " \t":
                j += 1
            if text.startswith("```", j) or text.startswith("~~~", j):
                in_fence = not in_fence
                k = text.find("\n", j)
                i = n if k < 0 else k + 1
                at_line_start = True
                continue
        ch = text[i]
        if in_fence:
            at_line_start = ch == "\n"
            i += 1
            continue
        if math_close is not None:
            if text.startswith(math_close, i):
                i += len(math_close)
                math_close = None
            else:
                i += 1
            at_line_start = ch == "\n"
            continue
        if r.inline_code and ch == "`":
            in_inline = not in_inline
            i += 1
            at_line_start = False
            continue
        if in_inline:
            at_line_start = ch == "\n"
            i += 1
            continue
        if r.math:
            opened = None
            for o, c in (("$$", "$$"), ("\\(", "\\)"), ("\\[", "\\]")):
                if text.startswith(o, i):
                    opened = (o, c)
                    break
            if opened is None and r.math_single_dollar and ch == "$":
                opened = ("$", "$")
            if opened is not None:
                math_close = opened[1]
                i += len(opened[0])
                at_line_start = False
                continue
        outside.append(ch)
        at_line_start = ch == "\n"
        i += 1
    return in_fence, in_inline, math_close is not None, "".join(outside)


def _in_quotes(text: str, r: ProtectRules) -> bool:
    depth = {o: 0 for o, _ in r.quote_pairs}
    closers = {c: o for o, c in r.quote_pairs}
    dq = 0
    for ch in text:
        if ch in depth:
            depth[ch] += 1
        elif ch in closers:
            o = closers[ch]
            depth[o] = max(0, depth[o] - 1)
        elif r.ascii_double_quote and ch == '"':
            dq ^= 1
    return any(depth.values()) or bool(dq)


def _mid_term(text: str, terms: Iterable[str], min_prefix: int) -> bool:
    """True if `text` ends with an unfinished prefix of a dictionary term."""
    for t in terms:
        for k in range(min(len(t) - 1, len(text)), max(min_prefix, 1) - 1, -1):
            if text.endswith(t[:k]):
                return True
    return False


def protected_at_end(text: str, rules: ProtectRules) -> bool:
    """True if the end of the generated `text` is inside a protected span (next token unmasked)."""
    in_fence, in_inline, in_math, outside = _scan_code_and_math(text, rules)
    if in_fence or in_inline or in_math:
        return True
    if rules.quotes and _in_quotes(outside, rules):
        return True
    return bool(rules.terms) and _mid_term(text, rules.terms, rules.min_term_prefix)


# --------------------------------------------------------------------------- combined


@dataclass(frozen=True)
class DynamicConfig:
    """mode: static (hard mask) | schedule (a) | selective (b). `protect` (c) can be combined with any mode."""

    mode: str = "static"
    schedule: Schedule = Schedule()
    window: int = 16
    threshold: float = 0.0
    protect: ProtectRules | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("static", "schedule", "selective"):
            raise ValueError(f"unknown mode {self.mode!r}")


def effective_strength(pos: int, cfg: DynamicConfig, generated_ids: Sequence[int] = (),
                       banned: Collection[int] = frozenset(),
                       text: str | None = None,
                       decode: Callable[[Sequence[int]], str] | None = None) -> float:
    """Strength for the next token of one sequence.

    0 inside a protected span (c). Otherwise by mode: static=1, schedule=strength_at(pos),
    selective=1 when triggered else 0. Protection needs `text` (built with `decode` if absent).
    """
    if cfg.protect is not None:
        if text is None:
            if decode is None:
                raise ValueError("protect rules need text or decode")
            text = decode(list(generated_ids))
        if protected_at_end(text, cfg.protect):
            return 0.0
    if cfg.mode == "static":
        return 1.0
    if cfg.mode == "schedule":
        return strength_at(pos, cfg.schedule)
    return 1.0 if selective_active(generated_ids, banned, cfg.window, cfg.threshold) else 0.0
