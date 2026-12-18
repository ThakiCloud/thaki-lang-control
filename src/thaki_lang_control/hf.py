"""Transformers `LogitsProcessor`.

Example:
    from thaki_lang_control import load_masks_dir
    from thaki_lang_control.hf import LangControlLogitsProcessor
    from thaki_lang_control.dynamic import DynamicConfig, Schedule
    masks = load_masks_dir(MASK_DIR, ["ja"])
    proc = LangControlLogitsProcessor(
        banned=masks["ja"].banned, vocab_size=model.config.vocab_size,
        prompt_len=inputs["input_ids"].shape[1],
        config=DynamicConfig(mode="static"), never_ban=[tok.eos_token_id])
    model.generate(**inputs, logits_processor=LogitsProcessorList([proc]))

If rows of the batch use different locales, pass `banned_per_row` (one id list per row) instead of
`banned`. Protected spans need the generated text, so pass `decode` (e.g. `lambda ids: tok.decode(ids)`).
`vocab_size` is the logits width (`model.config.vocab_size`), not `len(tokenizer)`.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

from .dynamic import DynamicConfig, effective_strength
from .masks import validate_banned
from .ops import DEFAULT_MAX_PENALTY, apply_mask_tensor, banned_bool

try:  # use the transformers base class when available (isinstance checks pass)
    from transformers import LogitsProcessor as _Base
except Exception:  # noqa: BLE001 - optional dependency
    _Base = object


class LangControlLogitsProcessor(_Base):
    def __init__(self, *, vocab_size: int, prompt_len: int,
                 banned: Sequence[int] | None = None,
                 banned_per_row: Sequence[Sequence[int]] | None = None,
                 config: DynamicConfig = DynamicConfig(),
                 never_ban: Sequence[int] = (),
                 decode: Callable[[Sequence[int]], str] | None = None,
                 max_penalty: float = DEFAULT_MAX_PENALTY) -> None:
        if (banned is None) == (banned_per_row is None):
            raise ValueError("give exactly one of banned / banned_per_row")
        if config.protect is not None and decode is None:
            raise ValueError("protect rules need decode")
        rows = [banned] if banned is not None else list(banned_per_row)
        self._ids = [validate_banned(r, vocab_size, never_ban) for r in rows]
        self._sets = [frozenset(r) for r in self._ids]
        self._bool = [banned_bool(r, vocab_size) for r in self._ids]
        self.per_row = banned_per_row is not None
        self.vocab_size = vocab_size
        self.prompt_len = prompt_len
        self.config = config
        self.decode = decode
        self.max_penalty = max_penalty
        self.last_strengths: list[float] = []  # diagnostics

    def _row(self, i: int) -> int:
        return i if self.per_row else 0

    def __call__(self, input_ids, scores):
        import torch  # noqa: PLC0415

        B, T = input_ids.shape
        if scores.shape[-1] != self.vocab_size:
            raise ValueError(f"scores width {scores.shape[-1]} != vocab_size {self.vocab_size}")
        if self.per_row and B != len(self._ids):
            raise ValueError(f"batch {B} != banned_per_row {len(self._ids)}")
        pos = T - self.prompt_len
        if pos < 0:
            raise ValueError("input shorter than prompt_len")
        need_hist = self.config.mode == "selective" or self.config.protect is not None
        strengths = []
        for i in range(B):
            gen = input_ids[i, self.prompt_len:].tolist() if need_hist else ()
            strengths.append(effective_strength(pos, self.config, gen, self._sets[self._row(i)],
                                                decode=self.decode))
        self.last_strengths = strengths
        if all(s <= 0.0 for s in strengths):
            return scores
        mask = torch.stack([self._bool[self._row(i)] for i in range(B)]).to(scores.device)
        return apply_mask_tensor(scores, mask, torch.tensor(strengths), self.max_penalty)
