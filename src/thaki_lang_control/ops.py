"""Apply a banned-token mask to logits. The list (stdlib) and torch versions share one definition.

  s <= 0      -> identity (values untouched)
  s >= 1      -> banned tokens = -inf (hard mask)
  0 < s < 1   -> banned tokens -= s * max_penalty (soft mask, experimental, effect not measured)
There is no limit on the size of the banned set.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

NEG_INF = float("-inf")
DEFAULT_MAX_PENALTY = 20.0


def apply_mask_list(logits: Sequence[float], banned: Iterable[int], strength: float,
                    max_penalty: float = DEFAULT_MAX_PENALTY) -> list[float]:
    out = list(logits)
    if strength <= 0.0:
        return out
    v = len(out)
    hard = strength >= 1.0
    for i in banned:
        if not 0 <= i < v:
            raise IndexError(f"token id {i} outside logits width {v}")
        out[i] = NEG_INF if hard else out[i] - strength * max_penalty
    return out


def _torch():
    import torch  # noqa: PLC0415 - optional dependency

    return torch


def banned_bool(banned: Iterable[int], vocab_size: int, device=None):
    """Banned id list -> bool[vocab_size] tensor."""
    torch = _torch()
    ids = torch.as_tensor(sorted(set(int(i) for i in banned)), dtype=torch.long)
    if ids.numel() and (int(ids[0]) < 0 or int(ids[-1]) >= vocab_size):
        raise IndexError(f"token id outside logits width {vocab_size}")
    m = torch.zeros(vocab_size, dtype=torch.bool)
    m[ids] = True
    return m.to(device) if device is not None else m


def apply_mask_tensor(scores, banned_mask, strength, max_penalty: float = DEFAULT_MAX_PENALTY):
    """scores [R, V] float, banned_mask bool [V] or [R, V], strength float or [R].

    Returns a new tensor (input unchanged). Rows with strength 0 are bit-identical.
    """
    torch = _torch()
    if scores.dim() != 2:
        raise ValueError("scores must be [rows, vocab]")
    R, V = scores.shape
    if banned_mask.shape[-1] != V:
        raise ValueError(f"mask width {banned_mask.shape[-1]} != logits width {V}")
    bm = banned_mask.to(scores.device)
    if bm.dim() == 1:
        bm = bm.unsqueeze(0).expand(R, V)
    s = torch.as_tensor(strength, dtype=torch.float32, device=scores.device)
    if s.dim() == 0:
        s = s.expand(R)
    s = s.clamp(0.0, 1.0)
    hard_rows = (s >= 1.0).unsqueeze(1)
    soft_rows = ((s > 0.0) & (s < 1.0)).unsqueeze(1)
    out = scores.clone()
    pen = (s * max_penalty).to(scores.dtype).unsqueeze(1)
    out = torch.where(bm & soft_rows, out - pen, out)
    out = out.masked_fill(bm & hard_rows, NEG_INF)
    return out
