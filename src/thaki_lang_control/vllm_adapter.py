"""vLLM custom logits processor (Model Runner V2 interface) - EXPERIMENTAL.

Status: written against and checked with the interface source of vLLM 0.35.0
(`vllm/v1/worker/gpu/sample/logits_processor/interface.py`); unit-tested on CPU with
stand-ins for vLLM's request-state buffers. It has NOT been run inside a real vLLM engine
on a GPU yet. The V1 interface (`update_state` / `BatchUpdate`) is not supported.

Why a logits processor instead of request-level parameters:
- `allowed_token_ids` is capped by vLLM's `MAX_NUM_ALLOWED_TOKEN_IDS` (1024 in recent versions);
  a ~223k-entry allow list per request needs patching that constant.
- `bad_words` takes strings that are re-tokenized; byte-fragment tokens do not round-trip, so the
  banned id set cannot be expressed exactly.
- This processor uploads a bool[locale, vocab] table once at engine start; each request only
  selects a locale (and optionally a dynamic mode) through `extra_args`.

Interface facts used (vLLM 0.35.0 source):
- base class `vllm.v1.worker.gpu.sample.logits_processor.LogitsProcessor`,
  constructor `(vllm_config, req_states: LogitsProcRequestState)`;
- `req_states.all_token_ids` ([max_num_reqs, max_model_len]) and `req_states.total_len`
  ([max_num_reqs], prompt + output length) are `StagedWriteTensor`s, `req_states.prompt_len`
  is a `UvaBackedTensor`; the device tensor of each is its `.gpu` attribute;
- `ctx.expanded_idx_mapping` maps each logits row to its request slot and `ctx.idx_mapping_np`
  holds the slots of the batch on the host;
- `apply()` runs after bias/penalty/bad-words/grammar and before temperature/top-k/top-p, and the
  model runner updates `total_len` after sampling, so at `apply()` time
  `total_len - prompt_len` is the number of tokens generated so far.
Speculative decoding (one logits row per draft token) is refused at construction.

Register:
    THAKI_LC_LOCALES=ja \\
      vllm serve Qwen/Qwen4-35B-A3B --logits-processors thaki_lang_control.vllm_adapter:ThakiLangControlVllm
    # offline: LLM(model=..., logits_processors=[ThakiLangControlVllm])
    # THAKI_LC_MASK_DIR defaults to the bundled masks (only `ja` is bundled).
Per request:
    SamplingParams(..., extra_args={"thaki_lc": {"locale": "ja"}})          # offline, nested dict
    extra_body={"vllm_xargs": {"thaki_lc_locale": "ja"}}                     # OpenAI-compatible server
`vllm_xargs` only accepts str/int/float/list values, so the server form uses flat
`thaki_lc_<field>` keys (`thaki_lc_mode`, `thaki_lc_kind`, `thaki_lc_s0`, `thaki_lc_window`, ...).
Protected spans need text decoding and are not available here; use the Transformers processor.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

from .masks import bundled_mask_dir, load_masks_dir, validate_banned

EXTRA_KEY = "thaki_lc"
FLAT_PREFIX = EXTRA_KEY + "_"
_FIELDS = ("locale", "mode", "kind", "s0", "s_min", "horizon", "half_life", "step_at", "start",
           "window", "threshold", "protect")
_MODES = {"static": 0, "schedule": 1, "selective": 2}
_KINDS = {"constant": 0, "linear": 1, "exp": 2, "step": 3}
# schedule columns: s0, s_min, horizon, half_life, step_at, start
_SCHED_DEFAULT = (1.0, 0.0, 512.0, 256.0, 256.0, 0.0)


def request_config(extra: Mapping | None) -> dict | None:
    """Collect the `thaki_lc` settings from `extra_args` (nested dict or flat `thaki_lc_*` keys)."""
    if not extra:
        return None
    cfg: dict = {}
    if EXTRA_KEY in extra:
        nested = extra[EXTRA_KEY]
        if not isinstance(nested, Mapping):
            raise ValueError(f"{EXTRA_KEY} must be a mapping; use flat {FLAT_PREFIX}* keys with vllm_xargs")
        cfg.update(nested)
    for k, v in extra.items():
        if isinstance(k, str) and k.startswith(FLAT_PREFIX):
            name = k[len(FLAT_PREFIX):]
            if name not in _FIELDS:
                raise ValueError(f"unknown key {k!r}")
            cfg[name] = v
    return cfg or None


def parse_request(extra: Mapping | None, locales: Sequence[str], max_window: int) -> dict | None:
    """Validate and normalize the request settings. None means the request is left untouched."""
    c = request_config(extra)
    if c is None:
        return None
    loc = c.get("locale")
    if loc not in locales:
        raise ValueError(f"thaki_lc locale {loc!r} not loaded (have {list(locales)})")
    mode = c.get("mode", "static")
    if mode not in _MODES:
        raise ValueError(f"thaki_lc mode {mode!r} unsupported in the vLLM adapter")
    if "protect" in c:
        raise ValueError("thaki_lc protect is not supported in the vLLM adapter (use the HF processor)")
    kind = c.get("kind", "constant")
    if kind not in _KINDS:
        raise ValueError(f"thaki_lc kind {kind!r}")
    sched = tuple(float(c.get(k, d)) for k, d in
                  zip(("s0", "s_min", "horizon", "half_life", "step_at", "start"), _SCHED_DEFAULT))
    if not (0 <= sched[0] <= 1 and 0 <= sched[1] <= 1) or sched[2] <= 0 or sched[3] <= 0:
        raise ValueError("thaki_lc schedule params out of range")
    window = int(c.get("window", 16))
    threshold = float(c.get("threshold", 0.0))
    if not (1 <= window <= max_window) or not (0.0 <= threshold < 1.0):
        raise ValueError(f"thaki_lc window must be 1..{max_window}, threshold in [0,1)")
    return {"loc": list(locales).index(loc), "mode": _MODES[mode], "kind": _KINDS[kind],
            "sched": sched, "window": window, "threshold": threshold}


def _dev(x):
    """Device tensor of a vLLM buffer (`StagedWriteTensor` / `UvaBackedTensor` expose `.gpu`)."""
    return getattr(x, "gpu", x)


class LangControlVllmCore:
    """vLLM-independent core: per-slot state staged on the host, vectorized apply."""

    def __init__(self, *, device, max_num_reqs: int, vocab_size: int,
                 masks: Mapping[str, Sequence[int]], never_ban: Sequence[int] = (),
                 max_window: int = 64, max_penalty: float = 20.0) -> None:
        import torch  # noqa: PLC0415

        self.torch = torch
        self.device = device
        self.locales = list(masks)
        self.max_window = max_window
        self.max_penalty = max_penalty
        table = torch.zeros(len(self.locales), vocab_size, dtype=torch.bool)
        for j, loc in enumerate(self.locales):
            ids = validate_banned(masks[loc], vocab_size, never_ban)
            table[j, torch.as_tensor(ids, dtype=torch.long)] = True
        self.table = table.to(device)
        N = max_num_reqs
        self._h = {
            "loc": torch.full((N,), -1, dtype=torch.long),
            "mode": torch.zeros(N, dtype=torch.long),
            "kind": torch.zeros(N, dtype=torch.long),
            "sched": torch.tensor([_SCHED_DEFAULT] * N, dtype=torch.float32),
            "window": torch.full((N,), 16, dtype=torch.long),
            "threshold": torch.zeros(N, dtype=torch.float32),
        }
        self._d = {k: v.to(device) for k, v in self._h.items()}

    # -- request lifecycle
    def add_request(self, req_idx: int, extra: Mapping | None) -> bool:
        p = parse_request(extra, self.locales, self.max_window)
        h = self._h
        if p is None:  # slots are recycled: always overwrite
            h["loc"][req_idx] = -1
            return False
        h["loc"][req_idx] = p["loc"]
        h["mode"][req_idx] = p["mode"]
        h["kind"][req_idx] = p["kind"]
        h["sched"][req_idx] = self.torch.tensor(p["sched"])
        h["window"][req_idx] = p["window"]
        h["threshold"][req_idx] = p["threshold"]
        return True

    def apply_staged_writes(self) -> None:
        for k, v in self._h.items():
            self._d[k].copy_(v, non_blocking=True)

    def host_modes(self, host_slots) -> set[int]:
        """Modes in use among `host_slots` (host-side, no device sync); empty if none active."""
        idx = self.torch.as_tensor(host_slots, dtype=self.torch.long)
        loc = self._h["loc"][idx]
        return set(self._h["mode"][idx][loc >= 0].tolist())

    # -- strengths (same values as dynamic.py, as tensors)
    def _schedule_strength(self, kind, sched, pos):
        torch = self.torch
        s0, smin, hor, hl, step_at, start = sched.unbind(1)
        p = pos.to(torch.float32) - start
        lin = s0 + (smin - s0) * torch.clamp(p / hor, max=1.0)
        exp = smin + (s0 - smin) * torch.pow(2.0, -p / hl)
        stp = torch.where(p < step_at, s0, smin)
        s = torch.where(kind == 1, lin, torch.where(kind == 2, exp, torch.where(kind == 3, stp, s0)))
        s = torch.where(p < 0, s0, s)
        return s.clamp(0.0, 1.0)

    def _selective_active(self, loc, window, threshold, hist, plen, tlen):
        torch = self.torch
        W = self.max_window
        R = hist.shape[0]
        offs = torch.arange(W, device=hist.device)
        idx = tlen.unsqueeze(1) - W + offs.unsqueeze(0)               # [R, W] last W positions
        valid = (idx >= plen.unsqueeze(1)) & (idx >= tlen.unsqueeze(1) - window.unsqueeze(1))
        tok = torch.gather(hist, 1, idx.clamp(min=0)).long()
        foreign = self.table[loc.clamp(min=0).unsqueeze(1).expand(R, W), tok.clamp(0, self.table.shape[1] - 1)]
        n = valid.sum(1)
        k = (foreign & valid).sum(1)
        ratio = torch.where(n > 0, k.to(torch.float32) / n.clamp(min=1).to(torch.float32),
                            torch.zeros_like(n, dtype=torch.float32))
        return ratio > threshold

    def strengths(self, slots, all_token_ids, prompt_len, total_len, modes: set[int] | None = None):
        torch = self.torch
        d = self._d
        loc = d["loc"][slots]
        mode = d["mode"][slots]
        s = torch.ones(slots.shape[0], dtype=torch.float32, device=self.device)
        if modes is None:  # no host hint: decide on device (syncs)
            modes = set(mode[loc >= 0].tolist())
        if modes - {0}:
            plen = _dev(prompt_len)[slots].long()
            tlen = _dev(total_len)[slots].long()
            pos = (tlen - plen).clamp(min=0)
            if 1 in modes:
                s = torch.where(mode == 1, self._schedule_strength(d["kind"][slots], d["sched"][slots], pos), s)
            if 2 in modes:
                hist = _dev(all_token_ids)[slots]
                act = self._selective_active(loc, d["window"][slots], d["threshold"][slots], hist, plen, tlen)
                s = torch.where(mode == 2, act.to(torch.float32), s)
        return torch.where(loc >= 0, s, torch.zeros_like(s)), loc

    def apply(self, logits, slots, all_token_ids, prompt_len, total_len, modes: set[int] | None = None):
        torch = self.torch
        slots = slots.long()
        s, loc = self.strengths(slots, all_token_ids, prompt_len, total_len, modes)
        V = logits.shape[1]
        bm = self.table[loc.clamp(min=0)][:, :V]
        hard = (s >= 1.0).unsqueeze(1)
        soft = ((s > 0) & (s < 1.0)).unsqueeze(1)
        pen = (s * self.max_penalty).to(logits.dtype).unsqueeze(1)
        logits = torch.where(bm & soft, logits - pen, logits)
        return logits.masked_fill(bm & hard, float("-inf"))


# ---------------------------------------------------------------- vLLM wrapper
# THAKI_LC_NO_VLLM=1 skips importing vLLM (tests, or environments where importing vLLM fails).
_VBase = object
if os.environ.get("THAKI_LC_NO_VLLM", "0") != "1":
    try:
        from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor as _VBase  # noqa: F811
    except Exception:  # noqa: BLE001
        _VBase = object


def _env_locales() -> list[str]:
    return [x for x in os.environ.get("THAKI_LC_LOCALES", "ja").split(",") if x]


class ThakiLangControlVllm(_VBase):
    """Environment: THAKI_LC_LOCALES (default "ja"), THAKI_LC_MASK_DIR (default: bundled masks),
    THAKI_LC_VERIFY (default 1), THAKI_LC_NEVER_BAN (comma-separated ids), THAKI_LC_MAX_WINDOW (64)."""

    def __init__(self, vllm_config, req_states) -> None:
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError("thaki_lang_control does not support speculative decoding")
        mdir = os.environ.get("THAKI_LC_MASK_DIR") or bundled_mask_dir()
        verify = os.environ.get("THAKI_LC_VERIFY", "1") != "0"
        masks = {k: m.banned for k, m in load_masks_dir(mdir, _env_locales(), verify=verify).items()}
        never = [int(x) for x in os.environ.get("THAKI_LC_NEVER_BAN", "").split(",") if x]
        self.req_states = req_states
        self.core = LangControlVllmCore(device=req_states.device, max_num_reqs=req_states.max_num_reqs,
                                        vocab_size=req_states.vocab_size, masks=masks, never_ban=never,
                                        max_window=int(os.environ.get("THAKI_LC_MAX_WINDOW", "64")))

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        parse_request(getattr(sampling_params, "extra_args", None), _env_locales(),
                      int(os.environ.get("THAKI_LC_MAX_WINDOW", "64")))

    def add_request(self, req_idx, sampling_params) -> bool:
        return self.core.add_request(req_idx, getattr(sampling_params, "extra_args", None))

    def apply_staged_writes(self) -> None:
        self.core.apply_staged_writes()

    def apply(self, logits, ctx):
        modes = self.core.host_modes(ctx.idx_mapping_np)
        if not modes:  # no active request in this batch (host check, no device sync)
            return logits
        rs = self.req_states
        return self.core.apply(logits, ctx.expanded_idx_mapping, rs.all_token_ids, rs.prompt_len,
                               rs.total_len, modes)
