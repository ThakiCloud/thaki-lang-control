"""vLLM Model Runner V2 adapter, checked with stand-ins for vLLM request state (no vLLM, no GPU).

The core must produce the same strengths as the pure functions in dynamic.py.
"""
import random

import pytest

torch = pytest.importorskip("torch")

from thaki_lang_control.dynamic import DynamicConfig, Schedule, effective_strength  # noqa: E402
from thaki_lang_control.vllm_adapter import (  # noqa: E402
    LangControlVllmCore,
    ThakiLangControlVllm,
    parse_request,
)

V = 300
MASKS = {"ja": list(range(200, 260)), "ko": list(range(100, 160))}


def _core(n=4, **kw):
    return LangControlVllmCore(device="cpu", max_num_reqs=n, vocab_size=V, masks=MASKS, **kw)


def _batch(seqs, plens, L=64):
    hist = torch.zeros(len(seqs), L, dtype=torch.int32)
    for i, s in enumerate(seqs):
        hist[i, : len(s)] = torch.tensor(s, dtype=torch.int32)
    return hist, torch.tensor(plens), torch.tensor([len(s) for s in seqs])


def test_parse_request():
    assert parse_request(None, ["ja"], 64) is None
    assert parse_request({"other": 1}, ["ja"], 64) is None
    p = parse_request({"thaki_lc": {"locale": "ja"}}, ["ja"], 64)
    assert p["mode"] == 0 and p["loc"] == 0
    for bad in ({"locale": "xx"}, {"locale": "ja", "mode": "protect"}, {"locale": "ja", "protect": {}},
                {"locale": "ja", "window": 0}, {"locale": "ja", "window": 65}, {"locale": "ja", "s0": 2}):
        with pytest.raises(ValueError):
            parse_request({"thaki_lc": bad}, ["ja"], 64)


def test_static_and_disabled_slots_and_slot_reuse():
    c = _core()
    c.add_request(0, {"thaki_lc": {"locale": "ja"}})
    c.add_request(1, None)
    c.add_request(2, {"thaki_lc": {"locale": "ko"}})
    c.apply_staged_writes()
    hist, pl, tl = _batch([[1, 2], [1, 2], [1, 2]], [2, 2, 2])
    x = torch.randn(3, V)
    y = c.apply(x.clone(), torch.tensor([0, 1, 2]), hist, pl, tl)
    assert torch.isinf(y[0, 200:260]).all() and torch.equal(y[0, :200], x[0, :200])
    assert torch.equal(y[1], x[1])
    assert torch.isinf(y[2, 100:160]).all() and torch.equal(y[2, 200:], x[2, 200:])
    # slot 0 reused by a request without settings -> released
    c.add_request(0, None)
    c.apply_staged_writes()
    y2 = c.apply(x.clone(), torch.tensor([0]), hist[:1], pl[:1], tl[:1])
    assert torch.equal(y2[0], x[0])


def test_row_to_slot_mapping_reordered():
    c = _core()
    c.add_request(3, {"thaki_lc": {"locale": "ja"}})
    c.apply_staged_writes()
    hist = torch.zeros(4, 8, dtype=torch.int32)
    pl = torch.zeros(4, dtype=torch.long)
    tl = torch.ones(4, dtype=torch.long)
    x = torch.zeros(2, V)
    y = c.apply(x, torch.tensor([1, 3]), hist, pl, tl)  # row0 = slot1 (off), row1 = slot3
    assert not torch.isinf(y[0]).any() and torch.isinf(y[1, 200:260]).all()


@pytest.mark.parametrize("kind", ["constant", "linear", "exp", "step"])
def test_schedule_matches_pure_function(kind):
    params = {"kind": kind, "s0": 0.9, "s_min": 0.1, "horizon": 10, "half_life": 4, "step_at": 5, "start": 2}
    c = _core(n=1)
    c.add_request(0, {"thaki_lc": {"locale": "ja", "mode": "schedule", **params}})
    c.apply_staged_writes()
    sched = Schedule(kind, 0.9, 0.1, horizon=10, half_life=4.0, step_at=5, start=2)
    for gen_len in (0, 1, 3, 7, 12, 40):
        seq = [1, 2, 3] + [4] * gen_len
        hist, pl, tl = _batch([seq], [3])
        s, _ = c.strengths(torch.tensor([0]), hist, pl, tl)
        ref = effective_strength(gen_len, DynamicConfig("schedule", schedule=sched))
        assert float(s[0]) == pytest.approx(ref, abs=1e-6)


def test_selective_matches_pure_function():
    rnd = random.Random(0)
    banned = set(MASKS["ja"])
    c = _core(n=1)
    for window, thr in ((1, 0.0), (4, 0.0), (8, 0.25), (16, 0.5)):
        c.add_request(0, {"thaki_lc": {"locale": "ja", "mode": "selective", "window": window, "threshold": thr}})
        c.apply_staged_writes()
        cfg = DynamicConfig("selective", window=window, threshold=thr)
        for _ in range(40):
            plen = rnd.randint(1, 5)
            gen = [rnd.choice([1, 2, 210, 250]) for _ in range(rnd.randint(0, 30))]
            hist, pl, tl = _batch([[7] * plen + gen], [plen])
            s, _ = c.strengths(torch.tensor([0]), hist, pl, tl)
            assert float(s[0]) == effective_strength(len(gen), cfg, gen, banned)


def test_soft_strength_and_width():
    c = _core(n=1, max_penalty=10.0)
    c.add_request(0, {"thaki_lc": {"locale": "ja", "mode": "schedule", "kind": "constant", "s0": 0.5}})
    c.apply_staged_writes()
    hist, pl, tl = _batch([[1]], [1])
    y = c.apply(torch.zeros(1, V), torch.tensor([0]), hist, pl, tl)
    assert torch.all(y[0, 200:260] == -5.0) and torch.all(y[0, :200] == 0)


class _Buf:
    """Stand-in for vLLM's StagedWriteTensor / UvaBackedTensor: the device tensor is `.gpu`."""

    def __init__(self, t):
        self.gpu = t


def _fake_req_states(n=2, L=8):
    class RS:  # mirrors vllm LogitsProcRequestState (0.35.0) field names and buffer types
        device, max_num_reqs, vocab_size = "cpu", n, V
        all_token_ids = _Buf(torch.zeros(n, L, dtype=torch.int32))
        prompt_len = _Buf(torch.ones(n, dtype=torch.int32))
        prefill_len = _Buf(torch.ones(n, dtype=torch.int32))
        total_len = _Buf(torch.ones(n, dtype=torch.int32))
    return RS


def _ctx(slots):
    np = pytest.importorskip("numpy")

    class Ctx:  # mirrors vllm LogitsContext (0.35.0) fields used by the adapter
        expanded_idx_mapping = torch.tensor(slots, dtype=torch.int32)
        idx_mapping = torch.tensor(slots, dtype=torch.int32)
        idx_mapping_np = np.asarray(slots, dtype=np.int32)
    return Ctx


class _SP:
    def __init__(self, extra):
        self.extra_args = extra


class _Cfg:
    speculative_config = None


def _wrapper(tmp_path, monkeypatch, n=2):
    np = pytest.importorskip("numpy")
    np.save(tmp_path / "ja.npy", np.asarray(MASKS["ja"], dtype=np.int32))
    monkeypatch.setenv("THAKI_LC_MASK_DIR", str(tmp_path))
    monkeypatch.setenv("THAKI_LC_LOCALES", "ja")
    monkeypatch.setenv("THAKI_LC_VERIFY", "0")  # synthetic mask, sha differs from the release
    return ThakiLangControlVllm(_Cfg(), _fake_req_states(n))


def test_wrapper_with_vllm_buffer_types(tmp_path, monkeypatch):
    w = _wrapper(tmp_path, monkeypatch)
    sp = _SP({"thaki_lc": {"locale": "ja"}})
    ThakiLangControlVllm.validate_params(sp)
    assert w.add_request(0, sp) is True
    assert w.add_request(1, _SP(None)) is False
    w.apply_staged_writes()
    x = torch.zeros(2, V)
    y = w.apply(x.clone(), _ctx([0, 1]))
    assert torch.isinf(y[0, 200:260]).all() and torch.equal(y[1], x[1])


def test_wrapper_dynamic_modes_read_gpu_buffers(tmp_path, monkeypatch):
    w = _wrapper(tmp_path, monkeypatch)
    rs = w.req_states
    rs.all_token_ids.gpu[0, :3] = torch.tensor([7, 210, 1], dtype=torch.int32)  # prompt 7, gen 210, 1
    rs.total_len.gpu[0] = 3
    w.add_request(0, _SP({"thaki_lc_locale": "ja", "thaki_lc_mode": "selective", "thaki_lc_window": 4}))
    w.apply_staged_writes()
    y = w.apply(torch.zeros(1, V), _ctx([0]))
    assert torch.isinf(y[0, 200:260]).all()       # a banned token in the window -> mask on
    rs.all_token_ids.gpu[0, :3] = torch.tensor([7, 1, 1], dtype=torch.int32)
    y = w.apply(torch.zeros(1, V), _ctx([0]))
    assert not torch.isinf(y[0]).any()


def test_wrapper_skips_batches_without_active_requests(tmp_path, monkeypatch):
    w = _wrapper(tmp_path, monkeypatch)
    w.add_request(0, _SP(None))
    w.apply_staged_writes()
    x = torch.randn(1, V)
    assert w.apply(x, _ctx([0])) is x


def test_flat_vllm_xargs_keys_equal_nested():
    nested = parse_request({"thaki_lc": {"locale": "ja", "mode": "schedule", "kind": "exp", "s0": 0.5}}, ["ja"], 64)
    flat = parse_request({"thaki_lc_locale": "ja", "thaki_lc_mode": "schedule", "thaki_lc_kind": "exp",
                          "thaki_lc_s0": 0.5}, ["ja"], 64)
    assert nested == flat
    with pytest.raises(ValueError):
        parse_request({"thaki_lc_typo": 1, "thaki_lc_locale": "ja"}, ["ja"], 64)
    with pytest.raises(ValueError):
        parse_request({"thaki_lc": "ja"}, ["ja"], 64)


def test_refuses_speculative_decoding(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    np.save(tmp_path / "ja.npy", np.asarray(MASKS["ja"], dtype=np.int32))
    monkeypatch.setenv("THAKI_LC_MASK_DIR", str(tmp_path))
    monkeypatch.setenv("THAKI_LC_VERIFY", "0")

    class Spec:
        speculative_config = object()
    with pytest.raises(ValueError):
        ThakiLangControlVllm(Spec(), _fake_req_states())


def test_default_mask_dir_is_bundled(monkeypatch):
    monkeypatch.delenv("THAKI_LC_MASK_DIR", raising=False)
    monkeypatch.delenv("THAKI_LC_LOCALES", raising=False)

    class RS:
        device, max_num_reqs, vocab_size = "cpu", 1, 248320
    w = ThakiLangControlVllm(_Cfg(), RS)
    assert w.core.locales == ["ja"] and int(w.core.table.sum()) == 24795
