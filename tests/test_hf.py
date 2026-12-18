import pytest

torch = pytest.importorskip("torch")

from thaki_lang_control.dynamic import DynamicConfig, ProtectRules, Schedule  # noqa: E402
from thaki_lang_control.hf import LangControlLogitsProcessor  # noqa: E402

V = 64
PROMPT = 4


def _ids(rows):
    return torch.tensor(rows, dtype=torch.long)


def test_is_transformers_processor_if_available():
    tr = pytest.importorskip("transformers")
    p = LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT, banned=[5])
    assert isinstance(p, tr.LogitsProcessor)


def test_static_masks_banned_and_never_ban():
    p = LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT, banned=[5, 6, 7], never_ban=[7])
    s = torch.randn(2, V)
    y = p(_ids([[1, 2, 3, 4], [1, 2, 3, 4]]), s)
    assert torch.isinf(y[:, 5]).all() and torch.isinf(y[:, 6]).all()
    assert torch.equal(y[:, 7], s[:, 7])


def test_per_row_locales():
    p = LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT, banned_per_row=[[1], [2]])
    y = p(_ids([[0] * 4, [0] * 4]), torch.zeros(2, V))
    assert torch.isinf(y[0, 1]) and not torch.isinf(y[0, 2])
    assert torch.isinf(y[1, 2]) and not torch.isinf(y[1, 1])


def test_schedule_decays_to_identity():
    cfg = DynamicConfig("schedule", schedule=Schedule("step", s0=1.0, s_min=0.0, step_at=2))
    p = LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT, banned=[9], config=cfg)
    s = torch.randn(1, V)
    assert torch.isinf(p(_ids([[0] * 5]), s)[0, 9])           # pos 1
    assert torch.equal(p(_ids([[0] * 7]), s), s)              # pos 3 -> s=0 -> identity


def test_selective_only_after_foreign_token():
    cfg = DynamicConfig("selective", window=2)
    p = LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT, banned=[9], config=cfg)
    s = torch.randn(2, V)
    y = p(_ids([[0, 0, 0, 0, 1, 2], [0, 0, 0, 0, 9, 2]]), s)
    assert torch.equal(y[0], s[0])
    assert torch.isinf(y[1, 9])
    assert p.last_strengths == [0.0, 1.0]


def test_protected_span_leaves_logits_unchanged():
    text = {(1,): "```\n", (2,): "plain"}
    cfg = DynamicConfig("static", protect=ProtectRules())
    p = LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT, banned=list(range(10, 60)),
                                   config=cfg, decode=lambda ids: text[tuple(ids)])
    s = torch.randn(2, V)
    y = p(_ids([[0, 0, 0, 0, 1], [0, 0, 0, 0, 2]]), s)
    assert torch.equal(y[0], s[0])              # inside a code fence: unchanged
    assert torch.isinf(y[1, 10:60]).all()


def test_errors():
    with pytest.raises(ValueError):
        LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT)
    with pytest.raises(ValueError):
        LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT, banned=[1],
                                   config=DynamicConfig(protect=ProtectRules()))
    p = LangControlLogitsProcessor(vocab_size=V, prompt_len=PROMPT, banned=[1])
    with pytest.raises(ValueError):
        p(_ids([[0] * 4]), torch.zeros(1, V + 1))


def test_tiny_greedy_loop_with_processor_list():
    """Greedy contract of generate (append ids -> LogitsProcessorList(input_ids, scores) -> argmax)
    with a randomly initialized embedding+linear toy model (no download)."""
    tr = pytest.importorskip("transformers")
    torch.manual_seed(0)
    emb = torch.nn.Embedding(V, 16)
    head = torch.nn.Linear(16, V)
    banned = list(range(0, V, 2))  # ban every even token
    procs = tr.LogitsProcessorList([LangControlLogitsProcessor(vocab_size=V, prompt_len=3, banned=banned)])
    ids = torch.tensor([[1, 3, 5]])
    with torch.no_grad():
        free = head(emb(ids[:, -1]))
        assert int(free.argmax()) in range(V)
        for _ in range(12):
            scores = head(emb(ids).mean(1))
            scores = procs(ids, scores)
            ids = torch.cat([ids, scores.argmax(-1, keepdim=True)], 1)
    gen = ids[0, 3:].tolist()
    assert len(gen) == 12 and all(t % 2 == 1 for t in gen)
