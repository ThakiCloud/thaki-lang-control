import math
import random

import pytest

from thaki_lang_control.ops import apply_mask_list

V = 2048
SIZES = [0, 1, 1023, 1024, 1025, V - 1]  # both sides of vLLM's allowed_token_ids limit (1024)


def _logits(seed=0, v=V):
    rnd = random.Random(seed)
    return [rnd.uniform(-5, 5) for _ in range(v)]


def _banned(n, seed=1, v=V):
    return sorted(random.Random(seed).sample(range(v), n))


# ---------------- list
@pytest.mark.parametrize("n", SIZES)
def test_list_hard_any_size(n):
    x, b = _logits(), _banned(n)
    y = apply_mask_list(x, b, 1.0)
    bs = set(b)
    assert all((y[i] == float("-inf")) if i in bs else (y[i] == x[i]) for i in range(V))


@pytest.mark.parametrize("n", SIZES)
def test_list_zero_is_identity(n):
    x = _logits()
    assert apply_mask_list(x, _banned(n), 0.0) == x


def test_list_soft():
    x = [0.0, 1.0, 2.0]
    y = apply_mask_list(x, [1], 0.5, max_penalty=10.0)
    assert y == [0.0, -4.0, 2.0]
    with pytest.raises(IndexError):
        apply_mask_list(x, [3], 1.0)


# ---------------- torch
torch = pytest.importorskip("torch")
from thaki_lang_control.ops import apply_mask_tensor, banned_bool  # noqa: E402


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tensor_matches_list(n, dtype):
    x = torch.tensor([_logits(0), _logits(1)], dtype=torch.float32)
    b = _banned(n)
    m = banned_bool(b, V)
    for s in (0.0, 0.3, 1.0):
        y = apply_mask_tensor(x.to(dtype), m, s).float()
        for r in range(2):
            ref = apply_mask_list(x[r].to(dtype).float().tolist(), b, s)
            got = y[r].tolist()
            for g, e in zip(got, ref):
                assert (math.isinf(g) and math.isinf(e)) or abs(g - e) <= (0.25 if dtype == torch.bfloat16 else 1e-5)


def test_tensor_zero_strength_bitwise_and_input_unchanged():
    x = torch.randn(3, V)
    x0 = x.clone()
    m = banned_bool(_banned(1500), V)
    y = apply_mask_tensor(x, m, torch.tensor([0.0, 1.0, 0.0]))
    assert torch.equal(x, x0)                     # input unchanged
    assert torch.equal(y[0], x[0]) and torch.equal(y[2], x[2])
    assert torch.isinf(y[1][m]).all() and torch.equal(y[1][~m], x[1][~m])


def test_tensor_per_row_mask_and_width_check():
    x = torch.zeros(2, 8)
    m = torch.zeros(2, 8, dtype=torch.bool)
    m[0, 1] = True
    m[1, 2] = True
    y = apply_mask_tensor(x, m, 1.0)
    assert torch.isinf(y[0, 1]) and not torch.isinf(y[0, 2]) and torch.isinf(y[1, 2])
    with pytest.raises(ValueError):
        apply_mask_tensor(torch.zeros(2, 9), m, 1.0)
    with pytest.raises(IndexError):
        banned_bool([8], 8)


def test_argmax_never_banned_under_hard_mask():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, V, generator=g)
    b = _banned(V - 1)
    m = banned_bool(b, V)
    y = apply_mask_tensor(x, m, 1.0)
    allowed = (~m).nonzero().flatten().tolist()
    assert set(y.argmax(1).tolist()) == set(allowed)
