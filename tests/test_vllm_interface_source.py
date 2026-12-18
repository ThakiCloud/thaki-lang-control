"""Optional: check the adapter against vLLM's real interface module without installing vLLM.

Set THAKI_LC_VLLM_SRC to an unpacked vLLM source tree (e.g. the PyPI sdist `vllm-0.35.0/`).
`interface.py` imports only the standard library at runtime, so it is loaded by path and
registered under its package name; the adapter then subclasses the real ABC and is driven with
the real `LogitsProcRequestState` / `LogitsContext` dataclasses.
"""
import dataclasses
import importlib.util
import os
import sys
import types

import pytest

SRC = os.environ.get("THAKI_LC_VLLM_SRC")
pytestmark = pytest.mark.skipif(not SRC, reason="THAKI_LC_VLLM_SRC not set")


@pytest.fixture()
def real_interface(monkeypatch):
    path = os.path.join(SRC, "vllm", "v1", "worker", "gpu", "sample", "logits_processor", "interface.py")
    name = "vllm.v1.worker.gpu.sample.logits_processor.interface"
    spec = importlib.util.spec_from_file_location(name, path)
    iface = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, iface)  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(iface)
    pkg = types.ModuleType("vllm.v1.worker.gpu.sample.logits_processor")
    pkg.LogitsProcessor = iface.LogitsProcessor
    names = ["vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.sample"]
    for n in names:
        monkeypatch.setitem(sys.modules, n, sys.modules.get(n) or types.ModuleType(n))
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    monkeypatch.setenv("THAKI_LC_NO_VLLM", "0")
    monkeypatch.delitem(sys.modules, "thaki_lang_control.vllm_adapter", raising=False)
    import thaki_lang_control.vllm_adapter as adapter
    yield iface, adapter
    sys.modules.pop("thaki_lang_control.vllm_adapter", None)


def test_adapter_against_real_interface(real_interface, monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    iface, adapter = real_interface
    cls = adapter.ThakiLangControlVllm
    assert issubclass(cls, iface.LogitsProcessor)
    assert not getattr(cls, "__abstractmethods__", None)

    # every request-state field the adapter reads exists in the real dataclass
    fields = {f.name for f in dataclasses.fields(iface.LogitsProcRequestState)}
    assert {"device", "max_num_reqs", "vocab_size", "all_token_ids", "prompt_len", "total_len"} <= fields
    ctx_fields = {f.name for f in dataclasses.fields(iface.LogitsContext)}
    assert {"expanded_idx_mapping", "idx_mapping_np"} <= ctx_fields

    class Buf:  # StagedWriteTensor / UvaBackedTensor expose the device tensor as `.gpu`
        def __init__(self, t):
            self.gpu = t

    V = 248320
    rs = iface.LogitsProcRequestState(
        device=torch.device("cpu"), max_num_reqs=2, vocab_size=V,
        all_token_ids=Buf(torch.zeros(2, 16, dtype=torch.int32)), prompt_len=Buf(torch.ones(2, dtype=torch.int32)),
        prefill_len=Buf(torch.ones(2, dtype=torch.int32)), total_len=Buf(torch.ones(2, dtype=torch.int32)))
    monkeypatch.delenv("THAKI_LC_MASK_DIR", raising=False)
    monkeypatch.setenv("THAKI_LC_LOCALES", "ja")
    proc = cls(types.SimpleNamespace(speculative_config=None), rs)

    class SP:
        extra_args = {"thaki_lc_locale": "ja"}
    cls.validate_params(SP)
    assert proc.add_request(1, SP) is True
    proc.apply_staged_writes()
    rows = np.asarray([1, 0], dtype=np.int32)
    ctx_kwargs = {f.name: None for f in dataclasses.fields(iface.LogitsContext)}
    ctx_kwargs.update(expanded_idx_mapping=torch.as_tensor(rows), idx_mapping=torch.as_tensor(rows),
                      idx_mapping_np=rows)
    ctx = iface.LogitsContext(**ctx_kwargs)
    logits = torch.zeros(2, V)
    out = proc.apply(logits, ctx)
    banned = torch.as_tensor(adapter.load_masks_dir(adapter.bundled_mask_dir(), ["ja"])["ja"].banned)
    assert torch.isinf(out[0, banned]).all() and int(torch.isinf(out[0]).sum()) == banned.numel()
    assert not torch.isinf(out[1]).any()
