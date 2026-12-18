"""Examples stay runnable: the HF example runs end-to-end on a tiny random model (CPU, no download);
the vLLM example's request builders are checked against the adapter's parser."""
import importlib.util
import os

import pytest

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(EX, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hf_example_tiny_model_smoke():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    ex = _load("hf_generate")
    r = ex.run_tiny(max_new_tokens=12)
    assert r["params"] <= 22_000_000
    assert r["banned_without_mask"] > 0          # the skewed tiny model prefers banned tokens
    assert r["banned_with_mask"] == 0             # the processor removes all of them
    assert len(r["masked"]) == 12
    assert ex.main(["--tiny", "--max-new-tokens", "8"]) == 0


def test_vllm_example_request_args():
    from thaki_lang_control.vllm_adapter import parse_request

    ex = _load("vllm_example")
    assert ex.offline_extra_args(None) is None and ex.server_extra_body(None) == {}
    want = parse_request(ex.offline_extra_args("ja", mode="selective", window=8), ["ja"], 64)
    body = ex.server_extra_body("ja", mode="selective", window=8)
    assert parse_request(body["vllm_xargs"], ["ja"], 64) == want
    # vLLM's vllm_xargs schema: dict[str, str | int | float | list[str | int | float]]
    assert all(isinstance(v, (str, int, float, list)) for v in body["vllm_xargs"].values())
