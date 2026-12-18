# thaki-lang-control

Decoding-time language-mixing control for multilingual LLMs, built around locale token masks.

This release ships one artifact and its loaders:

- **`ja` mask for `Qwen/Qwen4-35B-A3B`** — 24,795 token ids (9.99% of the vocabulary) that are
  banned while generating Japanese: tokens made only of Han characters outside the Shift_JIS
  repertoire (mostly Simplified-only Chinese characters). Kana-bearing tokens and JIS kanji stay allowed.
- **Transformers** `LogitsProcessor` (`thaki_lang_control.hf.LangControlLogitsProcessor`).
- **vLLM** custom logits processor for the Model Runner V2 interface
  (`thaki_lang_control.vllm_adapter.ThakiLangControlVllm`) — **experimental**, see [Status](#status).

The mask **reduces** Japanese-response language mixing on our evaluation; it does not remove it.
No model weights are modified or distributed.

## Results (static `ja` mask, Qwen4-35B-A3B)

Measured on an internal, template-based synthetic evaluation set (final held-out split), with
automatic script-based scoring. Greedy decoding, `enable_thinking=False`, base model revision
`849378c8db0d4537b7c6731738147378729d8920`. The mask was applied through vLLM `allowed_token_ids`
(`range(vocab) − mask`), not through the processors in this package.

| Metric | No mask | `ja` mask | Difference [95% CI] |
|---|---|---|---|
| Mixing rate on stress prompts (lower is better, n=1,074) | 55.0% | 47.6% | −7.4 pp [−11.2, −3.7] |
| Preservation failure on prompts that legitimately need foreign text (n=886) | — | — | +0.1 pp [−0.3, +0.6] |
| Truncated / empty responses | 0.05–0.10% / 0 | 0.05–0.10% / 0 | — |

Against a merged-weights baseline (LPFchan v3.2 `lm_head` merge) the mask's mixing rate differs by
−3.3 pp [−7.2, +0.7]: **non-inferior within a 2 pp margin, not shown to be better.**

Read these numbers with their limits:

- The evaluation set is synthetic and template-based (7 stress templates per locale; one template
  is 56% of the items). Generalization beyond these templates was not tested.
- There was no human evaluation.
- Effects on general capability (knowledge, coding, etc.) were not measured.
- A 47.6% mixing rate means mixing remains in almost half of the stress responses.
- Replication on a new independent set has not been done yet.
- Masks for other locales (`ko`, `zh-Hant`) did not meet our release criteria and are not included.
- The dynamic variants (schedule, selective, protected spans) are **unmeasured** and are shipped as
  experimental code only.

The evaluation data and per-response outputs are not released.

## Install

```bash
pip install "thaki-lang-control[hf] @ git+https://github.com/ThakiCloud/thaki-lang-control@v0.1.0"
```

The core (mask loading, rules, list ops) is standard library only. Extras: `torch`, `hf`
(torch + transformers), `dev` (pytest). vLLM is not a dependency; install it yourself.

## Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from thaki_lang_control import load_bundled_mask
from thaki_lang_control.hf import LangControlLogitsProcessor

tok = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen4-35B-A3B", torch_dtype="auto",
                                             device_map="auto", trust_remote_code=True)
inputs = tok(tok.apply_chat_template([{"role": "user", "content": "東京の観光地を三つ紹介してください。"}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False),
             return_tensors="pt").to(model.device)

proc = LangControlLogitsProcessor(
    banned=load_bundled_mask("ja").banned,        # sha256-verified
    vocab_size=model.config.get_text_config().vocab_size,  # logits width (248,320), not len(tok)
    prompt_len=inputs["input_ids"].shape[1],
    never_ban=[tok.eos_token_id])
out = model.generate(**inputs, do_sample=False, max_new_tokens=512,
                     logits_processor=LogitsProcessorList([proc]))
```

Full script: [`examples/hf_generate.py`](examples/hf_generate.py). `python examples/hf_generate.py --tiny`
runs the same `model.generate(logits_processor=...)` path on CPU with a randomly initialized
~8M-parameter model of the Qwen4 logits width (no download); it is part of the test suite.

## vLLM (experimental)

Register the processor when the engine starts; pick the locale per request.

```bash
THAKI_LC_LOCALES=ja vllm serve Qwen/Qwen4-35B-A3B \
  --logits-processors thaki_lang_control.vllm_adapter:ThakiLangControlVllm
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B", temperature=0,
    messages=[{"role": "user", "content": "東京の観光地を三つ紹介してください。"}],
    extra_body={"vllm_xargs": {"thaki_lc_locale": "ja"},
                "chat_template_kwargs": {"enable_thinking": False}})
```

Offline: `LLM(model=..., logits_processors=[ThakiLangControlVllm])` and
`SamplingParams(extra_args={"thaki_lc": {"locale": "ja"}})`. Requests without these settings are not
modified. `vllm_xargs` accepts only scalar/list values, so the server uses flat `thaki_lc_<field>`
keys; the offline engine also accepts the nested `thaki_lc` dict. Full script:
[`examples/vllm_example.py`](examples/vllm_example.py).

Environment variables: `THAKI_LC_LOCALES` (default `ja`), `THAKI_LC_MASK_DIR` (default: bundled masks),
`THAKI_LC_VERIFY` (default `1`, sha256 check), `THAKI_LC_NEVER_BAN` (comma-separated ids),
`THAKI_LC_MAX_WINDOW` (default `64`). Speculative decoding is refused.

If you prefer request-level parameters only, `thaki_lang_control.to_allowed(mask, 248320)` gives the
`allowed_token_ids` list used in the measurement above; vLLM's `MAX_NUM_ALLOWED_TOKEN_IDS` (1024)
must then be raised, because the list has 223,525 entries.

## Status

| Path | Status |
|---|---|
| Mask file `ja.npy` | Released. Rebuilt bit-for-bit from the public tokenizer vocabulary (below). |
| Transformers processor | Unit tests on synthetic logits; end-to-end `model.generate` on a tiny random model (CPU). Not run with Qwen4 weights in this package's tests. |
| vLLM processor | Written against the vLLM 0.35.0 Model Runner V2 interface source and tested on CPU with stand-ins for vLLM's buffers (optionally against the real `interface.py`, see below). **Not yet run in a real vLLM engine on a GPU.** Not shown to reproduce the `allowed_token_ids` outputs token for token. |
| Dynamic variants | Experimental, effect unmeasured. |

## How the mask is built

```
banned(ja) = { t : decode(t) has no kana AND has a Han character not encodable in Shift_JIS }
```

`decode(t)` is the UTF-8 decoding (`errors="replace"`) of token bytes; script classes come from
Unicode character names. No corpus, dataset or model output is used. To rebuild and compare:

```bash
huggingface-cli download Qwen/Qwen4-35B-A3B tokenizer-compat/vocab.json \
  --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir qwen4-tok   # ~7 MB, no weights
python scripts/reproduce_ja_mask.py qwen4-tok/tokenizer-compat/vocab.json    # prints MATCH
```

Verified to match on Python 3.10–3.13. Reference values: `ja.npy` sha256
`c845cadc2c1f749d281f4ea32a41c3805f7bc17287ad3182459210b30cf21369`, 1-D int32 ascending,
ids 95,814–247,802. Logits width of the base model (`text_config.vocab_size`) is 248,320.
Quantized variants of the model share the tokenizer ids, but the mask's effect on them is unmeasured.

## Development

```bash
pip install -e ".[hf,dev]"
pytest -q
# optional: check the vLLM adapter against an unpacked vLLM source tree
THAKI_LC_VLLM_SRC=/path/to/vllm-0.35.0 pytest -q tests/test_vllm_interface_source.py
```

## License and attribution

Code: Apache License 2.0 (see `LICENSE`). The bundled `ja.npy` is derived from the
Qwen4-35B-A3B tokenizer vocabulary (Apache License 2.0, Copyright 2026 Alibaba Cloud); see `NOTICE`.
