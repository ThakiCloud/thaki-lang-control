# Changelog

## 0.1.0

- Bundled `ja` mask for Qwen/Qwen4-35B-A3B (24,795 banned ids, sha256 `c845cadc…1369`) and the
  rule that rebuilds it from the tokenizer vocabulary (`scripts/reproduce_ja_mask.py`).
- Transformers `LangControlLogitsProcessor`.
- Experimental vLLM Model Runner V2 logits processor `ThakiLangControlVllm`
  (per-request locale via `extra_args` / flat `vllm_xargs` keys).
- Experimental dynamic strength variants (schedule, selective, protected spans), effect unmeasured.
