"""Transformers example: `model.generate(logits_processor=...)` with the bundled `ja` mask.

Real model (needs the Qwen4 weights and enough memory):

    python examples/hf_generate.py --model Qwen/Qwen4-35B-A3B --prompt "東京の観光地を三つ紹介してください。"

CPU smoke test (no download): a randomly initialized ~8M-parameter Llama with the Qwen4 logits
width (248,320) whose output layer is skewed towards banned tokens, so the effect is visible:

    python examples/hf_generate.py --tiny
"""
from __future__ import annotations

import argparse

import torch
from transformers import LogitsProcessorList

from thaki_lang_control import DynamicConfig, load_bundled_mask
from thaki_lang_control.hf import LangControlLogitsProcessor

QWEN4_VOCAB = 248320  # Qwen/Qwen4-35B-A3B config.json text_config.vocab_size (logits width)


def tiny_model(banned, vocab_size: int = QWEN4_VOCAB, seed: int = 0):
    """Random tiny Llama; the rows of `banned` in lm_head are scaled up so they win the argmax."""
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=vocab_size, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
                      bos_token_id=1, eos_token_id=2, pad_token_id=0)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        model.lm_head.weight[torch.as_tensor(list(banned))] *= 50.0
    return model


def generate_ids(model, input_ids, banned, max_new_tokens: int, use_mask: bool, never_ban=()):
    procs = LogitsProcessorList()
    if use_mask:
        procs.append(LangControlLogitsProcessor(
            banned=banned, vocab_size=model.config.vocab_size,  # logits width, not len(tokenizer)
            prompt_len=input_ids.shape[1], never_ban=list(never_ban), config=DynamicConfig("static")))
    with torch.no_grad():
        out = model.generate(input_ids, attention_mask=torch.ones_like(input_ids), do_sample=False,
                             max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens,
                             logits_processor=procs, pad_token_id=model.config.pad_token_id)
    return out[0, input_ids.shape[1]:].tolist()


def run_tiny(max_new_tokens: int = 16) -> dict:
    mask = load_bundled_mask("ja")
    banned = set(mask.banned)
    model = tiny_model(mask.banned)
    prompt = torch.tensor([[1, 1000, 2000, 3000]])
    free = generate_ids(model, prompt, mask.banned, max_new_tokens, use_mask=False)
    masked = generate_ids(model, prompt, mask.banned, max_new_tokens, use_mask=True)
    return {"params": sum(p.numel() for p in model.parameters()),
            "banned_without_mask": sum(t in banned for t in free),
            "banned_with_mask": sum(t in banned for t in masked),
            "free": free, "masked": masked}


def run_real(model_id: str, prompt: str, max_new_tokens: int) -> str:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto",
                                                 trust_remote_code=True)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    inputs = tok(text, return_tensors="pt").to(model.device)
    vocab = getattr(model.config, "vocab_size", None) or model.config.get_text_config().vocab_size
    proc = LangControlLogitsProcessor(banned=load_bundled_mask("ja").banned, vocab_size=vocab,
                                      prompt_len=inputs["input_ids"].shape[1],
                                      never_ban=[tok.eos_token_id])
    out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                         logits_processor=LogitsProcessorList([proc]))
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--prompt", default="東京の観光地を三つ紹介してください。")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    a = ap.parse_args(argv)
    if a.tiny:
        r = run_tiny(min(a.max_new_tokens, 16))
        print(f"tiny model params={r['params']:,}")
        print(f"banned tokens generated: without mask {r['banned_without_mask']}, with mask {r['banned_with_mask']}")
        return 0 if r["banned_with_mask"] == 0 else 1
    print(run_real(a.model, a.prompt, a.max_new_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
