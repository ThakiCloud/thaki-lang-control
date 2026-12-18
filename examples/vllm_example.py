"""vLLM example: register the processor at engine start, choose the locale per request.

EXPERIMENTAL: the adapter targets vLLM's Model Runner V2 custom logits processor interface
(checked against the vLLM 0.35.0 source) and has not been run in a real engine on a GPU yet.
Verify on your setup that no banned token is ever generated before relying on it.

Offline engine (processor registered when the engine is built):

    python examples/vllm_example.py offline --model Qwen/Qwen4-35B-A3B

OpenAI-compatible server (processor registered on the command line):

    THAKI_LC_LOCALES=ja vllm serve Qwen/Qwen4-35B-A3B \
        --logits-processors thaki_lang_control.vllm_adapter:ThakiLangControlVllm
    python examples/vllm_example.py client --base-url http://localhost:8000/v1 --model Qwen/Qwen4-35B-A3B

Requests without `thaki_lc` settings are left untouched, so one engine can serve masked and
unmasked traffic side by side.
"""
from __future__ import annotations

import argparse
import os

PROMPT = "東京の観光地を三つ紹介してください。"


def offline_extra_args(locale: str | None, **dynamic) -> dict | None:
    """`SamplingParams.extra_args` for the offline engine (a nested dict is fine here)."""
    return None if locale is None else {"thaki_lc": {"locale": locale, **dynamic}}


def server_extra_body(locale: str | None, **dynamic) -> dict:
    """`extra_body` for the OpenAI client. `vllm_xargs` values must be str/int/float/list,
    so the settings are sent as flat `thaki_lc_<field>` keys."""
    if locale is None:
        return {}
    xargs = {"thaki_lc_locale": locale}
    xargs.update({f"thaki_lc_{k}": v for k, v in dynamic.items()})
    return {"vllm_xargs": xargs}


def run_offline(model: str, max_tokens: int) -> None:
    os.environ.setdefault("THAKI_LC_LOCALES", "ja")
    from vllm import LLM, SamplingParams

    from thaki_lang_control.vllm_adapter import ThakiLangControlVllm

    llm = LLM(model=model, logits_processors=[ThakiLangControlVllm])
    msgs = [[{"role": "user", "content": PROMPT}]] * 2
    params = [SamplingParams(temperature=0, max_tokens=max_tokens, extra_args=offline_extra_args(loc))
              for loc in (None, "ja")]
    outs = llm.chat(msgs, params, chat_template_kwargs={"enable_thinking": False})
    for label, out in zip(("no mask", "ja mask"), outs):
        print(f"--- {label}\n{out.outputs[0].text}")


def run_client(base_url: str, model: str, max_tokens: int) -> None:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    for label, loc in (("no mask", None), ("ja mask", "ja")):
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": PROMPT}], temperature=0,
            max_tokens=max_tokens,
            extra_body={**server_extra_body(loc), "chat_template_kwargs": {"enable_thinking": False}})
        print(f"--- {label}\n{r.choices[0].message.content}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("offline")
    o.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    c = sub.add_parser("client")
    c.add_argument("--base-url", default="http://localhost:8000/v1")
    c.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    for p in (o, c):
        p.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args(argv)
    if a.cmd == "offline":
        run_offline(a.model, a.max_tokens)
    else:
        run_client(a.base_url, a.model, a.max_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
