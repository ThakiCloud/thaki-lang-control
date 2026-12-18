"""How the released `ja` mask is built (standard library only).

The mask is a pure function of the tokenizer vocabulary:

    banned(ja) = { token id t : decode(t) contains no kana
                                AND contains at least one Han character
                                    that cannot be encoded in Shift_JIS }

i.e. tokens made of Han characters outside the Shift_JIS (JIS X 0208) repertoire - mostly
Simplified-only or rare Chinese characters - are banned for Japanese output, while kana-bearing
tokens and JIS kanji stay allowed. No corpus, dataset or model output is involved; script
classes come from `unicodedata` names and the repertoire test is Python's `shift_jis` codec.

`decode(t)` is the UTF-8 decoding (errors="replace") of the token's bytes; byte-fragment tokens
decode to U+FFFD and are therefore never banned. Special tokens are not part of the base
byte-level vocabulary and are never banned.

Reproduce the released file from the Qwen4 tokenizer (`tokenizer-compat/vocab.json` of
`Qwen/Qwen4-35B-A3B`) with `scripts/reproduce_ja_mask.py`. It was reproduced bit-for-bit with
Python 3.12 (unicodedata 15.0.0); other Unicode database versions may classify a few
characters differently, so compare the sha256 before relying on a rebuilt file.
"""
from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable, Mapping

_PREFIXES = (("HANGUL", "hangul"), ("HIRAGANA", "kana"), ("KATAKANA", "kana"),
             ("HALFWIDTH KATAKANA", "kana"), ("CJK", "han"), ("ARABIC", "arabic"),
             ("LATIN", "latin"), ("FULLWIDTH LATIN", "latin"), ("CYRILLIC", "cyrillic"),
             ("THAI", "thai"), ("DEVANAGARI", "devanagari"))


def script(ch: str) -> str | None:
    """Script class from the Unicode character name; None for non-letters/marks."""
    cat = unicodedata.category(ch)[0]
    if cat not in "LM":
        return None
    name = unicodedata.name(ch, "")
    for prefix, label in _PREFIXES:
        if name.startswith(prefix):
            return label
    return "other" if cat == "L" else None


def _encodable(ch: str, codec: str) -> bool:
    try:
        ch.encode(codec)
        return True
    except UnicodeEncodeError:
        return False


def ja_banned_token(text: str) -> bool:
    """True if a token with decoded text `text` is banned for Japanese output."""
    kinds = [script(c) for c in text]
    if "kana" in kinds:
        return False
    return any(k == "han" and not _encodable(c, "shift_jis") for c, k in zip(text, kinds))


def ja_mask(vocab: Mapping[int, str] | Iterable[tuple[int, str]]) -> list[int]:
    """Sorted banned token ids for `ja` from an {id: decoded text} mapping."""
    items = vocab.items() if isinstance(vocab, Mapping) else vocab
    return sorted(i for i, text in items if ja_banned_token(text))


def _byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-level BPE `bytes_to_unicode` table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode_bytelevel_vocab(vocab_json_path: str) -> dict[int, str]:
    """Read a byte-level BPE `vocab.json` and return {id: UTF-8 text (errors="replace")}."""
    dec = _byte_decoder()
    with open(vocab_json_path, encoding="utf-8") as f:
        vocab = json.load(f)
    return {int(i): bytes(dec[ch] for ch in tok).decode("utf-8", errors="replace")
            for tok, i in vocab.items()}
