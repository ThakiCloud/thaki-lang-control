"""Rebuild the bundled `ja` mask from the Qwen4 tokenizer vocabulary and compare it byte-for-byte.

Download only the vocabulary file (about 7 MB, no model weights), e.g.:

    huggingface-cli download Qwen/Qwen4-35B-A3B tokenizer-compat/vocab.json \
        --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir qwen4-tok

then run:

    python scripts/reproduce_ja_mask.py qwen4-tok/tokenizer-compat/vocab.json [--out ja.npy]

Exit code 0 means the rebuilt id list equals the bundled mask.
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
import unicodedata

from thaki_lang_control.masks import load_bundled_mask
from thaki_lang_control.rules import decode_bytelevel_vocab, ja_mask


def npy_int32(ids: list[int]) -> bytes:
    """Same bytes as numpy.save(numpy.asarray(ids, dtype=numpy.int32)) on a little-endian host."""
    header = "{'descr': '<i4', 'fortran_order': False, 'shape': (%d,), }" % len(ids)
    pad = 64 - (10 + len(header) + 1) % 64
    header = (header + " " * pad + "\n").encode("latin1")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack(f"<{len(ids)}i", *ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("vocab_json")
    ap.add_argument("--out")
    a = ap.parse_args()
    ids = ja_mask(decode_bytelevel_vocab(a.vocab_json))
    data = npy_int32(ids)
    ref = load_bundled_mask("ja")
    same = list(ref.banned) == ids
    print(f"python {sys.version.split()[0]} unicodedata {unicodedata.unidata_version}")
    print(f"rebuilt n={len(ids)} sha256(npy)={hashlib.sha256(data).hexdigest()}")
    print(f"bundled n={len(ref.banned)} sha256(npy)={ref.sha256}")
    print("MATCH" if same else "MISMATCH")
    if a.out:
        with open(a.out, "wb") as f:
            f.write(data)
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
