"""Locale banned-token mask loader (standard library only).

Format: `{locale}.npy` - a 1-D integer array (int32, ascending) whose values are **banned** token ids,
as written by `numpy.save(numpy.asarray(ids, dtype=numpy.int32))`. The equivalent vLLM
`allowed_token_ids` list is `range(vocab_size) - mask` (see `to_allowed`).

.npy v1/v2/v3 headers are parsed directly, without numpy. Only 1-D C-order integer arrays are accepted.
"""
from __future__ import annotations

import array
import ast
import hashlib
import os
import struct
import sys
from collections.abc import Iterable
from dataclasses import dataclass

# sha256 of the released mask files (Qwen/Qwen4-35B-A3B tokenizer). Only `ja` is released.
KNOWN_MASK_SHA256: dict[str, str] = {
    "ja": "c845cadc2c1f749d281f4ea32a41c3805f7bc17287ad3182459210b30cf21369",
}
KNOWN_MASK_SIZES: dict[str, int] = {"ja": 24795}
BUNDLED_LOCALES: tuple[str, ...] = ("ja",)

# Locale name -> mask file name.
LOCALE_ALIASES: dict[str, str] = {"zh-Hant": "zh-TW", "zh_TW": "zh-TW", "zh-hant": "zh-TW"}

_MAGIC = b"\x93NUMPY"
_INT_CODES = {("i", 1): "b", ("i", 2): "h", ("i", 4): "i", ("i", 8): "q",
              ("u", 1): "B", ("u", 2): "H", ("u", 4): "I", ("u", 8): "Q"}


class MaskFormatError(ValueError):
    pass


def mask_name(locale: str) -> str:
    return LOCALE_ALIASES.get(locale, locale)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _array_code(kind: str, size: int) -> str:
    code = _INT_CODES.get((kind, size))
    if code is None:
        raise MaskFormatError(f"unsupported dtype kind={kind} size={size}")
    if array.array(code).itemsize != size:  # platform C type sizes differ
        for alt in "bhilqBHILQ":
            if alt.isupper() == (kind == "u") and array.array(alt).itemsize == size:
                return alt
        raise MaskFormatError(f"no array code for {kind}{size}")
    return code


def read_npy_int_1d(data: bytes) -> list[int]:
    """Read 1-D integer .npy bytes into list[int]."""
    if not data.startswith(_MAGIC):
        raise MaskFormatError("not an .npy file (bad magic)")
    major = data[6]
    if major == 1:
        (hlen,) = struct.unpack("<H", data[8:10])
        start = 10
    elif major in (2, 3):
        (hlen,) = struct.unpack("<I", data[8:12])
        start = 12
    else:
        raise MaskFormatError(f"unsupported npy version {major}")
    header = ast.literal_eval(data[start:start + hlen].decode("latin1"))
    descr, fortran, shape = header["descr"], header["fortran_order"], header["shape"]
    if not isinstance(descr, str) or len(descr) < 3:
        raise MaskFormatError(f"unsupported descr {descr!r}")
    if len(shape) != 1:
        raise MaskFormatError(f"mask must be 1-D, got shape {shape}")
    if fortran and len(shape) > 1:
        raise MaskFormatError("fortran order not supported")
    order, kind, size = descr[0], descr[1], int(descr[2:])
    arr = array.array(_array_code(kind, size))
    body = data[start + hlen:]
    n = shape[0]
    if len(body) < n * size:
        raise MaskFormatError("truncated npy body")
    arr.frombytes(body[: n * size])
    native = "<" if sys.byteorder == "little" else ">"
    if order not in ("|", "=", native) and size > 1:
        arr.byteswap()
    return arr.tolist()


def load_mask_npy(path: str, expected_sha256: str | None = None) -> list[int]:
    with open(path, "rb") as f:
        data = f.read()
    if expected_sha256 is not None:
        got = hashlib.sha256(data).hexdigest()
        if got != expected_sha256:
            raise MaskFormatError(f"sha256 mismatch for {path}: {got} != {expected_sha256}")
    return read_npy_int_1d(data)


def validate_banned(banned: Iterable[int], vocab_size: int, never_ban: Iterable[int] = ()) -> list[int]:
    """Sort, dedupe and range-check. Removes `never_ban` (e.g. EOS); refuses to ban the whole vocabulary."""
    out = sorted(set(int(i) for i in banned) - set(int(i) for i in never_ban))
    if out and (out[0] < 0 or out[-1] >= vocab_size):
        raise MaskFormatError(f"token id out of range [0,{vocab_size}): {out[0]}..{out[-1]}")
    if len(out) >= vocab_size:
        raise MaskFormatError("mask bans the whole vocabulary")
    return out


def to_allowed(banned: Iterable[int], vocab_size: int) -> list[int]:
    """vLLM `allowed_token_ids` equivalent: range(vocab_size) - banned."""
    b = set(banned)
    return [i for i in range(vocab_size) if i not in b]


@dataclass(frozen=True)
class LocaleMask:
    locale: str
    banned: tuple[int, ...]
    sha256: str | None = None

    def as_set(self) -> frozenset[int]:
        return frozenset(self.banned)


def load_masks_dir(mask_dir: str, locales: Iterable[str], verify: bool = True) -> dict[str, LocaleMask]:
    """Load masks for `locales` from `mask_dir`. With verify=True, known locales are checked against
    KNOWN_MASK_SHA256; unknown locales are loaded without a check and their sha256 is recorded.
    """
    out: dict[str, LocaleMask] = {}
    for loc in locales:
        name = mask_name(loc)
        path = os.path.join(mask_dir, f"{name}.npy")
        exp = KNOWN_MASK_SHA256.get(name) if verify else None
        ids = load_mask_npy(path, exp)
        out[loc] = LocaleMask(loc, tuple(ids), sha256_file(path))
    return out


def bundled_mask_dir() -> str:
    """Directory of the mask files shipped inside the package."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_bundled_mask(locale: str = "ja") -> LocaleMask:
    """Load a mask shipped with the package (sha256-verified). Only `ja` is bundled."""
    if mask_name(locale) not in BUNDLED_LOCALES:
        raise MaskFormatError(f"no bundled mask for {locale!r}; bundled: {list(BUNDLED_LOCALES)}")
    return load_masks_dir(bundled_mask_dir(), [locale], verify=True)[locale]
