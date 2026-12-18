import hashlib
import os
import struct

import pytest

from thaki_lang_control import masks as M



def _npy(values, descr="<i4", version=1):
    import array
    import sys

    header = repr({"descr": descr, "fortran_order": False, "shape": (len(values),)}).encode("latin1")
    pre = 10 if version == 1 else 12
    pad = (-(pre + len(header) + 1)) % 64
    header = header + b" " * pad + b"\n"
    code = {"<i4": "i", "<i8": "q", ">i4": "i", "<u2": "H"}[descr]
    arr = array.array(code, values)
    if descr[0] != ("<" if sys.byteorder == "little" else ">"):
        arr.byteswap()
    lenfield = struct.pack("<H", len(header)) if version == 1 else struct.pack("<I", len(header))
    return b"\x93NUMPY" + bytes([version, 0]) + lenfield + header + arr.tobytes()


@pytest.mark.parametrize("descr", ["<i4", "<i8", ">i4", "<u2"])
@pytest.mark.parametrize("version", [1, 2])
def test_read_npy_roundtrip(descr, version):
    vals = [0, 5, 7, 1000, 65000]
    assert M.read_npy_int_1d(_npy(vals, descr, version)) == vals


def test_read_npy_matches_numpy_if_available(tmp_path):
    np = pytest.importorskip("numpy")
    p = tmp_path / "x.npy"
    vals = [3, 9, 11373, 248043]
    np.save(p, np.asarray(vals, dtype=np.int32))
    assert M.load_mask_npy(str(p)) == vals


def test_bad_inputs():
    with pytest.raises(M.MaskFormatError):
        M.read_npy_int_1d(b"notnpy")
    bad = _npy([1, 2]).replace(b"(2,)", b"(1, 2)")
    with pytest.raises(M.MaskFormatError):
        M.read_npy_int_1d(bad)


def test_sha_verification(tmp_path):
    data = _npy([1, 2, 3])
    p = tmp_path / "ja.npy"
    p.write_bytes(data)
    good = hashlib.sha256(data).hexdigest()
    assert M.load_mask_npy(str(p), good) == [1, 2, 3]
    with pytest.raises(M.MaskFormatError):
        M.load_mask_npy(str(p), "0" * 64)


def test_validate_and_allowed():
    assert M.validate_banned([5, 1, 5, 3], 10, never_ban=[3]) == [1, 5]
    with pytest.raises(M.MaskFormatError):
        M.validate_banned([10], 10)
    with pytest.raises(M.MaskFormatError):
        M.validate_banned(range(4), 4)
    assert M.to_allowed([1, 3], 5) == [0, 2, 4]


def test_locale_alias():
    assert M.mask_name("zh-Hant") == "zh-TW"
    assert M.mask_name("ja") == "ja"


def test_bundled_ja_mask():
    m = M.load_bundled_mask("ja")
    assert m.sha256 == M.KNOWN_MASK_SHA256["ja"]
    assert len(m.banned) == M.KNOWN_MASK_SIZES["ja"] == 24795
    assert list(m.banned) == sorted(set(m.banned))
    assert m.banned[0] == 95814 and m.banned[-1] == 247802
    with open(os.path.join(M.bundled_mask_dir(), "ja.npy.sha256")) as f:
        assert f.read().split()[0] == m.sha256


def test_no_bundled_mask_for_other_locales():
    for loc in ("ko", "zh-Hant", "ar"):
        with pytest.raises(M.MaskFormatError):
            M.load_bundled_mask(loc)
