from thaki_lang_control import rules


def test_script_classes():
    assert rules.script("カ") == "kana" and rules.script("か") == "kana"
    assert rules.script("漢") == "han" and rules.script("한") == "hangul"
    assert rules.script("a") == "latin" and rules.script("1") is None and rules.script(" ") is None


def test_ja_rule():
    assert not rules.ja_banned_token("日本語")      # JIS kanji
    assert rules.ja_banned_token("这")               # Simplified-only, not in Shift_JIS
    assert rules.ja_banned_token("说话")
    assert not rules.ja_banned_token("这か")         # kana present -> allowed
    assert not rules.ja_banned_token("hello")
    assert not rules.ja_banned_token("\ufffd")       # byte fragment
    assert rules.ja_mask({0: "日本", 1: "这", 2: "abc", 3: "说"}) == [1, 3]


def test_bytelevel_decode(tmp_path):
    # "Ġ" is the byte-level symbol for a space; "è¿Ļ" encodes the UTF-8 bytes of "这".
    p = tmp_path / "vocab.json"
    p.write_text('{"a": 0, "Ġb": 1, "è¿Ļ": 2, "è¿": 3}', encoding="utf-8")
    v = rules.decode_bytelevel_vocab(str(p))
    assert v[0] == "a" and v[1] == " b" and v[2] == "这" and v[3] == "\ufffd"
    assert rules.ja_mask(v) == [2]
