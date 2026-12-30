"""Tokenizer: identifier splitting, path handling, keyword-preserving stopword filter."""

from __future__ import annotations

import pytest

from cache_aware_context.retrieval.tokenizer import CODE_KEYWORDS, ENGLISH_STOPWORDS, Tokenizer, split_identifier


@pytest.mark.parametrize("raw, expected", [
    ("HTTPServer", ["http", "server"]),
    ("XMLHttpRequest", ["xml", "http", "request"]),
    ("readFile", ["read", "file"]),
    ("PascalCase", ["pascal", "case"]),
    ("snake_case", ["snake", "case"]),
    ("__init__", ["init"]),
    ("utf8", ["utf", "8"]),
    ("glm5_4", ["glm", "5", "4"]),
    ("sha256", ["sha", "256"]),
    ("simple", ["simple"]),
    ("v2", ["v", "2"]),
])
def test_split_identifier(raw, expected):
    assert split_identifier(raw) == expected


def test_tokenize_keeps_whole_identifier_and_sub_tokens():
    tokens = Tokenizer().tokenize("readFile(path)")
    assert tokens == ["readfile", "read", "file", "path"]


def test_paths_dots_and_operators_split_naturally():
    tokens = Tokenizer().tokenize("agent/turn_usage.py:42 -> D:\\src\\pkg\\x.md")
    for expected in ("agent", "turn_usage", "turn", "usage", "py", "42", "src", "pkg", "md"):
        assert expected in tokens
    assert ":" not in tokens and "\\" not in tokens


def test_consecutive_duplicates_collapse_within_one_identifier():
    assert Tokenizer().tokenize("simple_simple") == ["simple_simple", "simple"]  # whole id + sub-tokens
    assert Tokenizer().tokenize("init __init__") == ["init", "init"]  # collapse is per identifier, not across


def test_code_mode_preserves_keywords_and_drops_filler():
    tokens = Tokenizer(mode="code").tokenize("the model is not reading the file and returns it")
    for keyword in ("is", "not", "and", "returns"):
        assert keyword in tokens
    assert "the" not in tokens and "it" not in tokens


def test_text_mode_drops_every_stopword():
    tokens = Tokenizer(mode="text").tokenize("if x is not None and y is not in the list")
    assert tokens == ["x", "none", "y", "list"]  # 'none' is a code keyword, not an English stopword


def test_stopwords_can_be_disabled_or_customised():
    assert Tokenizer(stopwords=[]).tokenize("the model is not reading") == ["the", "model", "is", "not", "reading"]
    assert Tokenizer(stopwords=["model"]).tokenize("the model is reading") == ["the", "is", "reading"]


def test_keyword_list_overlaps_english_stopwords_on_purpose():
    assert CODE_KEYWORDS & ENGLISH_STOPWORDS  # 'if', 'else', 'for', 'in', 'is', 'and', 'or', 'not', 'from', 'with' ...
    assert {"def", "class", "return", "import", "lambda", "fn", "struct", "select", "echo"} <= CODE_KEYWORDS


def test_terms_are_frequencies():
    assert Tokenizer().terms("x x y") == {"x": 2, "y": 1}
    assert Tokenizer().terms("") == {}


def test_mode_override_and_validation():
    tok = Tokenizer(mode="text")
    assert "if" in tok.tokenize("if x", mode="code")
    with pytest.raises(ValueError):
        Tokenizer(mode="nonsense")
    with pytest.raises(ValueError):
        Tokenizer().tokenize("x", mode="nonsense")


def test_deterministic_and_order_preserved():
    text = "def compute_hash(self, value: bytes) -> str: return hashlib.sha1(value).hexdigest()"
    assert Tokenizer().tokenize(text) == Tokenizer().tokenize(text)
    assert Tokenizer().tokenize("b c") == ["b", "c"]
