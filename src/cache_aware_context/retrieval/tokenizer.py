"""Code & technical-text tokenizer shared by BM25 and the hashed embedder.

Design: every alphanumeric/underscore run is a token; identifiers are additionally split on
camelCase / PascalCase / acronym boundaries and letter<->digit transitions so code retrieval works
far better than whitespace splitting, while the whole identifier is kept as a token too (exact
matches on tool names such as ``read_file`` still hit). Path separators, dots and operators split
naturally because they are not part of a token.

Stopwords: a small English list, applied by *mode*. ``"code"`` (the default) never drops a token that
is a programming keyword (``if``, ``else``, ``for``, ``in``, ``is``, ``and``, ``or``, ``not``,
``from``, ``with``, ``return``, ``class``, ``def`` … overlap the English list by accident);
``"text"`` drops every stopword. ``stopwords=set()`` disables filtering. Deterministic.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from .. import _native

_TOKEN = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_ACRONYM = re.compile(r"([A-Z]+)([A-Z][a-z])")  # HTTPServer -> HTTP Server
_CAMEL_LOWER_UPPER = re.compile(r"([a-z0-9])([A-Z])")  # readFile -> read File
_LETTER_DIGIT = re.compile(r"([A-Za-z])([0-9])")  # utf8 -> utf 8
_DIGIT_LETTER = re.compile(r"([0-9])([A-Za-z])")  # md5 -> md 5

MODE_CODE = "code"
MODE_TEXT = "text"

ENGLISH_STOPWORDS = frozenset(
    "a an the and or of to in on at by for with from as is are be this that these those it its into "
    "than then there here was were will would can could should have has had do does did not no yes "
    "you your we they he she i me my our us them their but so if else while".split()
)

#: Programming keywords that must survive the stopword filter in code mode.
CODE_KEYWORDS = frozenset(
    # Python
    "false none true and as assert async await break class continue def del elif else except finally for "
    "from global if import in is lambda nonlocal not or pass raise return try while with yield self cls "
    # JS / TS
    "const let var new this typeof instanceof of export import default extends constructor null undefined "
    "function return switch case catch throw try finally do void enum interface type implements "
    # Rust
    "fn pub struct impl use mod match where trait mut ref move unsafe dyn async await loop "
    # Go / Java / C
    "func package go chan defer map range select type interface throws throw static public private protected "
    "virtual override namespace using template typename struct class union enum extern inline signed unsigned "
    "long short int float double char bool void auto register volatile goto sizeof "
    # SQL
    "select insert update delete join inner left right outer on group order having limit offset values set "
    "create drop alter table index view distinct union all as and or not null is in exists between like "
    # Shell
    "echo exit then fi done case esac esac local export source alias set unset trap read test".split()
)


def split_identifier(raw: str) -> list[str]:
    """Split one identifier run into lowercased sub-tokens (camel, acronym, digit boundaries)."""
    s = _CAMEL_ACRONYM.sub(r"\1 \2", raw)
    s = _CAMEL_LOWER_UPPER.sub(r"\1 \2", s)
    s = _LETTER_DIGIT.sub(r"\1 \2", s)
    s = _DIGIT_LETTER.sub(r"\1 \2", s)
    return [part.lower() for part in s.replace("_", " ").split()]


class Tokenizer:
    """Deterministic code-aware tokenizer with a keyword-preserving stopword filter."""

    def __init__(self, *, stopwords: Iterable[str] | None = None, mode: str = MODE_CODE):
        if mode not in (MODE_CODE, MODE_TEXT):
            raise ValueError(f"mode must be '{MODE_CODE}' or '{MODE_TEXT}', got {mode!r}")
        self.mode = mode
        self.stopwords = ENGLISH_STOPWORDS if stopwords is None else frozenset(w.lower() for w in stopwords)

    def _keep(self, token: str, mode: str) -> bool:
        if token not in self.stopwords:
            return True
        return mode != MODE_TEXT and token in CODE_KEYWORDS

    def tokenize(self, text: str, *, mode: str | None = None) -> list[str]:
        """Ordered token list; ``mode`` overrides the tokenizer default for this text."""
        mode = mode or self.mode
        if mode not in (MODE_CODE, MODE_TEXT):
            raise ValueError(f"mode must be '{MODE_CODE}' or '{MODE_TEXT}', got {mode!r}")
        if mode == MODE_CODE and _native.rust is not None and self.stopwords == ENGLISH_STOPWORDS:  # zero-regex native splitter, parity-tested (built-in stopword list only)
            return _native.tokenize_code(text)
        out: list[str] = []
        for raw in _TOKEN.findall(text):
            whole = raw.strip("_").lower()
            parts = split_identifier(raw)
            tokens = [whole] + parts if parts != [whole] else parts
            previous = None
            for token in tokens:
                if not token or token == previous:
                    continue
                previous = token
                if self._keep(token, mode):
                    out.append(token)
        return out

    def terms(self, text: str, *, mode: str | None = None) -> dict[str, int]:
        """Term -> frequency map used by the inverted index."""
        return dict(Counter(self.tokenize(text, mode=mode)))
