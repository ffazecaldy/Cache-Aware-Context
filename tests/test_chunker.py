"""Chunker: markdown breadcrumbs, code block boundaries, overlap windows, dedup, tree walk."""

from __future__ import annotations

import pytest

from cache_aware_context.retrieval.chunker import (
    DEFAULT_EXCLUDES, LANGUAGE_BY_EXT, Chunk, Chunker, content_hash, dedupe_chunks,
)

CODE = '''"""Module docstring that is long enough to be its own chunk because it explains the design."""
import os
import hashlib


def outer(a):
    def inner():
        return a + 1
    return inner


class Foo:
    pass


if __name__ == "__main__":
    Foo()
'''


def _chunk(kind: str, text: str, path: str = "x", **kwargs) -> Chunk:
    return Chunk(doc_id=f"{path}::1-1::abc", text=text, path=path, start_line=1, end_line=1, language="text",
                 kind=kind, content_hash=content_hash(text), **kwargs)


def test_markdown_headings_produce_breadcrumbs_and_line_ranges():
    md = "# Guide\n\n" + "intro " * 30 + "\n\n## Install\n\n" + "pip install now please " * 8 + "\n\n## Usage\n\n### Report\n\n" + "run the report command " * 8 + "\n"
    chunks = Chunker().chunk_text(md, path="README.md")
    # sections: Guide (1-4); Install (5-8) absorbs the tiny "## Usage" section (9-10); Report (11-13)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 4), (5, 10), (11, 13)]
    assert [c.heading for c in chunks] == ["Guide", "Guide / Install", "Guide / Usage / Report"]
    assert all(c.kind == "markdown" and c.language == "markdown" and c.path == "README.md" for c in chunks)
    assert chunks[1].text.startswith("Guide / Install\n## Install")
    assert all(c.doc_id.startswith("README.md::") for c in chunks)


def test_markdown_large_section_is_windowed_and_tiny_sections_merge():
    md = "# A\n\n" + "alpha " * 400 + "\n\n## B\n\ntiny\n\n## C\n\n" + "gamma " * 400 + "\n"
    chunks = Chunker(max_chars=600).chunk_text(md, path="m.md")
    assert len(chunks) >= 4  # two 2400-char single lines are split into character units
    assert chunks[0].start_line == 1 and all(len(c.text) <= 600 + 60 for c in chunks)
    assert all(c.end_line <= 12 for c in chunks)
    merged = next(c for c in chunks if "tiny" in c.text)
    assert merged.heading == "A"  # the tiny '## B' section merged into its predecessor
    assert any(c.heading == "A / C" for c in chunks)


def test_code_top_level_blocks_and_nested_definitions():
    chunks = Chunker().chunk_code(CODE, path="x.py", language="python")
    ranges = [(c.start_line, c.end_line) for c in chunks]
    # line 1 docstring, 2-3 imports, 6-9 outer() (nested inner() stays inside), 12-13 class Foo, 16-17 main guard
    assert (6, 11) in ranges and (12, 17) in ranges
    assert len([r for r in ranges if 6 <= r[0] <= 11]) == 1  # inner() is NOT a separate chunk
    preamble = next(c for c in chunks if c.start_line == 1)
    assert preamble.end_line == 5 and "import os" in preamble.text and preamble.kind == "code" and preamble.language == "python"
    assert all(c.kind == "code" for c in chunks)


def test_code_big_class_promotes_methods_to_chunks():
    method = "    def method_{i}(self, x):\n        return x + {i}  # " + "padding " * 120 + "\n\n"
    big = "class Big:\n" + "".join(method.format(i=i) for i in range(3))
    chunks = Chunker().chunk_code(big, path="big.py", language="python")
    # class header line (too small on its own) merges with method_0 (lines 2-4); then method_1, method_2
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 4), (5, 7), (8, 10)]
    assert chunks[0].text.startswith("class Big:") and "def method_0" in chunks[0].text
    assert chunks[1].text.lstrip().startswith("def method_1") and chunks[2].text.lstrip().startswith("def method_2")


def test_code_block_larger_than_max_is_windowed_with_overlap():
    body = "def big():\n" + "".join(f"    value_{i} = compute({i})\n" for i in range(200))
    chunks = Chunker(max_chars=600, overlap_lines=3, min_chars=10).chunk_code(body, path="b.py", language="python")
    assert len(chunks) >= 3
    for previous, current in zip(chunks, chunks[1:]):
        assert current.start_line <= previous.end_line  # overlapping windows
        assert current.text.splitlines()[:3] == previous.text.splitlines()[-3:]
    assert all(c.kind == "code" for c in chunks)


def test_plain_text_paragraph_windows():
    text = "".join(f"paragraph {i} " * 20 + "\n\n" for i in range(10))
    chunks = Chunker(max_chars=400).chunk_text(text, path="notes.txt")
    assert len(chunks) >= 4 and all(c.kind == "text" and c.language == "text" for c in chunks)
    assert chunks[0].start_line == 1 and chunks[-1].end_line == text.count("\n")


def test_small_blocks_merge_into_the_next_chunk():
    code = "def a():\n    pass\n\ndef b():\n    " + "return " * 40 + "\n"
    chunks = Chunker().chunk_code(code, path="m.py", language="python")
    assert len(chunks) == 1 and chunks[0].start_line == 1 and "def a" in chunks[0].text and "def b" in chunks[0].text


def test_doc_id_is_stable_and_dedupe_works():
    chunker = Chunker()
    text = "# T\n\n" + "same content " * 20 + "\n"
    first, second = chunker.chunk_text(text, path="a.md"), chunker.chunk_text(text, path="b.md")
    assert first[0].content_hash == second[0].content_hash and first[0].doc_id != second[0].doc_id  # path in the id
    assert chunker.chunk_text(text, path="a.md")[0].doc_id == first[0].doc_id  # stable
    unique, duplicates = dedupe_chunks(first + second + first)
    assert [c.path for c in unique] == ["a.md"] and [c.path for c in duplicates] == ["b.md", "a.md"]
    other = chunker.chunk_text(text + "x", path="a.md")
    assert other[0].doc_id != first[0].doc_id  # content change -> new id


def test_language_detection_and_custom_override():
    chunker = Chunker()
    assert chunker.chunk_text("x", path="a.py")[0].language == "python"
    assert chunker.chunk_text("x", path="a.MD")[0].kind == "markdown"
    assert chunker.chunk_text("x", path="noext", language="rust")[0].language == "rust"
    assert ".py" in LANGUAGE_BY_EXT and ".venv" not in LANGUAGE_BY_EXT


def test_chunk_tree_filters_extensions_excludes_binaries_and_oversized_files(tmp_path, monkeypatch):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("import os\n\ndef f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "notes.md").write_text("# Notes\n\n" + "text " * 40 + "\n", encoding="utf-8")
    (tmp_path / "pkg" / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "pkg" / "binary.py").write_bytes(b"\x00\x00binary")
    (tmp_path / "pkg" / "huge.py").write_text("x = 1\n" * 300, encoding="utf-8")
    (tmp_path / "pkg" / ".venv").mkdir()
    (tmp_path / "pkg" / ".venv" / "lib.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "pkg" / "node_modules").mkdir()
    (tmp_path / "pkg" / "node_modules" / "i.js").write_text("const x = 1;\n", encoding="utf-8")
    (tmp_path / "pkg" / ".env").write_text("SECRET=1\n", encoding="utf-8")
    chunks = Chunker().chunk_tree(tmp_path, max_file_bytes=500)
    paths = sorted({c.path for c in chunks})
    assert paths == ["pkg/mod.py", "pkg/notes.md"]  # relative, forward slashes; png/binary/huge/.venv/node_modules skipped
    assert all(c.path.startswith("pkg/") for c in chunks)
    only_md = Chunker().chunk_tree(tmp_path, include=(".md",), exclude=())
    assert {c.path for c in only_md} == {"pkg/notes.md"}
    assert ".git" in DEFAULT_EXCLUDES and ".venv" in DEFAULT_EXCLUDES


def test_chunk_file_binary_returns_empty(tmp_path):
    target = tmp_path / "data.py"
    target.write_bytes(b"\x00\x01\x02")
    assert Chunker().chunk_file(target) == []
