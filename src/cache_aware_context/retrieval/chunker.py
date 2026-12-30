"""Structure-aware chunker for Markdown, code and plain text.

Every chunk keeps its source ``path`` and 1-based inclusive ``start_line``/``end_line`` so a hit can
be cited exactly, a ``content_hash`` (sha1 of the text) for deduplication, and a ``language``/``kind``
that drives tokenizer stopword behaviour. ``doc_id`` embeds path, range and a hash prefix: re-indexing
an unchanged file is a no-op, a changed block gets a new id (the engine drops stale ids by path).

Markdown  → by ATX headings, with a ``Parent / Child`` breadcrumb prepended to each chunk's text.
Code      → by top-level ``def`` / ``class`` / ``function`` / ``fn`` / ``struct`` … boundaries; a nested
            definition (deeper indentation) stays inside its parent block; the file preamble (imports,
            module docstring) is its own chunk. Oversized blocks are windowed by lines with overlap,
            and the direct children of an oversized block (a big class) become chunks too.
Text      → paragraph windows with line overlap.
A single line longer than ``max_chars`` (minified files, huge tables) is split into character units.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

LANGUAGE_BY_EXT = {
    ".py": "python", ".pyi": "python", ".md": "markdown", ".markdown": "markdown", ".rst": "text", ".txt": "text",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini", ".cfg": "ini",
    ".java": "java", ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp", ".cs": "csharp",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".php": "php", ".sh": "shell", ".bash": "shell", ".ps1": "powershell",
    ".sql": "sql", ".html": "html", ".css": "css", ".xml": "xml", ".lua": "lua", ".swift": "swift", ".kt": "kotlin",
    ".scala": "scala", ".dart": "dart", ".tex": "latex", ".org": "text", ".adoc": "text",
}
TEXT_KINDS = {"markdown": "markdown", "text": "text"}

DEFAULT_INCLUDES = tuple(sorted(LANGUAGE_BY_EXT))
DEFAULT_EXCLUDES = (
    ".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build", "target", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".idea", ".vscode", ".hermes", "*.db", "*.sqlite*", "*.pyc", "*.png",
    "*.jpg", "*.jpeg", "*.gif", "*.webp", "*.zip", "*.pdf", ".env*", "*.egg-info",
)

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BLOCK_START = re.compile(
    r"^(?P<indent>\s*)(?:"
    r"export\s+)?(?:default\s+)?(?:async\s+)?(?:"
    r"def\b|class\b|function\b|fn\b|struct\b|impl\b|trait\b|mod\b|func\b|interface\b|"
    r"const\s+[A-Za-z_$][\w$]*\s*=\s*(?:async\s*)?\(|"
    r"public\s+(?:static\s+)?(?:final\s+)?(?:class|interface|enum|record)\b|"
    r"type\s+[A-Za-z_][\w]*\s*(?:struct\b|interface\b|\{)"
    r")"
)


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


@dataclass(frozen=True, slots=True)
class Chunk:
    doc_id: str
    text: str
    path: str
    start_line: int
    end_line: int
    language: str
    kind: str
    content_hash: str
    heading: str = ""
    updated_at: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def short_path(self) -> str:
        return self.path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _make_chunk(text: str, start: int, end: int, *, path: str, language: str, kind: str, heading: str = "") -> Chunk:
    """``start``/``end`` are 0-based, end-exclusive line indexes; stored lines are 1-based inclusive."""
    digest = content_hash(text)
    return Chunk(
        doc_id=f"{path}::{start + 1}-{end}::{digest[:10]}",
        text=text, path=path, start_line=start + 1, end_line=end, language=language, kind=kind,
        content_hash=digest, heading=heading,
    )


def _window_lines(lines: Sequence[str], start: int, end: int, *, max_chars: int, overlap_lines: int) -> list[tuple[str, int, int]]:
    """Greedy ``(text, start, end)`` windows under ``max_chars`` (0-based, end-exclusive line indexes).

    ``overlap_lines`` lines are carried into the next window. A line longer than ``max_chars`` is split
    into character units that all keep the line's index.
    """
    units: list[tuple[str, int]] = []
    for index in range(start, end):
        line = lines[index]
        if len(line) > max_chars:
            units.extend((line[offset:offset + max_chars], index) for offset in range(0, len(line), max_chars))
        else:
            units.append((line, index))
    windows: list[tuple[str, int, int]] = []
    cursor = 0
    while cursor < len(units):
        size, stop = 0, cursor
        while stop < len(units):
            added = len(units[stop][0])
            if size + added > max_chars and stop > cursor:
                break
            size += added
            stop += 1
        text = "".join(unit for unit, _ in units[cursor:stop])
        windows.append((text, units[cursor][1], units[stop - 1][1] + 1))
        if stop >= len(units):
            break
        cursor = max(stop - max(0, overlap_lines), cursor + 1)
    return windows


def _merge(previous: Chunk, extra_text: str, end: int) -> Chunk:
    """Append ``extra_text`` to a chunk (small pieces are merged forward); hash and id are recomputed."""
    text = previous.text + extra_text
    return Chunk(**{**previous.as_dict(), "text": text, "end_line": end, "content_hash": content_hash(text),
                    "doc_id": f"{previous.path}::{previous.start_line}-{end}::{content_hash(text)[:10]}"})


class Chunker:
    def __init__(self, *, max_chars: int = 1800, min_chars: int = 80, overlap_lines: int = 3):
        self.max_chars = int(max_chars)
        self.min_chars = int(min_chars)
        self.overlap_lines = int(overlap_lines)

    # -- dispatch ----------------------------------------------------------------------------

    def chunk_text(self, text: str, *, path: str, language: str | None = None) -> list[Chunk]:
        language = language or LANGUAGE_BY_EXT.get(Path(path).suffix.lower(), "text")
        if language == "markdown":
            return self.chunk_markdown(text, path=path)
        if language in TEXT_KINDS:
            return self._chunk_plain(text, path=path, language=language, kind="text")
        return self.chunk_code(text, path=path, language=language)

    def chunk_file(self, path: str | Path) -> list[Chunk]:
        path = Path(path)
        raw = path.read_bytes()
        if b"\x00" in raw[:8192]:
            return []  # binary
        text = raw.decode("utf-8", errors="replace")
        return self.chunk_text(text, path=path.as_posix())

    def chunk_tree(self, root: str | Path, *, include: Iterable[str] = DEFAULT_INCLUDES,
                   exclude: Iterable[str] | Callable[[str], bool] = DEFAULT_EXCLUDES,
                   max_file_bytes: int = 2_000_000) -> list[Chunk]:
        """Index every included file under ``root`` (paths relative to ``root``, forward slashes)."""
        root = Path(root).resolve()
        includes = {ext.lower() for ext in include}
        excluded = set(exclude) if not callable(exclude) else None
        chunks: list[Chunk] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not self._excluded(d, excluded, exclude))
            for name in sorted(filenames):
                full = Path(dirpath) / name
                if Path(name).suffix.lower() not in includes or self._excluded(name, excluded, exclude):
                    continue
                try:
                    if full.stat().st_size > max_file_bytes:
                        continue
                    chunks.extend(self.chunk_file(full))
                except OSError:
                    continue
        return [Chunk(**{**c.as_dict(), "path": Path(c.path).resolve().relative_to(root).as_posix()}) for c in chunks]

    @staticmethod
    def _excluded(name: str, excluded: set[str] | None, exclude: Iterable[str] | Callable[[str], bool]) -> bool:
        from fnmatch import fnmatch
        if callable(exclude):
            return bool(exclude(name))
        return any(fnmatch(name, pattern) for pattern in (excluded or ()))

    # -- markdown ----------------------------------------------------------------------------

    def chunk_markdown(self, text: str, *, path: str) -> list[Chunk]:
        lines = text.splitlines(keepends=True)
        sections: list[tuple[int, int, str]] = []  # (start, end, breadcrumb)
        stack: list[tuple[int, str]] = []
        current_start: int | None = None
        current_heading = ""
        for index, line in enumerate(lines):
            match = _HEADING.match(line)
            if match:
                if current_start is not None:
                    sections.append((current_start, index, current_heading))
                level, title = len(match.group(1)), match.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                current_heading = " / ".join(t for _, t in stack)
                current_start = index
            elif current_start is None:
                current_start = index
        if current_start is not None:
            sections.append((current_start, len(lines), current_heading))
        chunks: list[Chunk] = []
        for start, end, heading in sections:
            body = "".join(lines[start:end])
            if not body.strip():
                continue
            pieces = [(body, start, end)] if len(body) <= self.max_chars else _window_lines(lines, start, end, max_chars=self.max_chars, overlap_lines=0)
            for piece_text, piece_start, piece_end in pieces:
                if not piece_text.strip():
                    continue
                if len(piece_text) < self.min_chars and chunks:
                    chunks[-1] = _merge(chunks[-1], piece_text, piece_end)
                    continue
                chunks.append(self._with_heading(_make_chunk(piece_text, piece_start, piece_end, path=path, language="markdown", kind="markdown", heading=heading), heading))
        return chunks

    def _with_heading(self, chunk: Chunk, heading: str) -> Chunk:
        """Prepend the breadcrumb to the indexed text (the hash/line range stay those of the body)."""
        if not heading:
            return chunk
        return Chunk(**{**chunk.as_dict(), "text": f"{heading}\n{chunk.text}"})

    # -- code ---------------------------------------------------------------------------------

    def chunk_code(self, text: str, *, path: str, language: str) -> list[Chunk]:
        lines = text.splitlines(keepends=True)
        starts: list[tuple[int, int]] = []  # (line index, indentation)
        for index, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith("#") or stripped.startswith("//"):
                continue
            match = _BLOCK_START.match(line)
            if match:
                starts.append((index, len(match.group("indent"))))
        if not starts:
            return self._chunk_plain(text, path=path, language=language, kind="code")
        # Chunk boundaries: blocks at the file's shallowest indentation. Direct children of an
        # oversized top-level block (a big class) are promoted so its methods become chunks too.
        top = min(indent for _, indent in starts)
        boundaries = {index for index, indent in starts if indent == top}
        for number, (start, indent) in enumerate(starts):
            if indent != top:
                continue
            end = len(lines)
            for next_start, next_indent in starts[number + 1:]:
                if next_indent <= indent:
                    end = next_start
                    break
            if sum(len(l) for l in lines[start:end]) > self.max_chars:
                child_indents = [i for s, i in starts if start < s < end and i > indent]
                if child_indents:
                    child = min(child_indents)
                    boundaries.update(s for s, i in starts if start < s < end and i == child)
        ordered = sorted(boundaries)
        chunks: list[Chunk] = []
        if ordered[0] > 0:
            preamble = "".join(lines[: ordered[0]])
            if len(preamble.strip()) >= self.min_chars:
                chunks.append(_make_chunk(preamble, 0, ordered[0], path=path, language=language, kind="code"))
        pending: list[Chunk] = []  # small blocks merged into the next sizeable one
        for number, start in enumerate(ordered):
            end = ordered[number + 1] if number + 1 < len(ordered) else len(lines)
            for text_piece, piece_start, piece_end in _window_lines(lines, start, end, max_chars=self.max_chars, overlap_lines=self.overlap_lines):
                piece = _make_chunk(text_piece, piece_start, piece_end, path=path, language=language, kind="code")
                if len(piece.text) < self.min_chars:
                    pending.append(piece)
                    continue
                if pending:
                    first = pending[0]
                    merged_text = "".join(p.text for p in pending) + piece.text
                    piece = Chunk(**{**piece.as_dict(), "text": merged_text, "start_line": first.start_line,
                                     "content_hash": content_hash(merged_text),
                                     "doc_id": f"{path}::{first.start_line}-{piece.end_line}::{content_hash(merged_text)[:10]}"})
                    pending = []
                chunks.append(piece)
        for piece in pending:  # trailing small blocks (e.g. a __main__ guard) stay as their own chunk
            if piece.text.strip():
                chunks.append(piece)
        return chunks

    # -- plain text --------------------------------------------------------------------------

    def _chunk_plain(self, text: str, *, path: str, language: str, kind: str) -> list[Chunk]:
        lines = text.splitlines(keepends=True)
        if not lines:
            return []
        chunks: list[Chunk] = []
        for piece_text, start, end in _window_lines(lines, 0, len(lines), max_chars=self.max_chars, overlap_lines=self.overlap_lines):
            piece = _make_chunk(piece_text, start, end, path=path, language=language, kind=kind)
            if len(piece.text) < self.min_chars and chunks:
                chunks[-1] = _merge(chunks[-1], piece.text, end)
                continue
            chunks.append(piece)
        return chunks


def dedupe_chunks(chunks: Iterable[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """Split ``chunks`` into (first-seen unique, duplicates) by ``content_hash``."""
    seen: set[str] = set()
    unique: list[Chunk] = []
    duplicates: list[Chunk] = []
    for chunk in chunks:
        if chunk.content_hash in seen:
            duplicates.append(chunk)
            continue
        seen.add(chunk.content_hash)
        unique.append(chunk)
    return unique, duplicates
