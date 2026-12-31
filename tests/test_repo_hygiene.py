"""Hygiene guard: every git-tracked file (except this test) must stay free of local machine paths,
cloud-sync folder names, the local Hermes data directory, real session IDs, secrets and personal emails.

The repository is PUBLIC. This test is the automated form of the public-repo security rule in AGENTS.md.
It scans ``git ls-files`` from the repository root, so new files are covered automatically — if it
fails, sanitize the file, never exclude it.

``Bearer`` is only flagged when followed by a token-like value (16+ chars), so the header *template*
``f"Bearer {api_key}"`` in the embedder is fine while a pasted token is not.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()

PATTERNS: dict[str, re.Pattern[str]] = {
    "windows_user_path": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+", re.IGNORECASE),
    "cloud_sync_folder": re.compile(r"\bOneDrive\b", re.IGNORECASE),
    "hermes_data_dir": re.compile(r"AppData[\\/]+Local[\\/]+hermes", re.IGNORECASE),
    "real_session_id": re.compile(r"\blocal-[0-9a-f]{8,}\b"),
    "openai_like_key": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "bearer_token": re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b"),
    "private_key_block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "personal_email": re.compile(
        r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.(?:com|it|org|net|io|dev|me)\b"
    ),
}

BINARY_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".woff", ".woff2", ".ttf", ".zip", ".db"}
RUNTIME_ARTIFACT = re.compile(r"(\.(db|sqlite|sqlite3|log|pyc|pyo|lnk|exe)$|(^|/)\.venv/|(^|/)__pycache__/|(^|/)\.pytest_cache/|(^|/)\.env($|\.)|\.db-(wal|shm)$|(^|/)dist/)")


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"git ls-files unavailable: {exc}")
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def _is_binary(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        return b"\x00" in path.read_bytes()[:8192]
    except OSError:
        return True


@pytest.mark.parametrize("label", sorted(PATTERNS))
def test_pattern_matches_canary_and_ignores_placeholder(label):
    """Each pattern must catch a representative canary and must not fire on the approved placeholders."""
    pattern = PATTERNS[label]
    canaries = {
        "windows_user_path": r"C:" + "\\" + r"Users" + "\\" + "someone",
        "cloud_sync_folder": "One" + "Drive - Somebody",
        "hermes_data_dir": "AppData" + "\\" + "Local" + "\\" + "hermes",
        "real_session_id": "local-" + "0a1b2c3d4e5f",
        "openai_like_key": "sk-" + "abcdefghijklmnopqrst",
        "github_token": "ghp_" + "a" * 36,
        "google_api_key": "AIza" + "A" * 35,
        "aws_access_key": "AKIA" + "ABCDEFGHIJKLMNOP",
        "bearer_token": "Bearer " + "abcdefghijklmnopqrstuvwxyz",
        "private_key_block": "-----BEGIN " + "PRIVATE KEY-----",
        "personal_email": "someone" + "@" + "example" + ".com",
    }
    assert pattern.search(canaries[label]), f"{label} failed to catch its canary"
    for placeholder in ("<path-to-hermes-agent>", "$HERMES_HOME", "<REPO_ROOT>", "%LOCALAPPDATA%\\cache-aware-context",
                        "ffazecaldy@users.noreply.github.com", 'headers["Authorization"] = f"Bearer {self.api_key}"',
                        '"auth"] == "Bearer secret"', "installs/<install-id>/environments/<runtime-hash>/venv"):
        assert not pattern.search(placeholder), f"{label} fires on an approved placeholder: {placeholder}"


def test_tracked_files_are_free_of_local_paths_and_secrets():
    files = [p for p in tracked_files() if (REPO_ROOT / p).resolve() != SELF]
    assert files, "git ls-files returned nothing"
    violations: list[str] = []
    for rel in files:
        path = REPO_ROOT / rel
        if not path.is_file() or _is_binary(path):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{line}: {label}: {match.group(0)!r}")
    assert not violations, "Public-repo hygiene violations:\n  " + "\n  ".join(violations)


def test_no_runtime_artifacts_are_tracked():
    tracked = tracked_files()
    bad = [p for p in tracked if RUNTIME_ARTIFACT.search(p)]
    assert not bad, f"runtime artifacts tracked by git: {bad}"


def test_gitignore_covers_runtime_data_and_secrets():
    ignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in (".venv/", "__pycache__/", "*.db", "*.sqlite", ".env", ".env.*", "*.log", ".pytest_cache/", "*.lnk", "*.exe", "dist/"):
        assert entry in ignore, f".gitignore lacks {entry}"
