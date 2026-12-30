"""Runtime data locations.

The telemetry database is kept OUTSIDE any synced/source folder by default
(``%LOCALAPPDATA%\\cache-aware-context\\telemetry.db`` on Windows) so OneDrive / cloud sync
never fights SQLite file locks. Override with ``CACHE_AWARE_CONTEXT_DB=<path>``.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_DB = "CACHE_AWARE_CONTEXT_DB"
DATA_DIR_NAME = "cache-aware-context"
DB_FILE_NAME = "telemetry.db"


def default_data_dir() -> Path:
    """Platform user-data directory for this project (never inside a repo)."""
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / DATA_DIR_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / DATA_DIR_NAME
    return Path.home() / f".{DATA_DIR_NAME}"


def default_db_path() -> Path:
    """Telemetry DB path: ``CACHE_AWARE_CONTEXT_DB`` if set, else the platform default."""
    override = os.environ.get(ENV_DB)
    if override:
        return Path(override).expanduser()
    return default_data_dir() / DB_FILE_NAME
