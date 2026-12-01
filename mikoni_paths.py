"""Filesystem locations used by Mikoni's local, persistent data."""

from __future__ import annotations

import os
from pathlib import Path


class DataDirectoryError(RuntimeError):
    """Raised when Mikoni cannot determine a writable data directory."""


def get_data_dir() -> Path:
    """Return the configured data directory without creating it."""
    configured = os.environ.get("MIKONI_DATA_DIR", "").strip()
    if configured:
        path = Path(os.path.expandvars(configured)).expanduser()
        if not path.is_absolute():
            raise DataDirectoryError("MIKONI_DATA_DIR must be an absolute path")
        return path

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data).expanduser() / "Mikoni" / "data"

    try:
        home = Path.home()
    except RuntimeError as error:
        raise DataDirectoryError(
            "Cannot determine a user directory; set MIKONI_DATA_DIR"
        ) from error
    return home / "AppData" / "Local" / "Mikoni" / "data"
