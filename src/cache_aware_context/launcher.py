"""Windows Desktop shortcut for the HUD — zero third-party packages (PowerShell + ``WScript.Shell`` COM).

``cache-aware-context install-shortcut [--port 8765]`` creates ``Cache-Aware Context HUD.lnk`` on the *real*
Desktop folder (resolved by Windows, so profile folder redirection is honoured) pointing at the project's
``.venv\\Scripts\\pythonw.exe`` with ``-m cache_aware_context dashboard --open --port <port>`` and the project
root as working directory. Double-clicking it starts the HUD with **no console window**; if the HUD is already
running the launcher just opens the browser (single-instance probe in ``dashboard.run``). Every path is passed
to PowerShell through environment variables — nothing user-specific lives in source code.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

SHORTCUT_NAME = "Cache-Aware Context HUD.lnk"
SHORTCUT_DESCRIPTION = "Cache-Aware Context live HUD (local, loopback only)"
POWERSHELL_TIMEOUT_S = 30.0

#: ``$env:CAC_HUD_*`` carry every path; the script itself contains no machine-specific value.
SHORTCUT_SCRIPT = """$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$lnk = $shell.CreateShortcut($env:CAC_HUD_LNK)
$lnk.TargetPath = $env:CAC_HUD_TARGET
$lnk.Arguments = $env:CAC_HUD_ARGS
$lnk.WorkingDirectory = $env:CAC_HUD_WORKDIR
$lnk.IconLocation = $env:CAC_HUD_ICON
$lnk.Description = $env:CAC_HUD_DESC
$lnk.WindowStyle = 7
$lnk.Save()
Write-Output $env:CAC_HUD_LNK
"""


class ShortcutError(RuntimeError):
    """The shortcut could not be created (non-Windows host, missing pythonw, PowerShell failure)."""


def project_root() -> Path:
    """The project owning the running interpreter's venv (``sys.prefix`` = ``<repo>/.venv``); cwd as fallback."""
    prefix = Path(sys.prefix).resolve()
    root = prefix.parent
    if (root / "pyproject.toml").exists():
        return root
    cwd = Path.cwd().resolve()
    return cwd if (cwd / "pyproject.toml").exists() else root


def pythonw_path() -> Path | None:
    """``pythonw.exe`` next to the running interpreter (the project venv), if present."""
    candidate = Path(sys.executable).with_name("pythonw.exe")
    return candidate if candidate.exists() else None


def desktop_folder(*, runner: Callable[..., subprocess.CompletedProcess] | None = None) -> Path:
    """The real Desktop directory (Windows may redirect it); ``~/Desktop`` if the query fails."""
    run = runner or subprocess.run
    try:
        proc = run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                    "[Environment]::GetFolderPath('Desktop')"], shell=False, capture_output=True, text=True, timeout=15)
        folder = (proc.stdout or "").strip().splitlines()
        if proc.returncode == 0 and folder and folder[0].strip():
            return Path(folder[0].strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return Path.home() / "Desktop"


def shortcut_arguments(*, port: int = 8765) -> str:
    return f"-m cache_aware_context dashboard --open --port {int(port)}"


def shortcut_icon(repo_root: str | Path, target: Path) -> str:
    """``<repo>\\docs\\assets\\app-icon.ico,0`` when the app icon exists (``build-icon``), else the interpreter's own icon."""
    icon = Path(repo_root).resolve() / "docs" / "assets" / "app-icon.ico"
    return f"{icon},0" if icon.is_file() else f"{Path(target).resolve()},0"


def shortcut_environment(lnk: Path, target: Path, arguments: str, working_dir: Path, *, icon: str | None = None) -> dict[str, str]:
    return {
        **os.environ,
        "CAC_HUD_LNK": str(lnk),
        "CAC_HUD_TARGET": str(target),
        "CAC_HUD_ARGS": arguments,
        "CAC_HUD_WORKDIR": str(working_dir),
        "CAC_HUD_ICON": icon or f"{target},0",
        "CAC_HUD_DESC": SHORTCUT_DESCRIPTION,
    }


def install_shortcut(*, port: int = 8765, desktop: str | Path | None = None, repo_root: str | Path | None = None,
                     pythonw: str | Path | None = None, runner: Callable[..., subprocess.CompletedProcess] | None = None) -> Path:
    """Create (or overwrite) the Desktop shortcut and return its path. Windows only."""
    if sys.platform != "win32":
        raise ShortcutError("Desktop shortcuts (.lnk) are Windows-only")
    run = runner or subprocess.run
    root = Path(repo_root).resolve() if repo_root else project_root()
    target = Path(pythonw).resolve() if pythonw else pythonw_path()
    if target is None or not Path(target).exists():
        raise ShortcutError("pythonw.exe not found next to the running interpreter (create the project .venv first)")
    folder = Path(desktop) if desktop else desktop_folder(runner=run)
    folder.mkdir(parents=True, exist_ok=True)
    lnk = folder / SHORTCUT_NAME
    try:
        proc = run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", SHORTCUT_SCRIPT], shell=False,
                   capture_output=True, text=True, timeout=POWERSHELL_TIMEOUT_S,
                   env=shortcut_environment(lnk, Path(target), shortcut_arguments(port=port), root, icon=shortcut_icon(root, Path(target))))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ShortcutError(f"PowerShell shortcut creation failed: {exc}") from exc
    if proc.returncode != 0 or not lnk.exists():
        raise ShortcutError((proc.stderr or proc.stdout or "PowerShell did not create the shortcut").strip())
    return lnk
