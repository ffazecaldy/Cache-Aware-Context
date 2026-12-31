"""Multi-resolution Windows ``.ico`` from a PNG — no third-party packages.

Resizing uses Windows' built-in GDI+ (``System.Drawing`` through PowerShell): high-quality bicubic into a
32-bpp ARGB bitmap, so an RGBA source keeps full alpha. Packing is pure standard library (``struct``): the
PNG frames go untouched into a classic ICO container (``ICONDIR`` + one ``ICONDIRENTRY`` per frame + the PNG
bytes), which every Windows shell reads without colour degradation.

``build_ico(source, target)`` is the whole pipeline; ``cache-aware-context build-icon`` runs it.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

ICO_SIZES: tuple[int, ...] = (256, 64, 48, 32, 16)
DEFAULT_INSET = 0.12        # fraction of the source side trimmed on each edge before resizing (icon padding)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
POWERSHELL_TIMEOUT_S = 60.0


class IconBuildError(RuntimeError):
    """The icon could not be built (not Windows, source not a PNG, PowerShell/GDI+ failure)."""


RESIZE_SCRIPT = """$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$src = [System.Drawing.Image]::FromFile($env:CAC_ICON_SRC)
try {
  $side = [Math]::Min($src.Width, $src.Height)
  $inset = [double]$env:CAC_ICON_INSET
  $crop = [int]($side * (1.0 - 2.0 * $inset))
  $x0 = [int](($src.Width - $crop) / 2)
  $y0 = [int](($src.Height - $crop) / 2)
  foreach ($item in ($env:CAC_ICON_SIZES -split ',')) {
    $size = [int]$item
    $bmp = New-Object System.Drawing.Bitmap($size, $size, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    try {
      $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
      $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
      $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
      $g.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality
      $g.Clear([System.Drawing.Color]::Transparent)
      $dest = New-Object System.Drawing.Rectangle(0, 0, $size, $size)
      $g.DrawImage($src, $dest, $x0, $y0, $crop, $crop, [System.Drawing.GraphicsUnit]::Pixel)
    } finally { $g.Dispose() }
    $out = Join-Path $env:CAC_ICON_OUT ("frame-" + $size + ".png")
    $bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    Write-Output $out
  }
} finally { $src.Dispose() }
"""


def png_size(data: bytes) -> tuple[int, int]:
    """(width, height) of a PNG byte string (IHDR), validating the signature."""
    if len(data) < 24 or data[:8] != PNG_SIGNATURE:
        raise IconBuildError("not a PNG file")
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def pack_ico(frames: Mapping[int, bytes]) -> bytes:
    """Pack ``{size: png_bytes}`` into a multi-image ICO (PNG frames, 32-bpp entries). Largest frame first."""
    if not frames:
        raise IconBuildError("no frames to pack")
    sizes = sorted(frames, reverse=True)
    header = struct.pack("<HHH", 0, 1, len(sizes))  # reserved=0, type=1 (icon), count
    entries = b""
    blob = b""
    offset = 6 + 16 * len(sizes)
    for size in sizes:
        data = bytes(frames[size])
        width, height = png_size(data)
        if width != size or height != size:
            raise IconBuildError(f"frame {size} is {width}x{height}")
        entries += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
        blob += data
    return header + entries + blob


def parse_ico(data: bytes) -> list[dict]:
    """Inspect an ICO container: one dict per frame (size, offset, byte length, embedded format)."""
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    if (reserved, kind) != (0, 1):
        raise IconBuildError("not an ICO container")
    frames = []
    for index in range(count):
        width, height, _colors, _reserved, planes, bits, length, offset = struct.unpack("<BBBBHHII", data[6 + 16 * index: 22 + 16 * index])
        payload = data[offset: offset + length]
        frames.append({"size": width or 256, "offset": offset, "bytes": length, "planes": planes, "bpp": bits,
                       "format": "png" if payload[:8] == PNG_SIGNATURE else "bmp"})
    return frames


def resize_frames(source: Path, *, sizes: Sequence[int] = ICO_SIZES, inset: float = DEFAULT_INSET, workdir: Path | None = None,
                  runner=None) -> dict[int, bytes]:
    """Resize ``source`` to each size with GDI+ (Windows only) and return ``{size: png_bytes}``."""
    if sys.platform != "win32":
        raise IconBuildError("icon resizing uses Windows System.Drawing (GDI+); run it on Windows")
    run = runner or subprocess.run
    workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="cac-icon-"))
    workdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CAC_ICON_SRC": str(source), "CAC_ICON_OUT": str(workdir),
           "CAC_ICON_SIZES": ",".join(str(int(s)) for s in sizes), "CAC_ICON_INSET": repr(float(inset))}
    try:
        proc = run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", RESIZE_SCRIPT], shell=False,
                   capture_output=True, text=True, timeout=POWERSHELL_TIMEOUT_S, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise IconBuildError(f"GDI+ resize failed: {exc}") from exc
    if proc.returncode != 0:
        raise IconBuildError((proc.stderr or proc.stdout or "GDI+ resize failed").strip())
    frames: dict[int, bytes] = {}
    for size in sizes:
        frame_file = workdir / f"frame-{int(size)}.png"
        if not frame_file.exists():
            raise IconBuildError(f"GDI+ did not produce frame-{size}.png")
        frames[int(size)] = frame_file.read_bytes()
    return frames


def build_ico(source: str | Path, target: str | Path, *, sizes: Sequence[int] = ICO_SIZES, inset: float = DEFAULT_INSET,
              runner=None) -> dict:
    """Build a multi-size ``.ico`` at ``target`` from the PNG ``source``. Returns a report (bytes, per-frame sizes)."""
    source, target = Path(source), Path(target)
    png_size(source.read_bytes())  # validates the PNG signature early
    frames = resize_frames(source, sizes=sizes, inset=inset, runner=runner)
    payload = pack_ico(frames)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return {"target": str(target), "bytes": len(payload), "source": str(source),
            "frames": {size: len(data) for size, data in sorted(frames.items(), reverse=True)}}
