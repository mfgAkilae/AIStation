"""Pure-Python stdlib icon renderer for AI Station (SVG, PNG, ICO, Web App Manifest).

Single source of truth matching the dashboard topbar brand mark (`#ab9bff` rounded
square with the `#18142e` twin-chevron mark), used at build time (`make_icon.py`
for Windows `.ico`, Inno Setup installer, and Linux AppImage `.png`) and at runtime
by the local HTTP server (`/favicon.ico`, `/favicon-*.png`, `/favicon.svg`,
`/manifest.webmanifest`) so Chromium/Edge `--app` windows show the proper taskbar
and titlebar icon.
"""

from __future__ import annotations

import functools
import json
import math
import struct
import zlib
from pathlib import Path

BRAND_BG = (171, 155, 255)   # #ab9bff
BRAND_FG = (24, 20, 46)      # #18142e
THEME_BG = "#0e0f15"

_CHEVRON_SEGMENTS: tuple[tuple[float, float, float, float], ...] = (
    (5.0, 26.0, 18.0, 7.0),
    (18.0, 7.0, 31.0, 26.0),
    (13.0, 26.0, 18.0, 18.0),
    (18.0, 18.0, 23.0, 26.0),
)

_SVG_BYTES = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" fill="none">'
    b'<rect width="36" height="36" rx="10" fill="#ab9bff"/>'
    b'<path d="M5 26 18 7l13 19M13 26l5-8 5 8" stroke="#18142e" '
    b'stroke-width="3.3" stroke-linejoin="round" stroke-linecap="round"/>'
    b"</svg>\n"
)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def _encode_png(width: int, height: int, rgba: bytearray) -> bytes:
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(rgba[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _png_chunk(b"IEND", b"")
    )


def _dist_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def render_icon(size: int) -> bytearray:
    """Render an anti-aliased RGBA buffer (`size` x `size`) of the AI Station brand mark."""
    if size < 1:
        raise ValueError(f"icon size must be positive, got {size}")
    buf = bytearray(size * size * 4)
    # Tiny 0.75-unit optical pad in 36x36 SVG space so rounded edges stay crisp and unclipped.
    pad = 0.75
    span = 36.0 + 2.0 * pad
    scale = span / size
    px_per_unit = size / span
    half_box = 18.0
    rx = 10.0
    half_stroke = 3.3 / 2.0

    bg_r, bg_g, bg_b = BRAND_BG
    fg_r, fg_g, fg_b = BRAND_FG
    dr, dg, db = fg_r - bg_r, fg_g - bg_g, fg_b - bg_b

    for y in range(size):
        uy = (y + 0.5) * scale - pad
        qy = abs(uy - half_box) - (half_box - rx)
        row_off = y * size * 4
        for x in range(size):
            ux = (x + 0.5) * scale - pad
            qx = abs(ux - half_box) - (half_box - rx)
            sdf_tile = (math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - rx) * px_per_unit
            alpha = max(0.0, min(1.0, 0.5 - sdf_tile))
            if alpha <= 0.0:
                continue

            d = min(_dist_seg(ux, uy, ax, ay, bx, by) for ax, ay, bx, by in _CHEVRON_SEGMENTS)
            sdf_stroke = (d - half_stroke) * px_per_unit
            fg = max(0.0, min(1.0, 0.5 - sdf_stroke))

            idx = row_off + x * 4
            buf[idx] = int(round(bg_r + dr * fg))
            buf[idx + 1] = int(round(bg_g + dg * fg))
            buf[idx + 2] = int(round(bg_b + db * fg))
            buf[idx + 3] = int(round(alpha * 255))
    return buf


@functools.lru_cache(maxsize=16)
def render(size: int = 256) -> bytes:
    """Return cached PNG bytes for an icon of `size`x`size` pixels."""
    return _encode_png(size, size, render_icon(size))


@functools.lru_cache(maxsize=1)
def render_ico() -> bytes:
    """Return cached multi-resolution Windows `.ico` bytes (256..16 px)."""
    sizes = (256, 128, 64, 48, 32, 16)
    images = [render(s) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    entries = bytearray()
    offset = 6 + 16 * len(sizes)
    for s, img in zip(sizes, images):
        w = 0 if s >= 256 else s
        entries.extend(struct.pack("<BBBBHHII", w, w, 0, 0, 1, 32, len(img), offset))
        offset += len(img)
    return header + bytes(entries) + b"".join(images)


def render_svg() -> bytes:
    """Return exact SVG bytes matching the dashboard topbar brand mark."""
    return _SVG_BYTES


@functools.lru_cache(maxsize=1)
def web_manifest() -> bytes:
    """Return web app manifest JSON bytes for Chromium/Edge `--app` windows."""
    payload = {
        "name": "AI Station",
        "short_name": "AI Station",
        "start_url": "/",
        "display": "standalone",
        "background_color": THEME_BG,
        "theme_color": THEME_BG,
        "icons": [
            {"src": "/favicon-32.png?v=2", "sizes": "32x32", "type": "image/png"},
            {"src": "/favicon-48.png?v=2", "sizes": "48x48", "type": "image/png"},
            {"src": "/favicon-64.png?v=2", "sizes": "64x64", "type": "image/png"},
            {"src": "/favicon-256.png?v=2", "sizes": "256x256", "type": "image/png"},
            {"src": "/favicon.svg?v=2", "sizes": "any", "type": "image/svg+xml"},
        ],
    }
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def build_icons(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "ai-station.png"
    ico_path = out_dir / "ai-station.ico"
    png_path.write_bytes(render(256))
    ico_path.write_bytes(render_ico())
    return ico_path, png_path
