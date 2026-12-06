"""Pure-Python stdlib icon generator for AI Station (.ico and .png, zero external dependencies)."""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path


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
    buf = bytearray(size * size * 4)
    cx = cy = (size - 1) / 2.0
    r_tile = size * 0.44
    r_corner = size * 0.12
    r_hex = size * 0.31
    verts = [
        (cx + r_hex * math.cos(math.radians(60 * k - 90)), cy + r_hex * math.sin(math.radians(60 * k - 90)))
        for k in range(6)
    ]
    stroke = max(1.3, size * 0.042)
    spoke = max(1.0, size * 0.028)
    core_r = size * 0.088

    for y in range(size):
        for x in range(size):
            qx = abs(x - cx) - (r_tile - r_corner)
            qy = abs(y - cy) - (r_tile - r_corner)
            sdf = math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r_corner
            alpha = max(0.0, min(1.0, 0.5 - sdf))
            if alpha <= 0.0:
                continue

            t = y / max(1, size - 1)
            r = int(11 + 10 * t)
            g = int(34 + 14 * t)
            b = int(46 + 16 * t)

            if -stroke * 0.9 < sdf < 0.5:
                r, g, b = 92, 200, 214

            d_hex = min(_dist_seg(x, y, verts[i][0], verts[i][1], verts[(i + 1) % 6][0], verts[(i + 1) % 6][1]) for i in range(6))
            d_spoke = min(_dist_seg(x, y, cx, cy, vx, vy) for vx, vy in verts)
            d_core = math.hypot(x - cx, y - cy)

            if d_spoke < spoke:
                mix = max(0.0, min(1.0, 1.0 - d_spoke / spoke)) * 0.65
                r = int(r * (1 - mix) + 92 * mix)
                g = int(g * (1 - mix) + 200 * mix)
                b = int(b * (1 - mix) + 214 * mix)
            if d_hex < stroke:
                mix = max(0.0, min(1.0, 1.0 - d_hex / stroke))
                r = int(r * (1 - mix) + 92 * mix)
                g = int(g * (1 - mix) + 200 * mix)
                b = int(b * (1 - mix) + 214 * mix)
            if d_core < core_r:
                r, g, b = 69, 196, 134

            idx = (y * size + x) * 4
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b
            buf[idx + 3] = int(alpha * 255)
    return buf


def render(size: int = 256) -> bytes:
    """Return PNG bytes for an icon of `size`x`size` pixels."""
    return _encode_png(size, size, render_icon(size))


def render_ico() -> bytes:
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


def build_icons(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "ai-station.png"
    ico_path = out_dir / "ai-station.ico"
    png_path.write_bytes(render(256))
    ico_path.write_bytes(render_ico())
    return ico_path, png_path


if __name__ == "__main__":
    if len(sys.argv) > 1:
        dest = Path(sys.argv[1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix.lower() == ".png":
            dest.write_bytes(render(256))
        else:
            dest.write_bytes(render_ico())
        print(f"Generated {dest}")
    else:
        ico, png = build_icons(Path(__file__).resolve().parent / "packaging")
        print(f"Generated {ico} and {png}")
