"""Generate crisp, anti-aliased multi-resolution app icons for audio2text.

Produces:
- src/audio2text/web/static/icon.png (256x256 RGBA)
- src/audio2text/web/static/icon.ico (multi-size 16/24/32/48/64/128/256 RGBA ICO)

Uses pure NumPy + standard library (zlib/struct) so no extra image dependencies are required.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _encode_png_rgba(rgba: np.ndarray) -> bytes:
    """Encode a uint8 (H, W, 4) RGBA array into a standard PNG byte stream."""
    height, width, channels = rgba.shape
    if channels != 4 or rgba.dtype != np.uint8:
        raise ValueError("Expected uint8 RGBA array of shape (H, W, 4).")

    raw_rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(height))
    compressed = zlib.compress(raw_rows, level=9)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _encode_ico(png_frames: list[tuple[int, bytes]]) -> bytes:
    """Pack PNG-encoded RGBA frames into a multi-resolution Windows .ico file."""
    count = len(png_frames)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    entries: list[bytes] = []
    blobs: list[bytes] = []
    for size, png_bytes in png_frames:
        dim = 0 if size >= 256 else size
        entries.append(
            struct.pack(
                "<BBBBHHII",
                dim,
                dim,
                0,
                0,
                1,
                32,
                len(png_bytes),
                offset,
            )
        )
        blobs.append(png_bytes)
        offset += len(png_bytes)
    return header + b"".join(entries) + b"".join(blobs)


def _sdf_rounded_box(px: np.ndarray, py: np.ndarray, half_w: float, half_h: float, radius: float) -> np.ndarray:
    qx = np.abs(px) - (half_w - radius)
    qy = np.abs(py) - (half_h - radius)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - radius


def _sdf_capsule(
    px: np.ndarray,
    py: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    radius: float,
) -> np.ndarray:
    pax = px - ax
    pay = py - ay
    bax = bx - ax
    bay = by - ay
    denom = bax * bax + bay * bay
    h = np.clip((pax * bax + pay * bay) / max(denom, 1e-12), 0.0, 1.0)
    return np.hypot(pax - bax * h, pay - bay * h) - radius


def render_icon(size: int) -> np.ndarray:
    """Render a crisp anti-aliased RGBA icon at the requested square pixel size."""
    ss = 4 if size <= 64 else 2
    hi = size * ss
    coords = (np.arange(hi, dtype=np.float32) + 0.5) / hi * 2.0 - 1.0
    xx, yy = np.meshgrid(coords, coords)
    px_step = 2.0 / hi

    # Outer squircle / rounded-square card
    card_sdf = _sdf_rounded_box(xx, yy, half_w=0.90, half_h=0.90, radius=0.34)
    card_alpha = np.clip(0.5 - card_sdf / (px_step * 1.4), 0.0, 1.0)

    # Rich diagonal gradient: deep indigo (#1d4ed8) -> vibrant blue (#3b82f6) -> cyan accent (#0ea5e9)
    t = np.clip((xx * 0.55 + yy * 0.65 + 1.0) * 0.5, 0.0, 1.0)
    # Subtle top-left radial glow
    glow = np.exp(-((xx + 0.42) ** 2 + (yy + 0.48) ** 2) * 1.8) * 0.24

    r = (0.14 + 0.14 * (1.0 - t) + 0.02 * t) + glow * 0.35
    g = (0.28 + 0.24 * (1.0 - t) + 0.36 * t) + glow * 0.45
    b = (0.78 + 0.18 * (1.0 - t) + 0.16 * t) + glow * 0.25

    # Subtle inner glass highlight rim
    rim_mask = np.clip(1.0 - np.abs(card_sdf + 0.032) / 0.036, 0.0, 1.0) * card_alpha
    rim_boost = 0.22 * rim_mask * np.clip(0.65 - yy * 0.55, 0.2, 1.0)
    r = np.clip(r + rim_boost, 0.0, 1.0)
    g = np.clip(g + rim_boost, 0.0, 1.0)
    b = np.clip(b + rim_boost, 0.0, 1.0)

    # Crisp centered 5-bar symmetric audio waveform + subtle pulse accent
    bars = [
        (-0.46, 0.18),
        (-0.23, 0.42),
        (0.00, 0.56),
        (0.23, 0.36),
        (0.46, 0.22),
    ]
    bar_radius = 0.068
    wave_sdf = np.full_like(xx, 10.0)
    for bx, half_h in bars:
        d = _sdf_capsule(xx, yy, bx, -half_h, bx, half_h, bar_radius)
        wave_sdf = np.minimum(wave_sdf, d)

    # Soft dark drop-shadow behind waveform for legibility at small taskbar sizes
    shadow_sdf = np.full_like(xx, 10.0)
    for bx, half_h in bars:
        d = _sdf_capsule(xx, yy - 0.04, bx, -half_h, bx, half_h, bar_radius * 1.15)
        shadow_sdf = np.minimum(shadow_sdf, d)
    shadow_alpha = np.exp(-np.maximum(shadow_sdf, 0.0) * 14.0) * 0.28 * card_alpha
    r *= 1.0 - shadow_alpha
    g *= 1.0 - shadow_alpha
    b *= 1.0 - shadow_alpha

    # Luminous white waveform fill
    wave_alpha = np.clip(0.5 - wave_sdf / (px_step * 1.4), 0.0, 1.0) * card_alpha
    r = r * (1.0 - wave_alpha) + 0.98 * wave_alpha
    g = g * (1.0 - wave_alpha) + 0.99 * wave_alpha
    b = b * (1.0 - wave_alpha) + 1.00 * wave_alpha

    rgba_hi = np.stack([r, g, b, card_alpha], axis=-1)
    # Premultiply alpha before box-filter downsampling for clean anti-aliased edges
    premul = rgba_hi.copy()
    premul[..., :3] *= premul[..., 3:4]
    premul = premul.reshape(size, ss, size, ss, 4).mean(axis=(1, 3))

    out = np.zeros((size, size, 4), dtype=np.float32)
    alpha = premul[..., 3:4]
    out[..., 3:4] = alpha
    safe_alpha = np.where(alpha > 1e-6, alpha, 1.0)
    out[..., :3] = np.where(alpha > 1e-6, premul[..., :3] / safe_alpha, 0.0)

    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "src" / "audio2text" / "web" / "static"
    static_dir.mkdir(parents=True, exist_ok=True)

    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    frames: list[tuple[int, bytes]] = []
    png_256 = b""
    for sz in ico_sizes:
        img = render_icon(sz)
        encoded = _encode_png_rgba(img)
        frames.append((sz, encoded))
        if sz == 256:
            png_256 = encoded

    png_path = static_dir / "icon.png"
    ico_path = static_dir / "icon.ico"
    png_path.write_bytes(png_256)
    ico_path.write_bytes(_encode_ico(frames))
    print(f"Generated {png_path} ({len(png_256)} bytes) and {ico_path} ({ico_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
