"""Proof sheet (3x2 showcase of the six night-sky presets) and the demo GIF montage."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from starvault.export import (
    _check_output,
    _check_size,
    _encode_gif,
    _frame_count,
    _gif_ticks,
    _require_ffmpeg,
    _staged_output,
)
from starvault.presets import PRESET_NAMES, PRESETS, get_preset
from starvault.render import SkyScene, to_uint8

BG = (5, 7, 14)
PANEL = (10, 13, 24)
LINE = (34, 40, 64)
TEXT = (234, 240, 244)
MUTED = (138, 156, 172)
ACCENT = (150, 170, 255)

_SANS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
_SANS_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
_SERIF = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]


def font(size: int, kind: str = "sans") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = {"sans": _SANS, "bold": _SANS_BOLD, "serif": _SERIF}[kind]
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def tracked(draw: ImageDraw.ImageDraw, xy, text: str, fnt, fill, spacing: float = 2.0) -> float:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + spacing
    return x


def _wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: float) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=fnt) > max_w and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def build_proof_sheet(
    output: str | Path,
    *,
    cell_width: int = 800,
    seed: int | None = None,
    time: float | None = None,
    columns: int = 3,
) -> Path:
    """Render every preset at ``time`` and lay them out as a labelled grid."""
    if cell_width < 160:
        raise ValueError("cell_width must be at least 160")
    out = Path(output)
    _check_output(out)
    if Image.registered_extensions().get(out.suffix.lower()) not in Image.SAVE:
        raise ValueError("proof sheet requires a writable image extension such as .png")
    cw = cell_width
    ch = round(cw * 9 / 16)
    cols = max(1, columns)
    names = list(PRESET_NAMES)
    rows = (len(names) + cols - 1) // cols
    pad = round(cw * 0.05)
    gap = round(cw * 0.03)
    cap_h = round(cw * 0.105)
    header_h = round(cw * 0.19)
    footer_h = round(cw * 0.05)
    width = pad * 2 + cols * cw + (cols - 1) * gap
    height = header_h + rows * (ch + cap_h) + (rows - 1) * gap + footer_h

    canvas = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(canvas)
    s = cw / 800.0
    tracked(d, (pad, pad * 0.55), "STARVAULT  ·  PROOF SHEET  ·  v1.0.0", font(round(20 * s), "bold"), ACCENT, 3.0 * s)
    d.text((pad - 2, pad * 0.55 + 30 * s), "Six procedural night skies", font=font(round(50 * s), "serif"), fill=TEXT)
    sub = "Spectral star colours  ·  diffraction spikes  ·  scintillation  ·  dust-laned Milky Way  ·  aurora curtains  ·  Perseid meteors  ·  star trails"
    d.text((pad, header_h - 34 * s), sub, font=font(round(17 * s)), fill=MUTED)
    d.line([(pad, header_h - 10 * s), (width - pad, header_h - 10 * s)], fill=LINE, width=1)

    f_idx = font(round(14 * s), "bold")
    f_name = font(round(26 * s), "serif")
    f_desc = font(round(14 * s))
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        x = pad + c * (cw + gap)
        y = header_h + r * (ch + cap_h + gap)
        scene = SkyScene(name, seed=seed)
        img = Image.fromarray(to_uint8(scene.render(PRESETS[name].still_time if time is None else time, cw, ch, still=True)))
        canvas.paste(img, (x, y))
        d.rectangle([x, y, x + cw - 1, y + ch - 1], outline=LINE, width=1)
        p = PRESETS[name]
        cy = y + ch + 10 * s
        tracked(d, (x + 2, cy + 8 * s), f"{i + 1:02d}", f_idx, ACCENT, 1.5 * s)
        d.text((x + 34 * s, cy - 2 * s), p.title, font=f_name, fill=TEXT)
        desc = _wrap(d, p.description, f_desc, cw - 40 * s)
        if desc:
            d.text((x + 36 * s, cy + 34 * s), desc[0], font=f_desc, fill=MUTED)

    foot = "proofgauge / starvault   ·   CPU-only procedural renderer   ·   MIT"
    d.text((pad, height - footer_h + 4 * s), foot, font=font(round(14 * s)), fill=MUTED)
    with _staged_output(out) as staged:
        canvas.save(staged, optimize=True)
    return out


def build_demo_gif(
    output: str | Path,
    *,
    width: int = 480,
    fps: int = 12,
    seconds_per_preset: float = 3.0,
    presets: tuple[str, ...] | None = None,
    seed: int | None = None,
) -> Path:
    """Animated montage: each preset plays a short loop, cross-faded into the next."""
    out = Path(output)
    if out.suffix and out.suffix.lower() != ".gif":
        raise ValueError("demo output requires a GIF filename")
    _check_output(out)
    height = round(width * 9 / 16)
    _check_size(width, height, minimum=2)
    _gif_ticks(1, fps)
    n = max(2, _frame_count(seconds_per_preset, fps))
    names = list(PRESET_NAMES if presets is None else presets)
    if not names:
        raise ValueError("demo requires at least one preset")
    for name in names:
        get_preset(name)
    _require_ffmpeg()
    fade = min(n - 1, max(1, round(0.5 * fps))) if len(names) > 1 else 0
    # Keep only the two adjacent scenes. Each frame goes directly to disk
    # instead of accumulating a full montage of float arrays in memory.
    with _staged_output(out) as staged, tempfile.TemporaryDirectory(prefix="starvault-demo-") as tmp:
        seq = Path(tmp)
        scene = SkyScene(names[0], seed=seed, loop_seconds=seconds_per_preset)
        for clip, following in enumerate([*names[1:], names[0]]):
            nxt = SkyScene(following, seed=seed, loop_seconds=seconds_per_preset) if fade else scene
            for i in range(n):
                t = seconds_per_preset * (i / n)
                frame = to_uint8(scene.render(t, width, height))
                if i >= n - fade:
                    # Fade into the end of the incoming loop so its next
                    # sample is at zero, without replaying its first frames.
                    other = to_uint8(nxt.render(t, width, height))
                    a = (i - (n - fade) + 1) / (fade + 1)
                    blend = frame.astype(np.float32) * (1 - a) + other.astype(np.float32) * a
                    frame = (blend + 0.5).astype(np.uint8)
                index = clip * n + i
                Image.fromarray(frame).save(seq / f"frame_{index:05d}.png", compress_level=1)
            scene = nxt
        _encode_gif(seq, staged, fps, n * len(names))
    return out
