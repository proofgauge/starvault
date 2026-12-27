"""Frame sequences and file export (PNG, GIF, MP4) for starvault."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import time as _time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from starvault.presets import SIDEREAL_DAY_SECONDS, SkyPreset, get_preset
from starvault.render import SkyScene, to_uint8

FORMATS = ("png", "gif", "mp4")


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _require_ffmpeg() -> None:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg was not found on PATH; install ffmpeg for GIF/MP4 export")


def infer_format(output: str | Path, fmt: str | None = None) -> str:
    if fmt is not None:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
        if Path(output).suffix.lower() in (".png", ".gif", ".mp4", ".m4v", ".mov") and infer_format(output) != fmt:
            raise ValueError(f"format {fmt} conflicts with {Path(output).suffix}")
        return fmt
    ext = Path(output).suffix.lower()
    if ext == ".png":
        return "png"
    if ext == ".gif":
        return "gif"
    if ext in (".mp4", ".m4v", ".mov"):
        return "mp4"
    raise ValueError(f"cannot infer format from {output!r}; pass --format png|gif|mp4")


def _check_size(width: int, height: int, *, minimum: int = 16) -> None:
    if not (isinstance(width, int) and isinstance(height, int)
            and minimum <= width <= 7680 and minimum <= height <= 4320):
        raise ValueError(f"resolution must be between {minimum}x{minimum} and 7680x4320")


def _frame_count(duration: float, fps: float) -> int:
    if duration <= 0 or fps <= 0 or not math.isfinite(duration * fps):
        raise ValueError("duration and fps must be finite and positive")
    return max(1, int(round(duration * fps)))


def _sample_times(duration: float, count: int, start_time: float) -> Iterator[float]:
    if not math.isfinite(start_time):
        raise ValueError("start_time must be finite")
    start = start_time % duration
    remaining = duration - start
    for index in range(count):
        elapsed = duration * (index / count)
        yield start + elapsed if elapsed < remaining else elapsed - remaining


def frame_times(duration: float, fps: float, *, start_time: float = 0.0) -> list[float]:
    """Return one loop of scene times, starting at the selected point in seconds."""
    return list(_sample_times(duration, _frame_count(duration, fps), start_time))


def iter_frames(
    preset: str | SkyPreset = "milky-way-desert",
    *,
    width: int = 1280,
    height: int = 720,
    duration: float = 6.0,
    fps: float = 24.0,
    start_time: float = 0.0,
    seed: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    **overrides,
) -> Iterator[np.ndarray]:
    """Yield uint8 RGB frames of one seamlessly looping animation."""
    _check_size(width, height)
    n = _frame_count(duration, fps)
    scene = SkyScene(preset, seed=seed, loop_seconds=duration, **overrides)
    for i, t in enumerate(_sample_times(duration, n, start_time)):
        yield to_uint8(scene.render(t, width, height))
        if progress is not None:
            progress(i + 1, n)


def render_still(
    preset: str | SkyPreset = "milky-way-desert",
    *,
    width: int = 1280,
    height: int = 720,
    time: float | None = None,
    seed: int | None = None,
    loop_seconds: float = 6.0,
    **overrides,
) -> np.ndarray:
    _check_size(width, height)
    scene = SkyScene(preset, seed=seed, loop_seconds=loop_seconds, **overrides)
    t = scene.p.still_time if time is None else time
    return to_uint8(scene.render(t, width, height, still=True))


def _check_output(out: Path) -> None:
    # A missing parent makes is_symlink() false for new/../link.png. Resolve
    # just the parent to check the actual entry without following that link.
    target = out.parent.resolve() / out.name
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"output must be a regular file: {out}")


@contextmanager
def _staged_output(out: Path) -> Iterator[Path]:
    """Publish only after all rendering and encoding have succeeded."""
    _check_output(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _check_output(out)
    with tempfile.TemporaryDirectory(prefix=".starvault-", dir=out.parent) as tmp:
        staged = Path(tmp) / ("output" + out.suffix)
        yield staged
        if not staged.is_file() or staged.stat().st_size == 0:
            raise RuntimeError("the encoder produced no output")
        _check_output(out)
        if out.is_file():
            shutil.copymode(out, staged)
        staged.replace(out)


def _encode(cmd: list[str]) -> None:
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        message = (exc.stderr or b"").decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed (exit {exc.returncode}): {message}") from exc


def _encode_mp4(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart",
        "-f", "mov" if out.suffix.lower() == ".mov" else "mp4", str(out),
    ]
    _encode(cmd)


def _gif_ticks(count: int, fps: float) -> int:
    """Round cumulative frame boundaries on the GIF centisecond clock."""
    if not 1 <= fps <= 100:
        raise ValueError("GIF frame rates must be between 1 and 100 fps")
    return math.floor(100 * count / fps + 0.5)


def _encode_gif(seq_dir: Path, out: Path, fps: float, count: int) -> None:
    # Otherwise ffmpeg repeats the penultimate frame delay, losing a tick on some loops.
    delay = _gif_ticks(count, fps) - _gif_ticks(count - 1, fps)
    _require_ffmpeg()
    # A split graph buffers source frames until the palette is ready.
    # Read the staged frames twice instead, keeping the same global palette.
    source = ["ffmpeg", "-v", "error", "-y", "-framerate", str(fps),
              "-i", str(seq_dir / "frame_%05d.png")]
    palette = str(seq_dir / "palette.png")
    _encode([*source, "-vf", "palettegen=max_colors=256:stats_mode=diff", "-frames:v", "1", palette])
    _encode([*source, "-i", palette, "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle",
             "-loop", "0", "-final_delay", str(delay), "-f", "gif", str(out)])


def render_to_file(
    output: str | Path,
    preset: str | SkyPreset = "milky-way-desert",
    *,
    fmt: str | None = None,
    width: int = 1280,
    height: int = 720,
    duration: float = 6.0,
    fps: float = 24.0,
    time: float | None = None,
    seed: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    **overrides,
) -> dict:
    """Render a still or animation to ``output`` and return a small report dict."""
    out = Path(output)
    kind = infer_format(out, fmt)
    _check_size(width, height)
    frames = _frame_count(duration, fps)
    if time is not None and not math.isfinite(time):
        raise ValueError("time must be finite")
    p = get_preset(preset).with_overrides(**overrides)
    w, h = width, height
    if kind == "png":
        t = p.still_time if time is None else time
        frames, seconds = 1, 0.0
    else:
        t = 0.0 if time is None else time % duration
        _require_ffmpeg()
        if kind == "gif":
            seconds = _gif_ticks(frames, fps) / 100
        else:
            w, h = width + width % 2, height + height % 2
            seconds = frames / fps

    started = _time.perf_counter()
    with _staged_output(out) as staged:
        if kind == "png":
            img = render_still(p, width=width, height=height, time=t, seed=seed, loop_seconds=duration)
            Image.fromarray(img).save(staged, format="PNG", optimize=True)
        else:
            with tempfile.TemporaryDirectory(prefix="starvault-") as tmp:
                seq = Path(tmp)
                for i, frame in enumerate(iter_frames(p, width=width, height=height, duration=duration,
                                                      fps=fps, start_time=t, seed=seed, progress=progress)):
                    Image.fromarray(frame).save(seq / f"frame_{i:05d}.png", compress_level=1)
                if kind == "mp4":
                    _encode_mp4(seq, staged, fps)
                else:
                    _encode_gif(seq, staged, fps, frames)
    report = {
        "preset": p.name,
        "seed": int(p.seed if seed is None else seed),
        "output": str(out),
        "format": kind,
        "frames": frames,
        "resolution": f"{w}x{h}",
        "requested_resolution": f"{width}x{height}",
        "fps": fps,
        "duration": seconds,
        "requested_duration": duration,
        "time": t,
        "seconds": round(_time.perf_counter() - started, 3),
    }
    if p.mode == "trails":
        report.update(
            trail_exposure_deg=p.trail_exposure_deg,
            trail_hours=p.trail_exposure_deg / 360 * SIDEREAL_DAY_SECONDS / 3600,
            sidereal_day_seconds=SIDEREAL_DAY_SECONDS,
            pole_xy=p.polaris,
        )
    return report
