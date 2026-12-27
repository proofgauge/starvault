"""Command-line interface for starvault."""

from __future__ import annotations

import argparse
import json
import math
import sys

from starvault import __version__
from starvault.presets import PRESET_NAMES, PRESETS, trail_angle_degrees


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"resolution must look like 1280x720, got {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="starvault",
        description="Procedural night sky, Milky Way, aurora, meteor shower and star-trail renderer (CPU-only).",
    )
    parser.add_argument("--version", action="version", version=f"starvault {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("render", help="render a still (PNG) or looping animation (GIF/MP4)")
    r.add_argument("-p", "--preset", default="milky-way-desert", choices=PRESET_NAMES)
    r.add_argument("-o", "--output", help="output path (default: sky.png or sky.<format>)")
    r.add_argument("-f", "--format", choices=("png", "gif", "mp4"), help="specify format for a path without a recognised extension")
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--star-density", type=float, default=None, help="star count multiplier (1 = preset)")
    r.add_argument("--star-brightness", type=float, default=None, help="star brightness multiplier")
    r.add_argument("--aurora-intensity", type=float, default=None,
                   help="aurora brightness multiplier (defaults to 1 when the preset has no aurora)")
    r.add_argument("--meteor-rate", type=float, default=None,
                   help="meteor frequency multiplier (defaults to 1 when the preset has no meteors)")
    r.add_argument("--milkyway", type=float, default=None, help="Milky Way brightness multiplier")
    r.add_argument("--twinkle", type=float, default=None, help="scintillation strength multiplier")
    r.add_argument("--exposure", type=float, default=None, help="positive overall exposure multiplier")
    r.add_argument("--time", type=float, default=None,
                   help="scene time in seconds for a PNG or the first frame of a loop")
    r.add_argument("--trail-hours", type=float, help="polar-trails exposure in elapsed hours")
    r.add_argument("--duration", type=float, default=6.0, help="loop length in seconds")
    r.add_argument("--fps", type=float, default=24.0)
    r.add_argument("--resolution", type=parse_resolution, default=(1280, 720), help="WxH, e.g. 1920x1080")
    r.add_argument("--progress", action="store_true", help="print frame progress to stderr")
    r.add_argument("--json", action="store_true", help="print a JSON report")

    s = sub.add_parser("sheet", help="render the 6-preset proof sheet")
    s.add_argument("-o", "--output", default="proof-sheet.png")
    s.add_argument("--cell-width", type=int, default=800)
    s.add_argument("--seed", type=int, default=None)

    d = sub.add_parser("demo", help="render the animated demo montage GIF")
    d.add_argument("-o", "--output", default="demo.gif")
    d.add_argument("--width", type=int, default=480)
    d.add_argument("--fps", type=int, default=12)

    st = sub.add_parser("studio", help="launch the local dark-mode Web UI")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--open", action="store_true", help="open the browser automatically")

    sub.add_parser("list", help="list presets")
    return parser


def render_overrides(args: argparse.Namespace) -> dict:
    """Translate CLI multipliers into preset field overrides."""
    base = PRESETS[args.preset]
    ov: dict = {}
    for key in ("star_density", "star_brightness", "aurora_intensity", "meteor_rate", "milkyway", "twinkle", "exposure"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{key} must be finite and non-negative")
    if args.trail_hours is not None:
        if base.mode != "trails":
            raise ValueError("--trail-hours requires polar-trails")
        ov["trail_exposure_deg"] = trail_angle_degrees(args.trail_hours)
    if args.star_density is not None:
        ov["star_density"] = base.star_density * max(0.0, args.star_density)
    if args.star_brightness is not None:
        ov["star_brightness"] = base.star_brightness * max(0.0, args.star_brightness)
    if args.aurora_intensity is not None:
        ov["aurora"] = (base.aurora if base.aurora > 0 else 1.0) * max(0.0, args.aurora_intensity)
    if args.meteor_rate is not None:
        ov["meteor_rate"] = (base.meteor_rate if base.meteor_rate > 0 else 1.0) * max(0.0, args.meteor_rate)
    if args.milkyway is not None:
        ov["milkyway"] = (base.milkyway if base.milkyway > 0 else 1.0) * max(0.0, args.milkyway)
    if args.twinkle is not None:
        ov["twinkle"] = base.twinkle * max(0.0, args.twinkle)
    if args.exposure is not None:
        if args.exposure == 0:
            raise ValueError("exposure must be positive")
        ov["extra"] = {**base.extra, "exposure": args.exposure}
    return ov


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "render":
            from starvault.export import render_to_file

            w, h = args.resolution

            def progress(done: int, total: int) -> None:
                print("\r" + f"starvault: frame {done}/{total}", end="", file=sys.stderr, flush=True)
                if done == total:
                    print(file=sys.stderr)

            report = render_to_file(
                args.output if args.output is not None else f"sky.{args.format or 'png'}",
                args.preset,
                fmt=args.format,
                width=w,
                height=h,
                duration=args.duration,
                fps=args.fps,
                time=args.time,
                seed=args.seed,
                progress=progress if args.progress else None,
                **render_overrides(args),
            )
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                plural = "s" if report["frames"] != 1 else ""
                print(
                    f"starvault: {report['preset']} -> {report['output']} "
                    f"({report['format']}, {report['frames']} frame{plural}, {report['resolution']})"
                )
            return 0
        if args.command == "sheet":
            from starvault.sheet import build_proof_sheet

            out = build_proof_sheet(args.output, cell_width=args.cell_width, seed=args.seed)
            print(f"starvault: proof sheet -> {out}")
            return 0
        if args.command == "demo":
            from starvault.sheet import build_demo_gif

            out = build_demo_gif(args.output, width=args.width, fps=args.fps)
            print(f"starvault: demo montage -> {out}")
            return 0
        if args.command == "studio":
            from starvault.studio import run_studio

            run_studio(host=args.host, port=args.port, open_browser=args.open)
            return 0
        if args.command == "list":
            for name in PRESET_NAMES:
                print(f"  {name:<17} {PRESETS[name].description}")
            return 0
    except BrokenPipeError:
        return 1
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"starvault: error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
