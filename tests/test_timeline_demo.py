"""Small synthetic checks for phase alignment and safe montage export."""

import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from starvault import export, sheet, studio
from starvault.cli import build_parser, main, render_overrides


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed to exercise the Studio clock")
def test_studio_clock_uses_elapsed_seconds_even_when_refreshes_are_late():
    # Run only the local play control against a synthetic clock and slider.
    html = studio._STUDIO_HTML
    handler = html[html.index('$("play").onclick') : html.index('$("export").onclick')]
    setup = """
    let playing = false, timer = null, now = 0, callback;
    const nodes = {play: {}, dur: {value: "2"}, time: {value: "0"}};
    const $ = id => nodes[id], refresh = () => {};
    const performance = {now: () => now};
    const setInterval = fn => {callback = fn; return 1;};
    const clearInterval = () => {callback = null;};
    """
    run = """
    $("play").onclick();
    const values = [120, 240, 590, 2210, 5300].map(ms => {
      now = ms;
      callback();
      return Number($("time").value);
    });
    $("play").onclick();
    if (callback !== null) throw Error("timer still running");
    console.log(JSON.stringify(values));
    """
    result = subprocess.run(
        ["node", "-"], input=setup + handler + run, check=True, capture_output=True, text=True
    )
    assert json.loads(result.stdout) == pytest.approx([0.12, 0.24, 0.59, 0.21, 1.3])


def test_scrubbed_studio_preview_starts_the_exported_loop(monkeypatch):
    query = dict(
        preset="milky-way-desert",
        format="gif",
        resolution="32x18",
        fps="4",
        duration="0.5",
        time="0.25",
    )
    frames = []

    def capture(folder, out, fps, count):
        for index in range(count):
            with Image.open(folder / f"frame_{index:05d}.png") as image:
                frames.append(np.array(image))
        out.write_bytes(b"encoded")

    monkeypatch.setattr(export, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(export, "_encode_gif", capture)
    assert studio.export_bytes(query)[0] == b"encoded"
    assert len(frames) == 2
    assert not np.array_equal(*frames)
    for frame, t in zip(frames, ("0.25", "0"), strict=True):
        data = studio.render_preview_png(dict(query, time=t))
        with Image.open(io.BytesIO(data)) as preview:
            np.testing.assert_array_equal(frame, np.asarray(preview))


@pytest.mark.parametrize("offset", [0.25, -0.25, 4.25])
def test_start_time_wraps_without_duplicate_endpoint(offset):
    assert export.frame_times(0.5, 8, start_time=offset) == [0.25, 0.375, 0, 0.125]


def test_cli_format_default_and_selected_time(monkeypatch, tmp_path, capsys):
    def encode(folder, out, fps):
        out.write_bytes(b"mp4")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(export, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(export, "_encode_mp4", encode)
    args = [
        "render",
        "-f",
        "mp4",
        "--resolution",
        "32x18",
        "--duration",
        "0.5",
        "--fps",
        "4",
        "--json",
    ]
    for extra, expected in (([], 0), (["--time", "0.75"], 0.25)):
        assert main([*args, *extra]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["output"] == "sky.mp4"
        assert report["time"] == expected
        assert report["duration"] == 0.5
        assert report["frames"] == 2
    assert not (tmp_path / "sky.png").exists()


def test_positive_exposure_is_not_raised_to_a_hidden_floor():
    args = build_parser().parse_args(["render", "--exposure", "0.01"])
    assert render_overrides(args)["extra"]["exposure"] == 0.01
    assert studio.parse_request({"exposure": "0.01"})[1]["extra"]["exposure"] == 0.01
    with pytest.raises(ValueError, match="exposure"):
        render_overrides(build_parser().parse_args(["render", "--exposure", "0"]))


def test_nebula_can_include_the_selected_galactic_band():
    def sky(**options):
        return export.render_still("nebula-deep", width=32, height=18, star_density=0, **options)

    np.testing.assert_array_equal(sky(), sky(milkyway=0))
    assert np.any(sky(milkyway=1) != sky())


@pytest.mark.parametrize(
    "fps, seconds, expected_phase, expected_tint",
    [
        (4, 1, [0, 20, 40, 60] * 2, [0, 0, 30, 60, 90, 90, 60, 30]),
        (12, 0.1, [0, 40] * 2, [0, 45, 90, 45]),
    ],
)
def test_montage_blends_simultaneous_phases_and_streams_frames(
    tmp_path, monkeypatch, fps, seconds, expected_phase, expected_tint
):
    renders = []
    encoded = []

    class ClockScene:
        def __init__(self, name, seed, loop_seconds):
            self.loop = loop_seconds
            self.tint = 0 if name == "milky-way-desert" else 90

        def render(self, t, width, height):
            renders.append(t)
            color = np.array([80 * t / self.loop, self.tint, 0.0]) / 255
            return np.broadcast_to(color, (height, width, 3))

    def save(image, path, **kwargs):
        # The first frame must be written before later scenes are rendered.
        if not encoded:
            assert len(renders) == 1
        encoded.append(image.getpixel((0, 0)))

    def encode(folder, out, fps, count):
        assert count == len(encoded)
        out.write_bytes(b"encoded")

    monkeypatch.setattr(sheet, "SkyScene", ClockScene)
    monkeypatch.setattr(Image.Image, "save", save)
    monkeypatch.setattr(sheet, "_encode_gif", encode)
    monkeypatch.setattr(export, "ffmpeg_available", lambda: True)
    path = sheet.build_demo_gif(
        tmp_path / "demo.gif",
        width=32,
        fps=fps,
        seconds_per_preset=seconds,
        presets=("milky-way-desert", "perseid-shower"),
    )
    assert path.read_bytes() == b"encoded"
    assert [pixel[0] for pixel in encoded] == expected_phase
    assert [pixel[1] for pixel in encoded] == expected_tint


@pytest.mark.parametrize("name, fps", [("demo.gif", 0), ("demo.gif", 101), ("old.png", 4)])
def test_invalid_montage_rejected_before_any_render(tmp_path, monkeypatch, name, fps):
    path = tmp_path / name
    path.write_bytes(b"previous")
    monkeypatch.setattr(sheet, "SkyScene", lambda *a, **kw: pytest.fail("started rendering"))
    assert main(["demo", "--width", "32", "--fps", str(fps), "-o", str(path)]) == 2
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def symlink(path, target):
    try:
        path.symlink_to(target)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symlinks unavailable on this filesystem: {error}")


@pytest.mark.parametrize("late", [False, True])
def test_output_link_survives_missing_parent_or_late_redirect(tmp_path, monkeypatch, late):
    original = tmp_path / "prior.png"
    original.write_bytes(b"previous")
    alias = tmp_path / "alias.png"
    out = alias if late else tmp_path / "new" / ".." / alias.name
    if not late:
        symlink(alias, original)

    def render(*args, **kwargs):
        if late:
            symlink(alias, original)
        return np.zeros((16, 16, 3), dtype=np.uint8)

    monkeypatch.setattr(export, "render_still", render)
    assert main(["render", "--resolution", "16x16", "-o", str(out)]) == 2
    assert alias.is_symlink() and original.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {alias, original}


def test_montage_encoder_failure_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "previous.gif"
    path.write_bytes(b"prior")

    def fail(folder, out, fps, count):
        Path(out).write_bytes(b"partial")
        raise RuntimeError("interrupted encoder")

    monkeypatch.setattr(export, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(sheet, "_encode_gif", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        sheet.build_demo_gif(
            path, width=32, fps=2, seconds_per_preset=1, presets=("milky-way-desert",)
        )
    assert path.read_bytes() == b"prior"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_tiny_montage_has_the_expected_frame_count_and_delay(tmp_path):
    path = sheet.build_demo_gif(
        tmp_path / "loop.gif",
        width=32,
        fps=12,
        seconds_per_preset=0.1,
        presets=("milky-way-desert", "perseid-shower"),
    )
    with Image.open(path) as image:
        assert image.size == (32, 18)
        assert image.info["loop"] == 0
        assert image.n_frames == 4
        delays = []
        for index in range(image.n_frames):
            image.seek(index)
            delays.append(image.info["duration"])
    assert sum(delays) == 330
