"""Optical ordering, sidereal geometry, timeline and independent decoder checks."""

import io
import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from starvault import SIDEREAL_DAY_SECONDS, SkyScene, to_uint8, trail_angle_degrees
from starvault.cli import main
from starvault.export import frame_times, iter_frames, render_to_file
from starvault.render import StarField
from starvault.studio import _resolution, export_bytes, render_preview_png


def test_lunar_disk_blocks_diffuse_sky_and_stars():
    a = SkyScene("lunar-eclipse", milkyway=0)
    b = SkyScene("lunar-eclipse", milkyway=1)
    disk = a._static(160, 90)["moon_mask"] == 1
    diff = np.abs(a.render_linear(0, 160, 90) - b.render_linear(0, 160, 90))
    assert disk.sum() > 200
    assert diff[disk].max() == 0
    assert diff[~disk].max() > 0.01


def test_zero_density_and_zero_brightness_emit_no_stars():
    assert len(StarField(42, 0)) == 0
    for name in ("lunar-eclipse", "polar-trails"):
        a = SkyScene(name, star_density=0).render_linear(0, 80, 45)
        b = SkyScene(name, star_brightness=0).render_linear(0, 80, 45)
        np.testing.assert_array_equal(a, b)


def test_sidereal_hours_and_quarter_rotation():
    assert trail_angle_degrees(1) == pytest.approx(15.04106864)
    assert trail_angle_degrees(SIDEREAL_DAY_SECONDS / 3600) == pytest.approx(360)
    s = SkyScene("polar-trails", star_density=0.1, polaris=(0.5, 0.5), loop_seconds=4)
    st = s._static(129, 129)
    a, b, c = (s._trail_layer(st, t, 129, 129) for t in (0, 1, 4))
    assert np.abs(a - b).mean() > 0.001
    np.testing.assert_allclose(np.rot90(a), b, atol=1e-12)
    np.testing.assert_array_equal(a, c)


def test_single_star_traces_the_correct_angular_extent():
    # Place the head due east and integrate the preceding quarter-circle.
    scene = SkyScene("polar-trails", polaris=(0.5, 0.5), trail_exposure_deg=90)
    stars = StarField(1, density=0)
    stars.dir = np.array([[40 / (64.5 / np.tan(stars.fov / 2)), 0, 1]])
    stars.mag, stars.temp = np.array([1.0]), np.array([6000.0])
    image = scene._trail_layer({"stars": stars}, 0, 129, 129).sum(axis=2)
    y, x = np.indices(image.shape) - 64
    # The centroid of a uniform quarter-circle has both coordinates 2r/pi.
    for coordinate in (x, y):
        assert np.average(coordinate, weights=image) == pytest.approx(80 / np.pi, abs=0.01)
    assert np.average(np.hypot(x, y), weights=image) == pytest.approx(40, abs=0.02)


@pytest.mark.parametrize("value", [-1, 0, 24, float("inf"), float("nan")])
def test_invalid_trail_exposure(value):
    with pytest.raises(ValueError):
        trail_angle_degrees(value)


@pytest.mark.parametrize("key,value", [("duration", 0), ("fps", float("inf")), ("time", float("nan")),
                                        ("seed", -1), ("star_density", float("nan"))])
def test_invalid_inputs_fail_before_write(tmp_path, key, value):
    out = tmp_path / "test.png"
    with pytest.raises(ValueError):
        render_to_file(out, width=64, height=36, **{key: value})
    assert not out.exists()


def test_fractional_frame_count_has_uniform_wrap():
    times = frame_times(0.26, 10)
    np.testing.assert_allclose(np.diff([*times, 0.26]), [0.26 / 3] * 3)
    frames = iter_frames("perseid-shower", duration=0.26, fps=10, width=80, height=45)
    scene = SkyScene("perseid-shower", loop_seconds=0.26)
    for t, frame in zip(times, frames, strict=True):
        np.testing.assert_array_equal(frame, to_uint8(scene.render(t, 80, 45)))


def test_png_cli_reports_actual_exposure(tmp_path, capsys):
    out = tmp_path / "polar.png"
    assert main(["render", "-p", "polar-trails", "--trail-hours", "1", "--resolution", "64x36",
                 "--seed", "12345678910", "--json", "-o", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["trail_hours"] == pytest.approx(1)
    assert report["trail_exposure_deg"] == pytest.approx(15.04106864)
    assert report["seed"] == 12345678910
    assert main(["render", "--trail-hours", "2", "-o", str(out)]) == 2


def test_format_conflict_and_encoder_failure_preserve_existing_file(tmp_path, monkeypatch):
    out = tmp_path / "sky.gif"
    out.write_bytes(b"keep me")
    with pytest.raises(ValueError, match="conflicts"):
        render_to_file(out, fmt="png", width=64, height=36)

    def fail(cmd, **opts):
        from pathlib import Path
        Path(cmd[-1]).write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, cmd, stderr=b"interrupted")

    monkeypatch.setattr("starvault.export.ffmpeg_available", lambda: True)
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        render_to_file(out, width=64, height=36, duration=0.2, fps=5)
    assert list(tmp_path.iterdir()) == [out]
    assert out.read_bytes() == b"keep me"


def test_studio_matches_export_settings_and_geometry():
    assert _resolution({"resolution": "1080x1920"}, limit=960) == (540, 960)
    assert _resolution({"resolution": "1280x720"}, limit=960) == (960, 540)
    q = {"preset": "perseid-shower", "resolution": "90x160", "format": "png"}
    png, *_ = export_bytes(q)
    with Image.open(io.BytesIO(render_preview_png(q))) as preview, Image.open(io.BytesIO(png)) as saved:
        assert preview.size == saved.size == (90, 160)
        np.testing.assert_array_equal(preview, saved)
    q.update(format="mp4", time="0")
    with Image.open(io.BytesIO(render_preview_png(q))) as preview:
        np.testing.assert_array_equal(preview, next(iter_frames("perseid-shower", width=90, height=160)))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_gif_centisecond_timing_and_loop(tmp_path):
    path = tmp_path / "loop.bin"
    report = render_to_file(path, fmt="gif", width=97, height=55, duration=0.375, fps=24)
    with Image.open(path) as gif:
        assert gif.format == "GIF" and gif.info["loop"] == 0
        assert gif.n_frames == report["frames"] == 9
        delays = []
        for i in range(gif.n_frames):
            gif.seek(i)
            delays.append(gif.info["duration"])
    assert sum(delays) == report["duration"] * 1000 == 380


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="ffmpeg tools required")
def test_mp4_odd_size_and_rounded_frame_count(tmp_path):
    path = tmp_path / "sky.mp4"
    report = render_to_file(path, width=97, height=55, duration=0.26, fps=10)
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_name,width,height,duration,nb_read_frames", "-of", "json", str(path),
    ])
    stream, = json.loads(result)["streams"]
    assert stream["codec_name"] == "h264"
    assert str(stream["width"]) + "x" + str(stream["height"]) == report["resolution"] == "98x56"
    assert int(stream["nb_read_frames"]) == report["frames"] == 3
    assert float(stream["duration"]) == report["duration"] == 0.3
    assert report["requested_resolution"] == "97x55"
    assert report["requested_duration"] == 0.26
