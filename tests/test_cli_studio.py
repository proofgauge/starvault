import argparse
import json
import shutil
import threading
import urllib.error
import urllib.request

import pytest
from PIL import Image

from starvault.cli import build_parser, main, parse_resolution, render_overrides
from starvault.export import frame_times, infer_format, iter_frames, render_to_file
from starvault.sheet import build_proof_sheet
from starvault.studio import (
    create_studio_server,
    export_bytes,
    meta,
    parse_request,
    render_preview_png,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_parse_resolution():
    assert parse_resolution("1920x1080") == (1920, 1080)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_resolution("big")


def test_infer_format():
    assert infer_format("a.png") == "png"
    assert infer_format("a.gif") == "gif"
    assert infer_format("a.mp4") == "mp4"
    assert infer_format("a.bin", "gif") == "gif"
    with pytest.raises(ValueError):
        infer_format("a.txt")


def test_frame_times():
    ts = frame_times(2.0, 12.0)
    assert len(ts) == 24 and ts[0] == 0.0
    with pytest.raises(ValueError):
        frame_times(0, 12)


def test_cli_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "aurora-fjord" in out and "nebula-deep" in out


def test_cli_render_png(tmp_path, capsys):
    out = tmp_path / "sky.png"
    assert main(["render", "-p", "lunar-eclipse", "-o", str(out), "--resolution", "160x90", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["frames"] == 1 and rep["format"] == "png"
    with Image.open(out) as image:
        assert image.size == (160, 90)


def test_cli_render_with_overrides(tmp_path):
    out = tmp_path / "sub" / "sky.png"
    rc = main(["render", "-p", "milky-way-desert", "-o", str(out), "--resolution", "160x90",
               "--star-density", "0.5", "--aurora-intensity", "0.8", "--meteor-rate", "1", "--seed", "2",
               "--milkyway", "0.5", "--twinkle", "0", "--exposure", "1.2", "--time", "0.4"])
    assert rc == 0 and out.exists()


def test_cli_bad_resolution_exits():
    with pytest.raises(SystemExit):
        main(["render", "--resolution", "huge"])


def test_cli_rejects_tiny_resolution(tmp_path, capsys):
    rc = main(["render", "-o", str(tmp_path / "x.png"), "--resolution", "8x8"])
    assert rc == 2
    assert "error" in capsys.readouterr().err


def test_render_overrides_multipliers():
    args = build_parser().parse_args(["render", "-p", "aurora-fjord", "--star-density", "2", "--aurora-intensity", "0.5"])
    ov = render_overrides(args)
    assert ov["star_density"] == pytest.approx(0.95 * 2)
    assert ov["aurora"] == pytest.approx(0.5)


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_iter_frames():
    frames = list(iter_frames("perseid-shower", width=96, height=54, duration=0.3, fps=10))
    assert len(frames) == 3
    assert frames[0].shape == (54, 96, 3) and frames[0].dtype.name == "uint8"


@needs_ffmpeg
def test_render_gif_and_mp4(tmp_path):
    g = render_to_file(tmp_path / "a.gif", "aurora-fjord", width=96, height=54, duration=0.3, fps=10)
    m = render_to_file(tmp_path / "a.mp4", "polar-trails", width=96, height=54, duration=0.3, fps=10)
    assert g["frames"] == 3 and (tmp_path / "a.gif").stat().st_size > 0
    assert m["format"] == "mp4" and (tmp_path / "a.mp4").stat().st_size > 0


def test_proof_sheet(tmp_path):
    out = build_proof_sheet(tmp_path / "sheet.png", cell_width=200)
    with Image.open(out) as img:
        assert img.size[0] > 600 and img.size[1] > 300
    with pytest.raises(ValueError):
        build_proof_sheet(tmp_path / "bad.png", cell_width=100)


def test_cli_sheet(tmp_path):
    out = tmp_path / "s.png"
    assert main(["sheet", "-o", str(out), "--cell-width", "180"]) == 0
    assert out.exists()


def test_studio_meta():
    m = meta()
    assert len(m["presets"]) == 6
    assert {p["name"] for p in m["presets"]} >= {"aurora-fjord", "polar-trails"}


def test_studio_parse_request():
    preset, ov, s = parse_request({"preset": ["aurora-fjord"], "stars": ["2"], "aurora": ["0.5"],
                                   "meteors": ["1"], "exposure": ["1.3"], "time": ["1.0"]})
    assert preset == "aurora-fjord"
    assert ov["star_density"] == pytest.approx(1.9)
    assert ov["aurora"] == pytest.approx(0.5)
    assert ov["meteor_rate"] == pytest.approx(1.0)
    assert ov["extra"]["exposure"] == pytest.approx(1.3)
    assert s["time"] == 1.0
    with pytest.raises(ValueError):
        parse_request({"preset": ["mars"]})


def test_studio_preview_png():
    data = render_preview_png({"preset": ["nebula-deep"], "small": ["1"]})
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_studio_export_png():
    data, name, ctype = export_bytes({"preset": "perseid-shower", "format": "png", "resolution": "160x90"})
    assert ctype == "image/png" and name.endswith(".png") and data[:4] == b"\x89PNG"
    with pytest.raises(ValueError):
        export_bytes({"format": "tiff"})


def test_studio_http_server():
    server = create_studio_server("127.0.0.1", 0)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        html = urllib.request.urlopen(base + "/", timeout=20).read().decode()
        assert "STARVAULT" in html and "Aurora intensity" in html
        m = json.loads(urllib.request.urlopen(base + "/api/meta", timeout=20).read())
        assert len(m["presets"]) == 6
        png = urllib.request.urlopen(base + "/api/frame?preset=aurora-fjord&small=1", timeout=60).read()
        assert png[:4] == b"\x89PNG"
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(base + "/nope", timeout=20)
        ei.value.close()
        assert ei.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as eb:
            urllib.request.urlopen(base + "/api/frame?preset=bad", timeout=20)
        eb.value.close()
        assert eb.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
