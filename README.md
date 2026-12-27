# starvault

Procedural night sky, Milky Way, aurora borealis, meteor shower and star-trail renderer. CPU-only Python (NumPy + Pillow, ffmpeg for GIF/MP4).

![starvault demo](docs/demo.gif)

![starvault proof sheet](docs/proof-sheet.png)

## Features

- **Spectral stars**: black-body colours from hot O/B blue-white through A white and G yellow to K/M amber, a synthetic magnitude distribution, diffraction spikes on the brightest stars, and seamless atmospheric scintillation (stronger near the horizon).
- **Milky Way**: dust-laned galactic band with a warm core bulge, cool outer arms, star-cloud grain and faint H-alpha knots.
- **Aurora borealis**: layered, rippling vertical curtains with a crisp lower border, emerald body, magenta lower fringe and violet tops, reflected in fjord water.
- **Perseid meteors**: streaks radiating from a common radiant, green-gold ionised trails, bright heads, fade in/out.
- **Star trails**: polar long-exposure mode with concentric arcs around the north celestial pole.
- **Blood moon** with maria, limb shading and atmospheric halo; **deep-space nebula** with hydrogen-alpha magenta, teal OIII and dust lanes.
- Landscapes: canyon mesas, snowy fjord peaks with water reflection, hills, alpine pines (supersampled silhouettes).
- Triangular dithering in the tonemap keeps dark gradients free of banding.

## Presets

| Preset | Description |
| --- | --- |
| `milky-way-desert` | High-altitude dark-sky Milky Way core arching over silhouetted canyon mesas |
| `aurora-fjord` | Shimmering emerald and violet aurora curtains above snowy Nordic peaks and water |
| `perseid-shower` | Crisp midnight sky punctuated by luminous green-gold meteor streaks |
| `polar-trails` | Long-exposure concentric star trails rotating around the north celestial pole over alpine pines |
| `lunar-eclipse` | Deep copper blood moon surrounded by a rich starfield and a soft atmospheric halo |
| `nebula-deep` | Deep-space widefield emission nebula with warm hydrogen-alpha magenta and teal dust lanes |

## Install

```bash
pip install git+https://github.com/proofgauge/starvault
# ffmpeg is needed for GIF/MP4 export
```

## Quickstart

```bash
starvault list
starvault render -p milky-way-desert -o desert.png --resolution 1920x1080
starvault render -p aurora-fjord -o aurora.mp4 --duration 6 --fps 24
starvault render -p perseid-shower -o perseids.gif --resolution 640x360 --fps 15
starvault render -p polar-trails --trail-hours 2 -o trails.png --json
starvault sheet -o proof-sheet.png
starvault studio --open
```

## CLI reference

```
starvault render [-p PRESET] [-o OUTPUT] [-f png|gif|mp4] [--seed N]
                 [--star-density X] [--star-brightness X] [--aurora-intensity X]
                 [--meteor-rate X] [--milkyway X] [--twinkle X] [--exposure X]
                 [--time S] [--trail-hours H] [--duration S] [--fps N] [--resolution WxH] [--progress] [--json]
starvault sheet  [-o proof-sheet.png] [--cell-width 800] [--seed N]
starvault demo   [-o demo.gif] [--width 480] [--fps 12]
starvault studio [--host 127.0.0.1] [--port 8765] [--open]
starvault list
```

Multipliers are relative to the preset. `--aurora-intensity` and `--meteor-rate`
also add these effects to presets that lack them. `--milkyway 1` can add the
galactic band to `nebula-deep`. Exposure must be positive. A multiplier of
`0.01` applies one percent of the usual exposure.

Explicit formats must match recognised extensions. With no `-o`, `-f gif`
writes `sky.gif` and `-f mp4` writes `sky.mp4`. The default still is `sky.png`.
Use a regular file as the destination. `render`, `sheet` and `demo` reject
output symlinks and only replace the previous file after a successful export.

## Interpreting a render

These are procedural illustrations. Positions, stellar temperatures, distances and colours are synthetic. The renderer does not predict a real sky, lunar eclipse or observing conditions. The featured illustrations above were rendered with the original release.

- **Polar geometry** uses a fixed view of the north celestial pole. The legacy Python field `polaris` is the normalised pole position measured from the upper left. Polaris itself lies off the pole. One loop represents one counterclockwise sidereal rotation. `--trail-hours` sets the preceding exposure in elapsed hours, up to one mean sidereal day. One hour spans approximately 15.04107° using 86,164.0905 seconds per rotation. The preset defaults to 110°. For Python, use `trail_exposure_deg=trail_angle_degrees(2)` after importing `trail_angle_degrees` from `starvault`. Display brightness is illustrative.
- **Lunar coverage** blocks both stars and diffuse sky behind the opaque disk. Zero star density removes the catalogue, including in trail mode.
- **Time** is measured in scene seconds. Without `--time`, PNG uses the preset still time and animation starts at zero. A still can show a composite of several meteors. Animations show the actual scheduled events, sampled at equal phases `i/N` with `N = max(1, round(duration * fps))`. The endpoint belongs to the next loop. GIF delays use whole centiseconds. Some players stretch very short delays.
- **Output** in `--json` includes seed, requested and encoded size, requested loop duration and playback duration. H.264 pads odd dimensions on the right or bottom by one pixel for YUV 4:2:0. A still has zero playback duration. Studio previews follow the selected aspect ratio. Studio GIFs fit within 960 pixels on the longer side. Use the CLI for larger GIFs.

### Start at a selected moment

```sh
starvault render -p milky-way-desert --resolution 32x18 --time 0.25 --duration 0.5 --fps 4 -o shifted.gif --json
```

This two-frame loop shows the scene at 0.25 s and then 0 s. `--time` selects
the first frame and wraps within the requested duration, so `--time -0.25`
produces the same sequence here. The report includes the starting scene
`time` and the encoded `duration`. In Python, pass `time` to `render_to_file`
or `start_time` to `iter_frames` and `frame_times`.

Studio uses elapsed seconds when you press Play. The preview may skip frames
while the renderer is busy. For a GIF or MP4, select the format first, pause
and scrub to the desired starting time before exporting. The encoded colours
can differ slightly from the preview because of compression or a GIF palette.

### Build a montage

`starvault demo -o montage.gif --width 480 --fps 12` plays the six scenes
in sequence. The accepted range is 1 to 100 fps. With the default three
seconds per scene, this example contains 216 frames and lasts 18 seconds.
Adjacent scenes crossfade at the same point in their loops so motion
continues through each cut. `build_demo_gif` uses a minimum of two frames
per scene, even for very short segments. It keeps adjacent scenes in memory
and stages the frame sequence on disk for palette generation.

## Reproduce the checks

Run `python -m pytest -W error tests/test_timeline_demo.py` to check the
preview, start times, output handling and short transitions. The synthetic
clock test uses Node.js. The GIF playback test uses FFmpeg. These two checks
skip when their respective tools are absent.

```bash
python -m pip install -e '.[dev]'
python -m pytest -W error
ruff check .
starvault render --resolution 97x55 --duration 0.26 --fps 10 -o check.mp4 --json
ffprobe -v error -count_frames -show_entries stream=width,height,duration,nb_read_frames -of json check.mp4
```

The last two commands require FFmpeg with libx264 and ffprobe. They should agree on 98×56, 3 frames and 0.30 seconds. Earlier reports gave the requested 97×55 and 0.26 seconds. The tests also check a single quarter-circle against the analytic centroid, compare a quarter rotation to a rotated reference array and decode GIF timing with Pillow.

## Python API

```python
from starvault import SkyScene, PRESETS
from starvault.export import render_to_file
from PIL import Image

scene = SkyScene("aurora-fjord", seed=23, loop_seconds=6.0, aurora=1.3)
frame = scene.render(1.6, 1280, 720, still=True)      # float sRGB, (720, 1280, 3)
Image.fromarray((frame * 255).astype("uint8")).save("fjord.png")

render_to_file("trails.mp4", "polar-trails", width=1920, height=1080, duration=8, fps=30)
```

## starvault studio

`starvault studio` starts a local dark-mode web UI (standard-library `http.server`, no extra dependencies) at <http://127.0.0.1:8765/>. Pick a preset, move the star density, aurora intensity, meteor rate, Milky Way, twinkle and exposure sliders, scrub or play the timeline for a live preview, and export PNG, GIF or MP4 at the resolution you choose.

## Reusing a scene

Use one `SkyScene` for frames at the same resolution. The scene keeps one
set of static layers, including shaded terrain used by water reflections.
Changing dimensions evicts the previous size. Call `scene.clear_cache()`
after a run to release those layers immediately. Returning to a previous
size recomputes the same image for the same seed and time.

`iter_frames` computes times on demand. GIF export reads the staged PNG
sequence twice for one shared palette. Allow disk space for that sequence.
Run `python -m pytest -q tests/test_preview_resources.py` to check repeated
resizes, terrain reuse and frame sampling across the presets.

## License

MIT © 2026 proofgauge

### Check keyboard access and preview sizing

The check verifies form labels and confirms that the preview and controls fit at eight window widths, including 320 px.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.
