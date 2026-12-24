# starvault

Procedural night sky, Milky Way, aurora borealis, meteor shower and star-trail renderer. CPU-only Python (NumPy + Pillow, ffmpeg for GIF/MP4).

![starvault demo](docs/demo.gif)

![starvault proof sheet](docs/proof-sheet.png)

## Features

- **Spectral stars**: black-body colours from hot O/B blue-white through A white and G yellow to K/M amber, a realistic magnitude distribution, diffraction spikes on the brightest stars, and seamless atmospheric scintillation (stronger near the horizon).
- **Milky Way**: dust-laned galactic band with a warm core bulge, cool outer arms, star-cloud grain and faint H-alpha knots.
- **Aurora borealis**: layered, rippling vertical curtains with a crisp lower border, emerald body, magenta lower fringe and violet tops, reflected in fjord water.
- **Perseid meteors**: streaks radiating from a common radiant, green-gold ionised trails, bright heads, fade in/out.
- **Star trails**: polar long-exposure mode with concentric arcs around Polaris.
- **Blood moon** with maria, limb shading and atmospheric halo; **deep-space nebula** with hydrogen-alpha magenta, teal OIII and dust lanes.
- Landscapes: canyon mesas, snowy fjord peaks with water reflection, hills, alpine pines (supersampled silhouettes).
- Triangular dithering in the tonemap keeps dark gradients free of banding.

## Presets

| Preset | Description |
| --- | --- |
| `milky-way-desert` | High-altitude dark-sky Milky Way core arching over silhouetted canyon mesas |
| `aurora-fjord` | Shimmering emerald and violet aurora curtains above snowy Nordic peaks and water |
| `perseid-shower` | Crisp midnight sky punctuated by luminous green-gold meteor streaks |
| `polar-trails` | Long-exposure concentric star trails rotating around Polaris over alpine pines |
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
starvault sheet -o proof-sheet.png
starvault studio --open
```

## CLI reference

```
starvault render [-p PRESET] [-o OUTPUT] [-f png|gif|mp4] [--seed N]
                 [--star-density X] [--star-brightness X] [--aurora-intensity X]
                 [--meteor-rate X] [--milkyway X] [--twinkle X] [--exposure X]
                 [--time S] [--duration S] [--fps N] [--resolution WxH] [--progress] [--json]
starvault sheet  [-o proof-sheet.png] [--cell-width 800] [--seed N]
starvault demo   [-o demo.gif] [--width 480] [--fps 12]
starvault studio [--host 127.0.0.1] [--port 8765] [--open]
starvault list
```

Multipliers are relative to the preset (1 = preset value). `--aurora-intensity` and `--meteor-rate` also work on presets without aurora or meteors, so you can add them anywhere. Animations loop seamlessly: frame *N* continues into frame 0.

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

## License

MIT © 2026 proofgauge
