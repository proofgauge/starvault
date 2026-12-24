"""starvault: procedural night sky, Milky Way, aurora, meteor shower and star-trail renderer."""

from starvault.presets import PRESET_NAMES, PRESETS, SkyPreset, get_preset
from starvault.render import SkyScene, render_frame, to_uint8, tonemap

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_NAMES",
    "SkyPreset",
    "SkyScene",
    "__version__",
    "get_preset",
    "render_frame",
    "to_uint8",
    "tonemap",
]
