"""starvault: procedural night sky, Milky Way, aurora, meteor shower and star-trail renderer."""

from starvault.presets import (
    PRESET_NAMES,
    PRESETS,
    SIDEREAL_DAY_SECONDS,
    SkyPreset,
    get_preset,
    trail_angle_degrees,
)
from starvault.render import SkyScene, render_frame, to_uint8, tonemap

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_NAMES",
    "SIDEREAL_DAY_SECONDS",
    "SkyPreset",
    "SkyScene",
    "__version__",
    "get_preset",
    "render_frame",
    "to_uint8",
    "tonemap",
    "trail_angle_degrees",
]
