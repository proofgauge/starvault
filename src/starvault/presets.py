"""Curated night-sky presets for starvault."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

# Approximate mean sidereal day in SI seconds (23 h 56 min 4.0905 s).
SIDEREAL_DAY_SECONDS = 86164.0905


def trail_angle_degrees(hours: float) -> float:
    """Convert elapsed hours to the rotation of the sky in a fixed polar view."""
    if not math.isfinite(hours) or not 0 < hours <= SIDEREAL_DAY_SECONDS / 3600:
        raise ValueError("trail hours must be positive and at most one sidereal day")
    return 360.0 * (hours * 3600 / SIDEREAL_DAY_SECONDS)


@dataclass(frozen=True)
class SkyPreset:
    name: str
    title: str
    description: str
    seed: int = 7
    mode: str = "sky"  # sky | trails | nebula
    # sky gradient (linear RGB at zenith / horizon)
    zenith: tuple[float, float, float] = (0.0016, 0.0030, 0.0090)
    horizon: tuple[float, float, float] = (0.010, 0.016, 0.034)
    airglow: float = 0.35
    light_pollution: float = 0.0
    # stars
    star_density: float = 1.0
    star_brightness: float = 1.0
    milkyway_star_boost: float = 1.6
    twinkle: float = 1.0
    spikes: float = 1.0
    # milky way
    milkyway: float = 0.0
    mw_angle_deg: float = 62.0
    mw_center: tuple[float, float] = (0.5, 0.55)
    mw_width: float = 0.13
    mw_core_pos: float = 0.0
    mw_tint: tuple[float, float, float] = (1.0, 0.86, 0.70)
    # aurora
    aurora: float = 0.0
    aurora_base: float = 0.52
    aurora_height: float = 0.42
    # meteors
    meteor_rate: float = 0.0
    radiant: tuple[float, float] = (0.78, -0.18)
    # moon
    moon: float = 0.0
    moon_pos: tuple[float, float] = (0.62, 0.30)
    moon_radius: float = 0.085
    # landscape
    terrain: str = "none"  # none | mesas | fjord | hills | pines
    horizon_y: float = 0.80
    water: bool = False
    water_y: float = 0.74
    # trails
    trail_exposure_deg: float = 95.0
    polaris: tuple[float, float] = (0.50, 0.40)  # legacy name for the projected celestial pole
    # nebula
    nebula: float = 0.0
    still_time: float = 1.2
    extra: dict = field(default_factory=dict)

    def with_overrides(self, **overrides) -> SkyPreset:
        clean = {k: v for k, v in overrides.items() if v is not None}
        unknown = set(clean) - set(self.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown preset option(s): {', '.join(sorted(unknown))}")
        return replace(self, **clean)


PRESETS: dict[str, SkyPreset] = {
    "milky-way-desert": SkyPreset(
        name="milky-way-desert",
        title="Milky Way Desert",
        description="High-altitude dark-sky Milky Way core arching over silhouetted canyon mesas",
        seed=11,
        milkyway=1.0,
        mw_angle_deg=64.0,
        mw_center=(0.52, 0.50),
        mw_width=0.125,
        mw_core_pos=-0.05,
        star_density=1.15,
        terrain="mesas",
        horizon_y=0.80,
        airglow=0.45,
        still_time=0.8,
    ),
    "aurora-fjord": SkyPreset(
        name="aurora-fjord",
        title="Aurora Fjord",
        description="Shimmering emerald and violet aurora curtains above snowy Nordic peaks and water",
        seed=23,
        aurora=1.0,
        aurora_base=0.56,
        aurora_height=0.46,
        star_density=0.95,
        milkyway=0.18,
        mw_angle_deg=-35.0,
        mw_center=(0.35, 0.25),
        terrain="fjord",
        horizon_y=0.70,
        water=True,
        water_y=0.755,
        zenith=(0.0014, 0.0032, 0.0085),
        horizon=(0.006, 0.014, 0.028),
        still_time=1.6,
    ),
    "perseid-shower": SkyPreset(
        name="perseid-shower",
        title="Perseid Shower",
        description="Crisp midnight sky punctuated by luminous green-gold meteor streaks",
        seed=5,
        meteor_rate=1.0,
        radiant=(0.80, -0.22),
        milkyway=0.55,
        mw_angle_deg=-58.0,
        mw_center=(0.36, 0.42),
        mw_width=0.11,
        star_density=1.1,
        terrain="hills",
        horizon_y=0.87,
        still_time=2.0,
    ),
    "polar-trails": SkyPreset(
        name="polar-trails",
        title="Polar Star Trails",
        description="Long-exposure arcs rotating around the north celestial pole over alpine pines",
        seed=31,
        mode="trails",
        trail_exposure_deg=110.0,
        polaris=(0.5, 0.41),
        star_density=1.0,
        terrain="pines",
        horizon_y=0.80,
        twinkle=0.0,
        spikes=0.0,
        still_time=0.0,
    ),
    "lunar-eclipse": SkyPreset(
        name="lunar-eclipse",
        title="Lunar Eclipse",
        description="Deep copper blood moon surrounded by a rich starfield and a soft atmospheric halo",
        seed=17,
        moon=1.0,
        moon_pos=(0.60, 0.36),
        moon_radius=0.10,
        star_density=1.25,
        milkyway=0.30,
        mw_angle_deg=30.0,
        mw_center=(0.28, 0.55),
        terrain="none",
        still_time=1.0,
    ),
    "nebula-deep": SkyPreset(
        name="nebula-deep",
        title="Deep-Space Nebula",
        description="Deep-space widefield emission nebula with warm hydrogen-alpha magenta and teal dust lanes",
        seed=41,
        mode="nebula",
        nebula=1.0,
        star_density=1.35,
        zenith=(0.0010, 0.0012, 0.0035),
        horizon=(0.0012, 0.0014, 0.0038),
        airglow=0.0,
        terrain="none",
        still_time=0.5,
    ),
}

PRESET_NAMES: tuple[str, ...] = tuple(PRESETS)


def get_preset(name: str | SkyPreset) -> SkyPreset:
    if isinstance(name, SkyPreset):
        return name
    try:
        return PRESETS[name]
    except KeyError as exc:
        raise ValueError(f"unknown preset {name!r}; choose from {', '.join(PRESET_NAMES)}") from exc
