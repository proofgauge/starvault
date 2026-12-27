"""Night-sky scene renderer: stars, Milky Way, aurora, meteors, trails, moon, nebula, landscapes."""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np
from PIL import Image, ImageDraw

from starvault.noise import (
    blackbody_rgb,
    fbm,
    gaussian_blur,
    hash01,
    loop_fbm,
    ridged,
    smoothstep,
)
from starvault.presets import SkyPreset, get_preset

# Spectral classes: (relative frequency, min temperature K, max temperature K)
_SPECTRAL = [
    (0.00003, 30000, 40000),  # O
    (0.0013, 11000, 28000),   # B
    (0.006, 7600, 10500),     # A
    (0.03, 6100, 7400),       # F
    (0.076, 5300, 5950),      # G
    (0.121, 4000, 5150),      # K
    (0.765, 2600, 3850),      # M
]


SS = 3  # terrain supersampling factor for clean silhouette edges


def _downsample(img: Image.Image, w: int, h: int) -> np.ndarray:
    small = img.resize((w, h), Image.Resampling.BOX)
    return np.asarray(small).astype(np.float64) / 255.0


def _grid(width: int, height: int):
    """Normalised coordinates: y in [0, 1] top->bottom, x in [0, aspect]."""
    aspect = width / height
    ys = (np.arange(height) + 0.5) / height
    xs = (np.arange(width) + 0.5) / height
    x, y = np.meshgrid(xs, ys)
    return x, y, aspect


def _bilinear_splat(buf: np.ndarray, xs: np.ndarray, ys: np.ndarray, vals: np.ndarray) -> None:
    """Add ``vals`` (N or Nx3) into ``buf`` (HxW or HxWx3) at sub-pixel positions."""
    h, w = buf.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = xs - x0
    fy = ys - y0
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                        (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi = x0 + dx
        yi = y0 + dy
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        if not ok.any():
            continue
        if buf.ndim == 3 and buf.flags.c_contiguous:
            # NumPy has a fast one-dimensional scatter loop. Accumulate into
            # the original array, preserving repeated hits in the same pixel.
            plane = buf.reshape(-1, buf.shape[2])
            index = (yi * w + xi)[ok]
            for channel in range(buf.shape[2]):
                np.add.at(plane[:, channel], index, (wgt * vals[:, channel])[ok])
        else:
            v = vals[ok] * (wgt[ok] if vals.ndim == 1 else wgt[ok][:, None])
            np.add.at(buf, (yi[ok], xi[ok]), v)


def spectral_colors(temp: np.ndarray, saturation: float = 0.85) -> np.ndarray:
    rgb = blackbody_rgb(temp)
    rgb = rgb / np.maximum(rgb.max(axis=-1, keepdims=True), 1e-6)
    lum = rgb.mean(axis=-1, keepdims=True)
    rgb = lum + (rgb - lum) * saturation
    return np.clip(rgb, 0.0, 1.0)


class StarField:
    """A seeded catalogue of stars with magnitudes, spectral temperatures and scintillation phases."""

    def __init__(self, seed: int, density: float = 1.0, fov_deg: float = 75.0,
                 galactic: bool = False, boost: float = 1.0, mw_angle_deg: float = 60.0):
        rng = np.random.default_rng(seed)
        self.fov = np.deg2rad(fov_deg)
        n = int(16000 * max(density, 0.0))
        v = rng.normal(size=(max(n * 3, 10), 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        v = v[v[:, 2] > 0.2][:int(n * 1.6)]
        u = rng.random(len(v))
        mag = -1.5 + 9.3 * u ** 0.42
        probs = np.array([s[0] for s in _SPECTRAL])
        cls = rng.choice(len(_SPECTRAL), size=len(v), p=probs / probs.sum())
        # naked-eye selection: brighter stars skew hotter
        hot = rng.random(len(v)) < np.clip(0.6 - 0.075 * mag, 0.02, 0.75)
        hot_p = np.array([0.01, 0.14, 0.30, 0.24, 0.16, 0.10, 0.05])
        cls = np.where(hot, rng.choice(len(_SPECTRAL), size=len(v), p=hot_p), cls)
        limits = np.asarray(_SPECTRAL)[cls, 1:3]
        temp = rng.uniform(limits[:, 0], limits[:, 1])
        self.dir, self.mag, self.temp = v, mag, np.asarray(temp, dtype=np.float64)
        self.phase = rng.random(len(v))
        self.phase2 = rng.random(len(v))
        self.rate = rng.integers(1, 5, size=len(v))
        if galactic and len(v):
            a = np.deg2rad(mw_angle_deg)
            # galactic latitude proxy: signed distance from the band plane through the view axis
            lat = np.abs(-v[:, 0] * np.sin(a) + v[:, 1] * np.cos(a))
            keep = rng.random(len(v)) < np.clip(0.42 + 0.58 * boost * np.exp(-(lat / 0.20) ** 2) * 0.9, 0, 1)
            for name in ("dir", "mag", "temp", "phase", "phase2", "rate"):
                setattr(self, name, getattr(self, name)[keep])

    def __len__(self) -> int:
        return len(self.mag)

    def project(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        d = self.dir
        f = (height / 2) / np.tan(self.fov / 2)
        px = width / 2 + f * d[:, 0] / d[:, 2]
        py = height / 2 + f * d[:, 1] / d[:, 2]
        return px, py


class SkyScene:
    """Precomputes time-independent layers so animation frames are fast and loop seamlessly."""

    def __init__(self, preset: str | SkyPreset = "milky-way-desert", seed: int | None = None,
                 loop_seconds: float = 6.0, **overrides):
        p = get_preset(preset).with_overrides(**overrides)
        self.p = p
        seed = p.seed if seed is None else seed
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = int(seed)
        if not math.isfinite(loop_seconds) or loop_seconds <= 0:
            raise ValueError("loop duration must be finite and positive")
        self.loop = float(loop_seconds)
        for key in ("star_density", "star_brightness", "aurora", "meteor_rate", "milkyway", "twinkle"):
            value = getattr(p, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and non-negative")
        if not 0 < p.trail_exposure_deg <= 360:
            raise ValueError("trail_exposure_deg must be in (0, 360]")
        exposure = p.extra.get("exposure", 1.0)
        if not math.isfinite(exposure) or exposure <= 0:
            raise ValueError("exposure must be finite and positive")
        self._cache: dict[tuple[int, int], dict] = {}

    def _static(self, width: int, height: int) -> dict:
        if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 2 for n in (width, height)):
            raise ValueError("width and height must be integers of at least 2 pixels")
        key = (width, height)
        layers = self._cache.get(key)
        if layers is None:
            # Release the old resolution before building the next preview.
            self.clear_cache()
            layers = self._build_static(width, height)
            self._cache = {key: layers}
        return layers

    def clear_cache(self) -> None:
        """Release retained layers without changing seed or render settings."""
        self._cache.clear()

    # ------------------------------------------------------------------ background
    def _sky_background(self, x, y) -> np.ndarray:
        p = self.p
        t = smoothstep(0.0, 1.0, y) ** 1.4
        zen = np.array(p.zenith)
        hor = np.array(p.horizon)
        img = zen[None, None] * (1 - t[..., None]) + hor[None, None] * t[..., None]
        if p.airglow > 0:
            band = np.exp(-((y - 0.84) / 0.11) ** 2)
            ripple = 0.7 + 0.6 * fbm(x * 2.0, y * 6.0, self.seed + 5, 3)
            img = img + np.array([0.012, 0.022, 0.015]) * (p.airglow * band * ripple)[..., None]
        img = img * (0.92 + 0.16 * fbm(x * 1.3, y * 1.3, self.seed + 9, 3))[..., None]
        return img

    def _milkyway_coords(self, x, y):
        p = self.p
        a = np.deg2rad(p.mw_angle_deg)
        cx, cy = p.mw_center
        cx = p.mw_center[0] * x.shape[1] / x.shape[0]
        dx, dy = x - cx, y - cy
        u = dx * np.cos(a) + dy * np.sin(a)
        v = -dx * np.sin(a) + dy * np.cos(a)
        v = v - 0.10 * u ** 2
        return u, v

    def _milkyway(self, x, y) -> np.ndarray:
        p = self.p
        if p.milkyway <= 0:
            return np.zeros(x.shape + (3,))
        u, v = self._milkyway_coords(x, y)
        s = self.seed
        w = p.mw_width
        halo = np.exp(-(v / (w * 2.3)) ** 2)
        band = np.exp(-(v / w) ** 2)
        core_u = np.exp(-((u - p.mw_core_pos) / 0.42) ** 2)
        bulge = np.exp(-((u - p.mw_core_pos) / 0.26) ** 2) * np.exp(-(v / (w * 1.25)) ** 2)
        clouds = smoothstep(0.30, 0.75, fbm(u * 3.2, v * 5.0, s + 21, 6, 0.55))
        fine = fbm(u * 9.0, v * 14.0, s + 22, 5, 0.5)
        warp = (fbm(u * 2.0, v * 3.0, s + 23, 4) - 0.5) * 0.10
        rift_c = 0.012 + 0.02 * np.sin(u * 4.0) + warp
        rift = np.exp(-((v - rift_c) / (w * 0.30)) ** 2)
        fil = ridged(u * 4.5, v * 7.0, s + 24, 5)
        dust = np.clip(rift * (0.55 + 0.9 * fil), 0, 1)
        dust2 = smoothstep(0.55, 0.85, fbm(u * 5.0 + 3, v * 8.0, s + 25, 5)) * band
        lum = (0.20 * halo + band * (0.35 + 0.65 * clouds) * (0.55 + 0.7 * fine)) * (0.55 + 0.75 * core_u)
        lum = lum + 0.85 * bulge * (0.5 + 0.6 * clouds)
        lum = lum * (1.0 - 0.82 * dust) * (1.0 - 0.45 * dust2)
        warm = np.array([1.00, 0.84, 0.64]) * np.array(p.mw_tint)
        cool = np.array([0.62, 0.72, 1.00])
        mix = np.clip(0.25 + 0.75 * core_u * np.exp(-(v / (w * 1.6)) ** 2), 0, 1)[..., None]
        col = cool[None, None] * (1 - mix) + warm[None, None] * mix
        img = lum[..., None] * col * 0.20 * p.milkyway
        ha = smoothstep(0.62, 0.86, fbm(u * 7.0, v * 9.0, s + 26, 4)) * bulge
        img = img + ha[..., None] * np.array([0.9, 0.25, 0.35]) * 0.10 * p.milkyway
        # unresolved star-cloud grain
        grain = smoothstep(0.62, 0.9, fbm(u * 40.0, v * 40.0, s + 27, 3)) * band * (0.4 + 0.6 * clouds)
        img = img + grain[..., None] * col * 0.05 * p.milkyway
        return img

    def _nebula(self, x, y, aspect) -> np.ndarray:
        p = self.p
        s = self.seed
        # double domain warp for turbulent, filamentary structure
        wx = fbm(x * 1.4, y * 1.4, s + 31, 5) - 0.5
        wy = fbm(x * 1.4 + 5.2, y * 1.4 + 1.3, s + 32, 5) - 0.5
        qx, qy = x + 0.45 * wx, y + 0.45 * wy
        vx = fbm(qx * 3.1 + 1.7, qy * 3.1 + 9.2, s + 41, 5) - 0.5
        vy = fbm(qx * 3.1 + 8.3, qy * 3.1 + 2.8, s + 42, 5) - 0.5
        rx, ry = qx + 0.22 * vx, qy + 0.22 * vy
        base = fbm(rx * 2.4, ry * 2.4, s + 33, 7, 0.58)
        detail = fbm(rx * 7.0, ry * 7.0, s + 34, 6, 0.55)
        fil = ridged(rx * 3.6, ry * 3.6, s + 35, 6)
        fine_fil = ridged(rx * 9.0, ry * 9.0, s + 43, 4)
        cx, cy = aspect * 0.46, 0.52
        r1 = np.exp(-(((x - cx) / (aspect * 0.36)) ** 2 + ((y - cy) / 0.42) ** 2))
        r2 = np.exp(-(((x - aspect * 0.82) / (aspect * 0.17)) ** 2 + ((y - 0.24) / 0.22) ** 2))
        r3 = np.exp(-(((x - aspect * 0.12) / (aspect * 0.16)) ** 2 + ((y - 0.80) / 0.22) ** 2))
        region = np.clip(0.25 + r1 + 0.75 * r2 + 0.6 * r3, 0, 1.4)
        dens = base * 0.62 + detail * 0.23 + fil * 0.15
        gas = smoothstep(0.40, 0.72, dens) ** 1.6 * region
        gas = gas * (0.45 + 0.75 * fil) * (0.75 + 0.5 * fine_fil)
        # emission line colours: H-alpha / SII (magenta-red) and OIII (teal)
        ha_mix = smoothstep(0.32, 0.68, fbm(rx * 1.7 + 9, ry * 1.7, s + 36, 4))
        warm = np.array([1.00, 0.16, 0.42])[None, None] * ha_mix[..., None] \
            + np.array([0.95, 0.26, 0.22])[None, None] * (1 - ha_mix[..., None])
        cool_mix = smoothstep(0.46, 0.72, fbm(rx * 2.2 - 4, ry * 2.2 + 2, s + 37, 4))
        col = warm * (1 - 0.9 * cool_mix[..., None]) + np.array([0.10, 0.80, 0.82])[None, None] * (0.9 * cool_mix[..., None])
        img = gas[..., None] * col * 0.95 * p.nebula
        # faint diffuse background glow of the same gas
        img = img + (smoothstep(0.30, 0.7, dens) * region)[..., None] * col * 0.10 * p.nebula
        # bright emission core with ionisation front
        core = np.exp(-(((x - cx) / (aspect * 0.11)) ** 2 + ((y - cy) / 0.12) ** 2))
        img = img + (core * smoothstep(0.35, 0.75, detail + 0.2 * fil))[..., None] * np.array([1.0, 0.55, 0.62]) * 0.55 * p.nebula
        # dark dust lanes and globules crossing the emission
        lane_w = (fbm(rx * 1.4 + 2, ry * 1.4 - 3, s + 38, 4) - 0.5) * 0.25
        lane = np.exp(-((y - 0.64 - 0.25 * (x - cx) - lane_w) / 0.055) ** 2)
        lane2 = np.exp(-((y - 0.30 + 0.18 * (x - cx) + lane_w * 0.7) / 0.040) ** 2)
        glob = smoothstep(0.62, 0.80, fbm(rx * 6.0 + 7, ry * 6.0, s + 44, 5))
        dust_fil = 0.45 + 0.8 * ridged(rx * 5, ry * 5, s + 39, 4)
        dust = np.clip((lane * dust_fil + 0.85 * lane2 * dust_fil) * region + 0.7 * glob * region * smoothstep(0.45, 0.7, dens),
                       0, 0.95)
        img = img * (1 - dust[..., None])
        # faint blue reflection nebulosity in the outskirts
        refl = smoothstep(0.55, 0.8, fbm(rx * 3.0 + 11, ry * 3.0, s + 40, 5)) * np.clip(1 - region, 0, 1)
        img = img + refl[..., None] * np.array([0.25, 0.35, 0.75]) * 0.06
        return img

    def _moon(self, x, y, aspect) -> tuple[np.ndarray, np.ndarray]:
        p = self.p
        if p.moon <= 0:
            return np.zeros(x.shape + (3,)), np.zeros(x.shape)
        mx, my = p.moon_pos[0] * aspect, p.moon_pos[1]
        r = p.moon_radius
        dx, dy = x - mx, y - my
        d = np.sqrt(dx * dx + dy * dy)
        img = np.zeros(x.shape + (3,))
        halo = np.exp(-((d - r) / (r * 0.55)) ** 2) * (d > r * 0.98)
        wide = np.exp(-(d / (r * 3.2)) ** 2)
        img += halo[..., None] * np.array([0.60, 0.18, 0.07]) * 0.20
        img += wide[..., None] * np.array([0.30, 0.12, 0.08]) * 0.05
        nz = np.sqrt(np.clip(1 - (d / r) ** 2, 0, 1))
        nx, ny = dx / r, dy / r
        s = self.seed
        lx, ly = nx * 2.2, ny * 2.2
        maria = smoothstep(0.50, 0.62, fbm(lx * 1.1 + 3, ly * 1.1, s + 51, 5, 0.55))
        high = fbm(lx * 5.0, ly * 5.0, s + 52, 6, 0.5)
        craters = ridged(lx * 9.0, ly * 9.0, s + 53, 4)
        albedo = 0.95 - 0.55 * maria + 0.18 * (high - 0.5) + 0.10 * (craters - 0.5)
        limb = 1.0 - nz
        shade = 0.55 + 0.45 * nz ** 0.6
        base = np.array([1.0, 0.15, 0.03])
        edge = np.array([1.0, 0.34, 0.09])
        col = base[None, None] * (1 - limb[..., None] ** 2) + edge[None, None] * limb[..., None] ** 2
        umbra = np.clip(0.5 + 0.5 * (0.6 * nx - 0.8 * ny), 0, 1)
        dark = (0.30 + 0.70 * umbra ** 1.3)[..., None]
        surf = albedo[..., None] ** 1.3 * shade[..., None] * col * dark * 0.50
        aa = np.clip((r - d) / (1.5 / y.shape[0]) + 0.5, 0, 1)
        img = img * (1 - aa[..., None]) + surf * aa[..., None]
        return img * p.moon, aa

    # ------------------------------------------------------------------ terrain
    def _terrain_mask(self, width: int, height: int, x, y, aspect):
        """Return (silhouette mask 0..1, snow mask, detail dict)."""
        p = self.p
        s = self.seed
        h, w = height, width
        img = Image.new("L", (w * SS, h * SS), 0)
        draw = ImageDraw.Draw(img)
        xs = (np.arange(w) + 0.5) / h
        hy = p.horizon_y
        zero = np.zeros(x.shape)
        detail: dict = {}
        if p.terrain == "mesas":
            # distant canyon rim with flat-topped mesas, sloping talus and buttes
            rim = np.full_like(xs, hy - 0.010)
            rim -= 0.010 * (fbm(xs * 5.0, np.zeros_like(xs), s + 62, 3) - 0.5)
            for cx, cw, chh, slope in ((0.17, 0.13, 0.085, 0.35), (0.46, 0.05, 0.050, 0.5),
                                      (0.78, 0.17, 0.070, 0.35), (1.02, 0.08, 0.055, 0.45)):
                u = np.abs(xs - cx * aspect) / (cw * aspect)
                top = np.clip((1.0 + slope - u) / slope, 0.0, 1.0)
                rim -= chh * top
            rim += 0.004 * np.round(2.0 * fbm(xs * 14.0, np.zeros_like(xs), s + 63, 2)) / 2.0
            self._fill_profile(draw, rim, h)
            far = _downsample(img, w, h)
            floor = hy + 0.050 - 0.014 * fbm(xs * 2.5, np.zeros_like(xs), s + 64, 3)
            # a couple of foreground boulders / scrub silhouettes on the desert floor
            floor -= 0.018 * np.exp(-((xs - 0.30 * aspect) / 0.035) ** 2)
            floor -= 0.012 * np.exp(-((xs - 0.86 * aspect) / 0.025) ** 2)
            self._fill_profile(draw, floor, h)
            full = _downsample(img, w, h)
            detail["rim"] = rim
            detail["floor"] = floor
            return full, zero, far, detail
        if p.terrain == "fjord":
            ridge = ridged(xs * 2.2, np.full_like(xs, 1.7), s + 64, 5)
            sharp = ridged(xs * 5.5, np.full_like(xs, 4.3), s + 65, 4)
            peaks = p.water_y + 0.012 - 0.04 - 0.27 * ridge ** 1.5 - 0.06 * sharp ** 2
            peaks += 0.010 * (fbm(xs * 18, np.zeros_like(xs), s + 66, 3) - 0.5)
            peaks = np.minimum(peaks, p.water_y - 0.004)
            self._fill_profile(draw, peaks, h, bottom=p.water_y + 0.003)
            full = _downsample(img, w, h)
            yy = (np.arange(h) + 0.5)[:, None] / h
            depth = yy - peaks[None, :]
            # snow line: snow on the upper slopes, streaking down gullies
            gully = fbm(x * 20.0 + y * 12.0, y * 14.0, s + 67, 4)
            snow_depth = 0.05 + 0.13 * gully ** 1.5 + 0.05 * ridge[None, :] ** 2
            snow_m = (depth > -0.002) & (depth < snow_depth) & (full > 0.5)
            snow = snow_m.astype(np.float64) * smoothstep(0.25, 0.6, gully + 0.25)
            detail["peaks"] = peaks
            detail["ridge"] = ridge
            return full, np.clip(snow, 0, 1), full, detail
        if p.terrain == "hills":
            hills = hy + 0.03 - 0.05 * fbm(xs * 2.0, np.full_like(xs, 4.2), s + 67, 4)
            self._fill_profile(draw, hills, h)
            full = _downsample(img, w, h)
            return full, zero, full, detail
        if p.terrain == "pines":
            ground = hy + 0.08 - 0.03 * fbm(xs * 2.0, np.full_like(xs, 2.2), s + 68, 3)
            self._fill_profile(draw, ground, h)
            rng = np.random.default_rng(s + 69)
            px = -0.02
            while px < aspect + 0.02:
                th = rng.uniform(0.12, 0.30)
                base = float(np.interp(px, xs, ground)) + 0.01
                self._pine(draw, px * h * SS, base * h * SS, th * h * SS, th * rng.uniform(0.28, 0.38) * h * SS)
                px += rng.uniform(0.025, 0.07)
            for fx, fh in ((0.04, 0.42), (aspect - 0.06, 0.46)):
                self._pine(draw, fx * h * SS, (hy + 0.2) * h * SS, fh * h * SS, fh * 0.33 * h * SS)
            full = _downsample(img, w, h)
            return full, zero, full, detail
        return zero, zero, zero, detail

    @staticmethod
    def _fill_profile(draw: ImageDraw.ImageDraw, profile: np.ndarray, h: int, bottom: float = 1.0) -> None:
        pts = [(i * SS + SS / 2, float(profile[i]) * h * SS) for i in range(len(profile))]
        yb = bottom * h * SS + SS
        draw.polygon([(0, yb), *pts, ((len(profile) - 1) * SS + SS, yb)], fill=255)

    @staticmethod
    def _pine(draw: ImageDraw.ImageDraw, cx: float, base: float, th: float, tw: float) -> None:
        tiers = 5
        for k in range(tiers):
            top = base - th + k * th / tiers * 0.85
            bot = top + th / tiers * 1.35
            half = tw * (k + 1) / tiers * 0.5
            jag = half * 0.18
            draw.polygon([(cx, top), (cx - half, bot), (cx - half * 0.5, bot - jag),
                          (cx + half * 0.5, bot - jag), (cx + half, bot)], fill=255)
        draw.rectangle([cx - tw * 0.04, base - th * 0.1, cx + tw * 0.04, base + 2], fill=255)

    def _build_static(self, width: int, height: int) -> dict:
        p = self.p
        x, y, aspect = _grid(width, height)
        st: dict = {"x": x, "y": y, "aspect": aspect}
        moon, moon_mask = self._moon(x, y, aspect)
        # The lunar surface already includes its subpixel coverage. Occlude all
        # distant sources, including diffuse emission, before adding the Moon.
        background = self._sky_background(x, y)
        if p.mode == "nebula":
            background += self._nebula(x, y, aspect)
        if p.milkyway > 0:
            background += self._milkyway(x, y)
        background *= 1 - moon_mask[..., None]
        background += moon
        st["background"] = background
        st["moon_mask"] = moon_mask
        terr, snow, far, detail = self._terrain_mask(width, height, x, y, aspect)
        st["terrain"] = terr
        rows = np.flatnonzero(terr.any(axis=1))
        band = slice(int(rows[0]), int(rows[-1]) + 1) if rows.size else slice(0, 0)
        st["terrain_band"] = band
        if rows.size:
            colors = self._terrain_colors(st, band, snow, far, detail)
            st["terrain_rgb"] = colors * terr[band, :, None]
        st["stars"] = StarField(self.seed + 1, p.star_density, galactic=p.milkyway > 0.3 or p.mode == "nebula",
                                boost=p.milkyway_star_boost, mw_angle_deg=p.mw_angle_deg)
        st["meteors"] = self._meteor_events()
        return st

    # ------------------------------------------------------------------ stars
    def _star_layer(self, st: dict, t: float, width: int, height: int) -> np.ndarray:
        p = self.p
        sf: StarField = st["stars"]
        px, py = sf.project(width, height)
        phase = (t / self.loop) % 1.0
        flux = 10 ** (-0.4 * (sf.mag - 1.0)) * 0.26 * p.star_brightness
        flux = np.maximum(flux, 0.010 * p.star_brightness * (sf.mag < 7.2))
        if p.twinkle > 0:
            elev = 1.0 - py / height
            amp = p.twinkle * (0.05 + 0.22 * (1 - np.clip(elev, 0, 1)) ** 1.5)
            tw = np.sin(2 * np.pi * (sf.rate * phase + sf.phase))
            tw2 = np.sin(2 * np.pi * ((sf.rate + 2) * phase + sf.phase2))
            flux = flux * np.clip(1.0 + amp * (0.65 * tw + 0.35 * tw2), 0.2, None)
        cols = spectral_colors(sf.temp)
        buf = np.zeros((height, width, 3))
        ok = (px > -20) & (px < width + 20) & (py > -20) & (py < height + 20)
        if p.moon > 0:
            mx = p.moon_pos[0] * st["aspect"] * height
            my = p.moon_pos[1] * height
            dm = np.sqrt((px - mx) ** 2 + (py - my) ** 2) / height
            ok &= dm > p.moon_radius * 0.97
        _bilinear_splat(buf, px[ok] - 0.5, py[ok] - 0.5, flux[ok, None] * cols[ok])
        scale = height / 720.0
        img = gaussian_blur(buf, 0.62 * scale) + gaussian_blur(buf, 2.2 * scale) * 0.55
        if p.spikes > 0:
            bright = ok & (sf.mag < 1.3)
            if bright.any():
                img += self._spikes(px[bright], py[bright], flux[bright], cols[bright], width, height) * p.spikes
        return img

    @staticmethod
    def _spikes(px, py, flux, cols, width, height) -> np.ndarray:
        buf = np.zeros((height, width, 3))
        scale = height / 720.0
        for sx, sy, fl, c in zip(px, py, flux, cols, strict=True):
            strength = min(fl, 6.0) * 0.075
            length = max(2, int((10 + 9 * min(fl, 5.0)) * scale))
            x0, x1 = max(0, int(sx) - length), min(width, int(sx) + length + 1)
            y0, y1 = max(0, int(sy) - length), min(height, int(sy) + length + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            gx = np.arange(x0, x1) + 0.5 - sx
            gy = np.arange(y0, y1) + 0.5 - sy
            dx, dy = gx[None, :], gy[:, None]
            thick = 0.55 * scale
            horiz = np.exp(-np.abs(dx) / (length * 0.35)) * np.exp(-(dy / thick) ** 2)
            vert = np.exp(-np.abs(dy) / (length * 0.35)) * np.exp(-(dx / thick) ** 2)
            d1 = (dx - dy) / np.sqrt(2)
            d2 = (dx + dy) / np.sqrt(2)
            diag = 0.25 * (np.exp(-np.abs(d2) / (length * 0.18)) * np.exp(-(d1 / thick) ** 2)
                           + np.exp(-np.abs(d1) / (length * 0.18)) * np.exp(-(d2 / thick) ** 2))
            buf[y0:y1, x0:x1] += (horiz + vert + diag)[..., None] * c[None, None] * strength
        return buf

    def _trail_layer(self, st: dict, t: float, width: int, height: int) -> np.ndarray:
        """Integrate a trailing exposure in a pole-centred projection.

        One animation cycle represents one sidereal rotation. In raster
        coordinates y increases downward, so the northern sky moves toward
        decreasing angles. The pole itself emits no light.
        """
        p = self.p
        sf: StarField = st["stars"]
        px, py = sf.project(width, height)
        cx, cy = p.polaris[0] * width, p.polaris[1] * height
        r = np.hypot(px - cx, py - cy)
        phase = (t / self.loop) % 1.0
        end = np.arctan2(py - cy, px - cx) - 2 * np.pi * phase
        exposure = np.deg2rad(p.trail_exposure_deg)
        flux = 10 ** (-0.4 * (sf.mag - 1.0)) * 0.22 * p.star_brightness
        cols = spectral_colors(sf.temp, 1.0)
        radius = np.hypot(max(cx, width - cx), max(cy, height - cy))
        idx = np.where(r <= radius + 1)[0]
        buf = np.zeros((height, width, 3))
        if len(idx) == 0 or p.star_brightness == 0:
            return buf
        r, end = r[idx], end[idx]
        # Short inner arcs need fewer samples. Average each star's flux over
        # its own exposure, with a display gain proportional to pixel scale.
        steps = np.maximum(1, np.ceil(exposure * r / 0.7).astype(int))
        gain = 85.0 * (height / 720.0)
        colours = flux[idx, None] * cols[idx] * (gain / steps[:, None])
        # Bound working memory while vectorising subpixel midpoint samples.
        block = max(1, 131072 // int(steps.max()))
        for start in range(0, len(r), block):
            counts = steps[start:start + block]
            group = np.repeat(np.arange(len(counts)), counts)
            star = start + group
            offset = np.cumsum(counts) - counts
            frac = (np.arange(len(star)) - offset[group] + 0.5) / steps[star]
            ang = end[star] + exposure * frac
            sx = cx + r[star] * np.cos(ang)
            sy = cy + r[star] * np.sin(ang)
            _bilinear_splat(buf, sx - 0.5, sy - 0.5, colours[star])
        scale = height / 720.0
        return gaussian_blur(buf, 0.6 * scale) + gaussian_blur(buf, 2.0 * scale) * 0.35

    # ------------------------------------------------------------------ aurora
    def _aurora(self, st: dict, t: float) -> np.ndarray:
        p = self.p
        x, y = st["x"], st["y"]
        if p.aurora <= 0:
            return np.zeros(x.shape + (3,))
        phase = (t / self.loop) % 1.0
        s = self.seed
        img = np.zeros(x.shape + (3,))
        green = np.array([0.16, 1.00, 0.46])
        teal = np.array([0.20, 0.85, 0.70])
        violet = np.array([0.62, 0.30, 0.98])
        magenta = np.array([0.85, 0.25, 0.70])
        for ci, (depth, amp, inten) in enumerate(((0.0, 1.0, 1.0), (0.35, 0.7, 0.55), (-0.3, 0.5, 0.35))):
            drift = loop_fbm(x * 0.9 + depth * 3, np.zeros_like(x) + ci * 2.0, phase, s + 71 + ci, 3, 0.6)
            base = p.aurora_base + 0.06 * np.sin(x * 2.4 + ci * 1.7) + 0.10 * (drift - 0.5) - 0.05 * ci
            fold = loop_fbm(x * 1.8 + ci, np.full_like(x, 0.3 * ci), phase, s + 75 + ci, 4, 0.7)
            u = x + 0.22 * (fold - 0.5) * amp + 0.05 * (y - base)
            rays = smoothstep(0.30, 0.78, loop_fbm(u * 22.0, (y - base) * 1.2 + ci * 5.0, phase, s + 80 + ci, 4, 0.5))
            fine = loop_fbm(u * 60.0, (y - base) * 0.8, phase, s + 85 + ci, 3, 0.4)
            rays = rays * (0.55 + 0.75 * fine)
            env = smoothstep(0.25, 0.75, loop_fbm(u * 1.3, np.full_like(x, ci * 3.3), phase, s + 90 + ci, 3, 0.9))
            hgt = p.aurora_height * (0.7 + 0.6 * fold)
            alt = (base - y) / hgt
            lower = smoothstep(-0.03, 0.015, alt)
            upper = np.exp(-np.clip(alt, 0, None) * 2.2)
            vert = lower * upper * np.where(alt < 0, np.exp(alt * 40), 1.0)
            inten_c = rays * (0.25 + 0.95 * env) * vert * inten
            top_mix = smoothstep(0.35, 1.0, alt)[..., None]
            col = green[None, None] * (1 - top_mix) + violet[None, None] * top_mix
            fringe = np.exp(-(alt / 0.05) ** 2)[..., None]
            col = col * (1 - 0.45 * fringe) + magenta[None, None] * 0.45 * fringe
            col = col * (1 - 0.3 * ci) + teal[None, None] * 0.3 * ci
            img += inten_c[..., None] * col * (0.9 if ci == 0 else 0.5)
        scale = y.shape[0] / 720.0
        img = img * 0.85 + gaussian_blur(img, 6.0 * scale) * 0.45
        return img * p.aurora

    # ------------------------------------------------------------------ meteors
    def _meteor_events(self) -> list[dict]:
        p = self.p
        if p.meteor_rate <= 0:
            return []
        rng = np.random.default_rng(self.seed + 3)
        n = max(1, int(round(9 * p.meteor_rate)))
        events = []
        for i in range(n):
            events.append({
                "t0": (i + rng.uniform(0.1, 0.9)) / n,
                "life": rng.uniform(0.10, 0.18),
                "ang": rng.uniform(-0.3, 2 * np.pi),
                "dist": rng.uniform(0.22, 0.75),
                "len": rng.uniform(0.16, 0.34),
                "bright": rng.uniform(0.5, 1.0) ** 1.5 + 0.25,
                "hue": rng.uniform(0, 1),
            })
        return events

    def _meteors(self, st: dict, t: float, width: int, height: int, still: bool = False) -> np.ndarray:
        p = self.p
        img = np.zeros((height, width, 3))
        if p.meteor_rate <= 0:
            return img
        phase = (t / self.loop) % 1.0
        aspect = st["aspect"]
        rx, ry = p.radiant[0] * aspect, p.radiant[1]
        scale = height / 720.0
        yy, xx = np.mgrid[0:height, 0:width]
        xx = (xx + 0.5) / height
        yy = (yy + 0.5) / height
        schedule: list[tuple[dict, float]] = []
        if still:
            for k, e in enumerate(st["meteors"][:6]):
                schedule.append((e, 0.45 + 0.5 * ((k * 0.37) % 1.0)))
        else:
            for e in st["meteors"]:
                dt = (phase - e["t0"]) % 1.0
                if dt < e["life"] * 2.2:
                    schedule.append((e, dt / e["life"]))
        for e, prog in schedule:
            dx = np.cos(e["ang"]) * 0.6 + (0.5 * aspect - rx)
            dy = np.sin(e["ang"]) * 0.6 + (0.5 - ry)
            norm = np.hypot(dx, dy) + 1e-9
            dx, dy = dx / norm, dy / norm
            dist = e["dist"] + prog * 0.55
            hx, hyy = rx + dx * dist, ry + dy * dist
            length = e["len"] * min(1.0, 0.3 + prog)
            tx, ty = hx - dx * length, hyy - dy * length
            if prog < 1.0:
                fade = float(smoothstep(0.0, 0.15, np.array(prog)))
            else:
                fade = max(0.0, 1.0 - (prog - 1.0) / 1.2) ** 2
            if fade <= 0:
                continue
            vx, vy = hx - tx, hyy - ty
            l2 = vx * vx + vy * vy + 1e-9
            tt = np.clip(((xx - tx) * vx + (yy - ty) * vy) / l2, 0, 1)
            d = np.hypot(xx - (tx + tt * vx), yy - (ty + tt * vy)) * height
            streak = tt ** 2.2
            core = np.exp(-(d / (0.9 * scale)) ** 2) * streak
            glow = np.exp(-(d / (3.0 * scale)) ** 2) * streak * 0.35
            head_d = np.hypot(xx - hx, yy - hyy) * height
            alive = 1.0 if prog < 1 else 0.0
            head = np.exp(-(head_d / (1.6 * scale)) ** 2) * min(1.0, prog * 3) * alive
            head_glow = np.exp(-(head_d / (6.0 * scale)) ** 2) * 0.5 * alive
            head_col = np.array([0.85, 1.0, 0.80])
            tail_col = np.array([0.55, 0.95, 0.55]) * (1 - e["hue"]) + np.array([1.0, 0.82, 0.40]) * e["hue"]
            b = e["bright"] * fade
            img += (core + glow)[..., None] * tail_col * b * 0.9
            img += (head * 1.6 + head_glow * 0.6)[..., None] * head_col * b
        return img

    # ------------------------------------------------------------------ compose
    def _reflect(self, img: np.ndarray, st: dict, t: float, wy: float) -> np.ndarray:
        h, w = img.shape[:2]
        x, y = st["x"], st["y"]
        phase = (t / self.loop) % 1.0
        rows = np.arange(h)
        wy_px = wy * h
        mirror = np.clip(np.round(2 * wy_px - rows).astype(int), 0, h - 1)
        src = img.copy()
        terr = st["terrain"]
        if terr.any():
            # mountains are opaque: reflect their shaded faces too
            shaded = self._apply_terrain(img, st)
            src = np.where(terr[..., None] > 0.5, shaded, src)
        refl = src[mirror]
        ripple = loop_fbm(x * 6.0, y * 40.0, phase, self.seed + 95, 3, 0.5) - 0.5
        ripple2 = loop_fbm(x * 14.0, y * 90.0, phase + 0.37, self.seed + 97, 2, 0.5) - 0.5
        amp = np.clip((y - wy) * 5.0, 0, 1)
        shift = np.round((ripple * 7.0 + ripple2 * 2.5) * (h / 720.0) * amp).astype(int)
        cols = np.clip(np.arange(w)[None, :] + shift, 0, w - 1)
        refl = np.take_along_axis(refl, np.repeat(cols[..., None], 3, axis=2), axis=1)
        refl = gaussian_blur(refl, 1.0 * h / 720.0)
        depth = np.clip((y - wy) / max(1 - wy, 1e-3), 0, 1)
        shimmer = 0.8 + 0.45 * loop_fbm(x * 10.0, y * 60.0, phase, self.seed + 96, 3, 0.5)
        water = np.array([0.0012, 0.0026, 0.0048])[None, None] + refl * (0.62 * (1 - 0.45 * depth) * shimmer)[..., None]
        m = smoothstep(wy - 0.0015, wy + 0.0015, y)[..., None]
        return img * (1 - m) + water * m

    def render_linear(self, t: float, width: int, height: int, still: bool = False) -> np.ndarray:
        if not math.isfinite(t):
            raise ValueError("time must be finite")
        p = self.p
        st = self._static(width, height)
        stars = self._trail_layer(st, t, width, height) if p.mode == "trails" else self._star_layer(st, t, width, height)
        stars = stars * (1 - st["moon_mask"][..., None])
        img = st["background"] + stars + self._aurora(st, t)
        img = img + self._meteors(st, t, width, height, still)
        terr = st["terrain"]
        if terr.any() and not p.water:
            img = self._apply_terrain(img, st)
        if p.water:
            img = self._reflect(img, st, t, p.water_y)
            # mountains stand in front of the water and cast a faint reflection
            img = self._apply_terrain(img, st)
        return img

    def _apply_terrain(self, img: np.ndarray, st: dict) -> np.ndarray:
        band = st["terrain_band"]
        if band.stop == 0:
            return img
        out = img.copy()
        out[band] *= 1 - st["terrain"][band, :, None]
        out[band] += st["terrain_rgb"]
        return out

    def _terrain_colors(self, st: dict, band: slice, snow: np.ndarray, far: np.ndarray,
                        detail: dict) -> np.ndarray:
        """Shade only occupied rows once. Blur masks before cropping their edges."""
        p = self.p
        height = st["y"].shape[0]
        x, y = st["x"][band], st["y"][band]
        terr = st["terrain"][band]
        sil = np.array([0.0006, 0.0007, 0.0011])
        terr_col = np.broadcast_to(sil, (*terr.shape, 3))
        if p.terrain == "mesas":
            # faint airglow rim along the canyon edge, and subtle rock texture on the near floor
            far_only = np.clip(far[band], 0, 1)
            floor_mask = np.clip(terr - far[band], 0, 1)
            rim_glow = np.array([0.010, 0.009, 0.012])
            edge = gaussian_blur(far, 3.0 * height / 720.0)[band]
            terr_col = terr_col + rim_glow[None, None] * (far_only * (1 - edge) * 2.0)[..., None]
            rock = 0.7 + 0.6 * fbm(x * 9.0, y * 30.0, self.seed + 70, 4)
            terr_col = terr_col + (np.array([0.0022, 0.0020, 0.0024])[None, None] * (rock * floor_mask)[..., None])
            del edge
        if p.terrain == "fjord":
            peaks = detail["peaks"]
            ridge = detail["ridge"]
            depth = np.clip(y - peaks[None, :], 0, None)
            # slope estimate along x: lit faces vs shadowed faces
            slope = np.gradient(gaussian_blur(peaks[None, :], 4.0 * height / 720.0)[0]) * height
            lit = np.clip(0.55 - 0.45 * np.tanh(slope * 0.8), 0.1, 1.0)[None, :]
            gully = fbm(x * 16.0 + y * 9.0, y * 12.0 - x * 5.0, self.seed + 71, 4)
            strata = 0.85 + 0.3 * fbm(x * 6.0, y * 40.0, self.seed + 72, 3)
            rock_l = (0.35 + 0.65 * lit) * (0.55 + 0.9 * gully) * strata * np.exp(-depth * 4.0)
            rock = np.array([0.0060, 0.0080, 0.0130])[None, None] * rock_l[..., None] + sil[None, None] * 1.5
            snow_l = (0.45 + 0.55 * lit) * (0.7 + 0.6 * gully) * (0.8 + 0.4 * ridge[None, :])
            snow_col = np.array([0.11, 0.15, 0.21])[None, None] * snow_l[..., None]
            snow_col = snow_col + np.array([0.012, 0.050, 0.034])[None, None] * min(p.aurora, 1.5) * snow_l[..., None]
            snow_soft = gaussian_blur(snow, 0.6)[band]
            terr_col = rock * (1 - snow_soft[..., None]) + snow_col * snow_soft[..., None]
        return terr_col

    def render(self, t: float = 0.0, width: int = 1280, height: int = 720, still: bool = False) -> np.ndarray:
        """Render a frame as float sRGB in [0, 1], shape (height, width, 3)."""
        lin = self.render_linear(t, width, height, still)
        return tonemap(lin, exposure=float(self.p.extra.get("exposure", 1.0)), seed=self.seed)


def tonemap(lin: np.ndarray, exposure: float = 1.0, seed: int = 0) -> np.ndarray:
    """Extended Reinhard tonemap to sRGB [0, 1] with stable triangular dithering (no banding)."""
    x = np.maximum(lin, 0.0) * exposure * 1.15
    white = 4.0
    m = np.clip(x * (1 + x / (white * white)) / (1 + x), 0, 1)
    srgb = np.where(m <= 0.0031308, m * 12.92, 1.055 * np.power(m, 1 / 2.4) - 0.055)
    h, w = srgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = (hash01(xx, yy, seed + 999) + hash01(xx, yy, seed + 1999) - 1.0) / 255.0
    return np.clip(srgb + d[..., None], 0.0, 1.0)


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def render_frame(preset: str | SkyPreset = "milky-way-desert", t: float = 0.0, width: int = 1280,
                 height: int = 720, seed: int | None = None, **overrides) -> np.ndarray:
    """Render one still frame as float sRGB in [0, 1]."""
    return SkyScene(preset, seed=seed, **overrides).render(t, width, height, still=True)
