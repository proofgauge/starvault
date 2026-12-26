"""Seeded, resolution-independent procedural noise for starvault (NumPy only)."""

from __future__ import annotations

import numpy as np


def hash01(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic 32-bit integer hash mapped to [0, 1)."""
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263
         + (int(seed) & 0xFFFFFFFF) * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    h = h ^ (h >> 15)
    return h.astype(np.float64) / 4294967296.0


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def value_noise(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Smooth value noise in [0, 1] on a unit lattice."""
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = _fade(x - x0)
    fy = _fade(y - y0)
    ix = x0.astype(np.int64)
    iy = y0.astype(np.int64)
    v00 = hash01(ix, iy, seed)
    v10 = hash01(ix + 1, iy, seed)
    v01 = hash01(ix, iy + 1, seed)
    v11 = hash01(ix + 1, iy + 1, seed)
    a = v00 + (v10 - v00) * fx
    b = v01 + (v11 - v01) * fx
    return a + (b - a) * fy


def fbm(x: np.ndarray, y: np.ndarray, seed: int, octaves: int = 5, gain: float = 0.5,
        lacunarity: float = 2.0) -> np.ndarray:
    """Fractal Brownian motion of value noise, normalised to roughly [0, 1]."""
    total = np.zeros(np.broadcast(x, y).shape, dtype=np.float64)
    amp, norm, freq = 1.0, 0.0, 1.0
    for o in range(octaves):
        total += amp * value_noise(x * freq + 17.3 * o, y * freq - 9.1 * o, seed + 101 * o)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def ridged(x: np.ndarray, y: np.ndarray, seed: int, octaves: int = 5) -> np.ndarray:
    """Ridged multifractal (sharp filaments), roughly [0, 1]."""
    total = np.zeros(np.broadcast(x, y).shape, dtype=np.float64)
    amp, norm, freq = 1.0, 0.0, 1.0
    for o in range(octaves):
        n = value_noise(x * freq + 3.7 * o, y * freq + 5.9 * o, seed + 57 * o)
        total += amp * (1.0 - np.abs(2.0 * n - 1.0)) ** 2
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


def loop_fbm(x: np.ndarray, y: np.ndarray, phase: float, seed: int, octaves: int = 5,
             radius: float = 0.8, gain: float = 0.5) -> np.ndarray:
    """fBm that evolves seamlessly as ``phase`` goes 0 -> 1 (circular path in noise space)."""
    a = 2.0 * np.pi * phase
    return fbm(x + radius * np.cos(a), y + radius * np.sin(a), seed, octaves, gain)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of a 2-D or HxWxC float array (reflect padding)."""
    if sigma <= 0:
        return img
    radius = max(1, int(np.ceil(3.0 * sigma)))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    out = img.astype(np.float64)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="reflect")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i, w in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out


def blackbody_rgb(temp_k: np.ndarray | float) -> np.ndarray:
    """Approximate black-body colour (Tanner Helland fit), linear RGB in [0, 1], shape (..., 3)."""
    t = np.clip(np.asarray(temp_k, dtype=np.float64), 1000.0, 40000.0) / 100.0
    r = np.where(t <= 66, 255.0, 329.698727446 * np.power(np.maximum(t - 60, 1e-3), -0.1332047592))
    g = np.where(t <= 66, 99.4708025861 * np.log(np.maximum(t, 1e-3)) - 161.1195681661,
                 288.1221695283 * np.power(np.maximum(t - 60, 1e-3), -0.0755148492))
    b = np.where(t >= 66, 255.0, np.where(t <= 19, 0.0,
                 138.5177312231 * np.log(np.maximum(t - 10, 1e-3)) - 305.0447927307))
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb, 0.0, 255.0) / 255.0
    return rgb ** 2.2
