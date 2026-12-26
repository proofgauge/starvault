"""Bound working data across repeated exports and preview resizes."""

import numpy as np
import pytest

from starvault import SkyScene
from starvault.export import frame_times, iter_frames
from starvault.presets import PRESET_NAMES


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_resize_evicts_and_can_reproduce_every_preset(name):
    scene = SkyScene(name, seed=33)
    initial = scene.render(0.7, 96, 54)
    for w in (84, 95, 128, 160):
        scene.render(0.2, w, 60)
        assert list(scene._cache) == [(w, 60)]
    scene.clear_cache()
    assert not scene._cache
    assert np.array_equal(initial, scene.render(0.7, 96, 54))


@pytest.mark.parametrize("preset", ["milky-way-desert", "aurora-fjord"])
def test_shade_terrain_once_including_water_reflection(monkeypatch, preset):
    scene = SkyScene(preset)
    calls = []
    shade = scene._terrain_colors

    def counted(*args):
        calls.append(args[1])
        return shade(*args)

    monkeypatch.setattr(scene, "_terrain_colors", counted)
    first = scene.render_linear(0.25, 128, 96)
    scene.render_linear(0.5, 128, 96)
    assert np.array_equal(first, scene.render_linear(0.25, 128, 96))
    assert len(calls) == 1
    assert 0 < calls[0].start < calls[0].stop <= 96


def test_stream_matches_explicit_times_without_building_a_schedule(monkeypatch):
    times = frame_times(0.26, 10)
    scene = SkyScene(loop_seconds=0.26)
    expected = [scene.render(t, 96, 54) for t in times]
    monkeypatch.setattr("starvault.export.frame_times", lambda *args: pytest.fail("built full list"))
    events = []
    frames = iter_frames(width=96, height=54, duration=0.26, fps=10,
                         progress=lambda i, n: events.append((i, n)))
    for actual, reference in zip(frames, expected, strict=True):
        assert np.array_equal(actual, np.floor(reference * 255 + 0.5))
    assert events == [(1, 3), (2, 3), (3, 3)]
