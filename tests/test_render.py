import numpy as np
import pytest

from starvault import PRESET_NAMES, PRESETS, SkyScene, get_preset, render_frame, to_uint8
from starvault.noise import blackbody_rgb, fbm, gaussian_blur, hash01, loop_fbm, ridged
from starvault.render import StarField, spectral_colors, tonemap

W, H = 160, 90


def test_six_presets():
    assert len(PRESET_NAMES) == 6
    assert set(PRESET_NAMES) == {
        "milky-way-desert", "aurora-fjord", "perseid-shower",
        "polar-trails", "lunar-eclipse", "nebula-deep",
    }


def test_unknown_preset_raises():
    with pytest.raises(ValueError):
        get_preset("nope")


def test_unknown_override_raises():
    with pytest.raises(ValueError):
        SkyScene("milky-way-desert", bogus=1)


def test_get_preset_passthrough():
    p = PRESETS["aurora-fjord"]
    assert get_preset(p) is p


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_each_preset_renders_valid_image(name):
    img = SkyScene(name).render(PRESETS[name].still_time, W, H, still=True)
    assert img.shape == (H, W, 3)
    assert img.dtype == np.float64 or np.issubdtype(img.dtype, np.floating)
    assert np.isfinite(img).all()
    assert img.min() >= 0.0 and img.max() <= 1.0
    # night skies are dark overall but not empty
    assert 0.005 < img.mean() < 0.6
    assert img.std() > 0.01


def test_deterministic_seed():
    a = render_frame("milky-way-desert", 0.5, W, H, seed=3)
    b = render_frame("milky-way-desert", 0.5, W, H, seed=3)
    assert np.array_equal(a, b)


def test_different_seed_changes_image():
    a = render_frame("milky-way-desert", 0.5, W, H, seed=3)
    b = render_frame("milky-way-desert", 0.5, W, H, seed=4)
    assert not np.array_equal(a, b)


def test_presets_look_different():
    imgs = [render_frame(n, 1.0, W, H) for n in PRESET_NAMES]
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            assert np.abs(imgs[i] - imgs[j]).mean() > 0.01


def test_portrait_and_square_resolutions():
    for w, h in ((54, 96), (80, 80)):
        img = render_frame("aurora-fjord", 0.3, w, h)
        assert img.shape == (h, w, 3)


def test_twinkle_animates_stars():
    sc = SkyScene("lunar-eclipse")
    a = sc.render(0.0, W, H)
    b = sc.render(1.5, W, H)
    assert np.abs(a - b).mean() > 1e-4


def test_aurora_animates_and_loops():
    sc = SkyScene("aurora-fjord", loop_seconds=4.0)
    a = sc.render(0.0, W, H)
    b = sc.render(1.3, W, H)
    loop = sc.render(4.0, W, H)
    assert np.abs(a - b).mean() > 1e-4
    assert np.allclose(a, loop, atol=1e-9)


def test_twinkle_loops_seamlessly():
    sc = SkyScene("milky-way-desert", loop_seconds=5.0)
    assert np.allclose(sc.render(0.2, W, H), sc.render(5.2, W, H), atol=1e-9)


def test_meteors_move_over_time():
    sc = SkyScene("perseid-shower", loop_seconds=6.0)
    frames = [sc.render(t, W, H) for t in (0.0, 0.3, 0.6)]
    assert any(np.abs(frames[0] - f).max() > 0.05 for f in frames[1:])


def test_meteor_rate_override_adds_meteors():
    a = SkyScene("milky-way-desert").render(0.5, W, H)
    b = SkyScene("milky-way-desert", meteor_rate=2.0).render(0.5, W, H, still=True)
    assert np.abs(a - b).mean() > 1e-4


def test_aurora_intensity_override():
    a = SkyScene("milky-way-desert").render(0.5, W, H)
    b = SkyScene("milky-way-desert", aurora=1.0).render(0.5, W, H)
    assert b[..., 1].mean() > a[..., 1].mean()


def test_star_density_override():
    few = StarField(1, density=0.2)
    many = StarField(1, density=1.0)
    assert len(many) > len(few)


def test_zero_star_density():
    img = SkyScene("lunar-eclipse", star_density=0.0).render(0.0, W, H)
    assert img.shape == (H, W, 3)


def test_spectral_colors_temperature_order():
    hot = spectral_colors(np.array([25000.0]))[0]
    cool = spectral_colors(np.array([3000.0]))[0]
    assert hot[2] > hot[0]  # O/B stars are blue-white
    assert cool[0] > cool[2]  # M stars are warm amber


def test_blackbody_range():
    rgb = blackbody_rgb(np.linspace(1500, 35000, 20))
    assert rgb.shape == (20, 3)
    assert rgb.min() >= 0 and rgb.max() <= 1


def test_star_trails_are_concentric():
    img = render_frame("polar-trails", 0.0, 240, 135)
    lum = img.mean(axis=2)
    # sky above the treeline has many trail pixels brighter than the background
    sky = lum[:70]
    assert sky.std() > 0.03
    assert sky.max() > 0.4


def test_lunar_eclipse_moon_is_copper():
    p = PRESETS["lunar-eclipse"]
    img = render_frame("lunar-eclipse", 1.0, 320, 180)
    mx = int(p.moon_pos[0] * 320)
    my = int(p.moon_pos[1] * 180)
    r, g, b = img[my, mx]
    assert r > g > b
    assert r > 0.3


def test_terrain_silhouettes_are_dark():
    img = render_frame("milky-way-desert", 0.8, 320, 180)
    assert img[-3:].mean() < 0.05


def test_to_uint8():
    out = to_uint8(np.array([[[-0.1, 0.5, 1.2]]]))
    assert out.dtype == np.uint8
    assert out.tolist() == [[[0, 128, 255]]]


def test_tonemap_monotonic_and_bounded():
    lin = np.linspace(0, 20, 50).reshape(5, 10, 1).repeat(3, axis=2)
    out = tonemap(lin)
    assert out.min() >= 0 and out.max() <= 1
    assert np.all(np.diff(out[:, :, 0].ravel()) >= -3.0 / 255.0)  # dither tolerance


def test_noise_determinism_and_ranges():
    x, y = np.meshgrid(np.linspace(0, 4, 32), np.linspace(0, 4, 32))
    a = fbm(x, y, 5)
    assert np.array_equal(a, fbm(x, y, 5))
    assert a.min() >= 0 and a.max() <= 1
    r = ridged(x, y, 5)
    assert r.min() >= 0 and r.max() <= 1
    h = hash01(np.arange(10), np.arange(10), 1)
    assert h.min() >= 0 and h.max() < 1


def test_loop_fbm_periodic():
    x, y = np.meshgrid(np.linspace(0, 3, 16), np.linspace(0, 3, 16))
    assert np.allclose(loop_fbm(x, y, 0.0, 2), loop_fbm(x, y, 1.0, 2))


def test_gaussian_blur_preserves_mean():
    rng = np.random.default_rng(0)
    img = rng.random((20, 30))
    b = gaussian_blur(img, 1.5)
    assert b.shape == img.shape
    assert abs(b.mean() - img.mean()) < 0.02
    assert np.array_equal(gaussian_blur(img, 0), img)
