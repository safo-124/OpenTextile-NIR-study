import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from otnir.bands import fit_differences, forward_select, pls_path  # noqa: E402
from otnir.cubes import CubeStore  # noqa: E402
from otnir.data import DATA_DIR, clean_mask, load  # noqa: E402
from otnir.evaluate import loo_predict, r2, rmse  # noqa: E402
from otnir.maps import FibreModel, calibrate, half_width, position_correction, position_profiles  # noqa: E402
from otnir.nist import NIST_DIR, match_bands, samples  # noqa: E402
from otnir.noise import averaging_curve, regression_noise  # noqa: E402
from otnir.stripes import learn, variance_left  # noqa: E402
from otnir.preprocess import ARTICLE, snv  # noqa: E402

has_data = (DATA_DIR / "swir_mean_spectra.csv").exists()


def test_snv_rows_have_zero_mean_unit_std():
    A = snv(np.random.default_rng(0).random((5, 40)))
    assert np.allclose(A.mean(axis=1), 0) and np.allclose(A.std(axis=1), 1)


def test_preprocessing_is_row_wise():
    """A sample's preprocessed spectrum must not depend on the other samples (no leakage)."""
    rng = np.random.default_rng(1)
    X, wl = 0.2 + 0.6 * rng.random((6, 288)), np.linspace(953, 2548, 288)
    assert np.allclose(ARTICLE.apply(X, wl)[:1], ARTICLE.apply(X[:1], wl))


@pytest.mark.skipif(not has_data, reason="data files not downloaded")
def test_reproduces_article_baseline():
    ds = load()
    c = ds.subset(clean_mask(ds))
    y = c.target("natural")
    p = loo_predict(ARTICLE.apply(c.X, c.wavelengths), y, "pls", 4)
    assert len(y) == 57
    assert abs(rmse(y, p) - 5.18) < 0.1 and abs(r2(y, p) - 0.9657) < 0.002


def _smooth_cube(rng, ny=80, nx=80, nb=60):
    """Low-rank, spectrally smooth 'textile' with texture and no noise."""
    grid = np.linspace(0, 1, nb)
    basis = np.array([np.ones(nb), np.sin(3 * grid), np.exp(-((grid - 0.5) / 0.1) ** 2)])
    return (0.5 + 0.1 * rng.normal(size=(ny, nx, 3)) @ basis)


@pytest.mark.parametrize("gap", [0, 2])
def test_regression_noise_recovers_even_noise(gap):
    rng = np.random.default_rng(2)
    est, _ = regression_noise(_smooth_cube(rng) + rng.normal(size=(80, 80, 60)) * 0.005, gap)
    ratio = est / 0.005
    assert abs(np.median(ratio) - 1) < 0.05
    # leaving out neighbours costs accuracy at the ends and around a narrow absorption feature: high, never low
    assert ratio.min() > 0.95 and ratio.max() < 1.25


@pytest.mark.parametrize("gap", [0, 2])
def test_regression_noise_reads_high_never_low_in_the_cleanest_bands(gap):
    """Known bias: a clean band is predicted from noisier ones, so its estimate is inflated."""
    rng = np.random.default_rng(2)
    sigma = np.linspace(0.002, 0.01, 60)
    est, _ = regression_noise(_smooth_cube(rng) + rng.normal(size=(80, 80, 60)) * sigma, gap)
    ratio = est / sigma
    assert ratio.min() > 0.95 and ratio.max() < 1.4
    assert abs(np.median(ratio) - 1) < 0.05


def test_independent_noise_averages_as_one_over_block_side():
    e = np.random.default_rng(3).normal(size=(256, 256, 20))
    assert np.allclose(averaging_curve(e, (1, 2, 4, 8)), [1, 1 / 2, 1 / 4, 1 / 8], rtol=0.06)


@pytest.mark.skipif(not CubeStore().available(), reason="image cubes not downloaded")
def test_cube_region_reproduces_published_mean_spectrum():
    ds = load()
    roi, wl = CubeStore().roi("sample_1-1")
    assert np.allclose(wl, ds.wavelengths)
    assert np.allclose(roi.mean(axis=(0, 1), dtype=float), ds.X[list(ds.labels).index("sample_1-1")], atol=1e-3)


def test_stripe_pattern_is_learned_from_other_samples():
    rng = np.random.default_rng(4)
    pattern = rng.normal(size=(100, 12)) * 0.004
    pattern -= pattern.mean(axis=0)
    means = rng.uniform(0.1, 0.8, size=(20, 12))
    profiles = pattern * np.sqrt(means)[:, None, :] + rng.normal(size=(20, 100, 12)) * 0.0002
    assert np.allclose(learn(profiles, means), pattern, atol=0.0005)
    assert variance_left(profiles, means).max() < 0.1
    # a sample with a different pattern must not influence what is learned when it is left out
    changed = profiles.copy()
    changed[3] += 1.0 * rng.normal(size=(100, 12))
    assert np.allclose(learn(changed, means, 3), learn(profiles, means, 3))
    assert variance_left(rng.normal(size=(20, 100, 12)), means).min() > 0.9


def test_pls_path_matches_scikit_learn():
    from sklearn.cross_decomposition import PLSRegression
    rng = np.random.default_rng(5)
    X, Z = rng.normal(size=(40, 15)), rng.normal(size=(5, 15))
    y = X[:, 0] - 2 * X[:, 3] + rng.normal(size=40)
    B, xm, ym = pls_path(X, y, 6)
    for h in range(1, 7):
        assert np.allclose((Z - xm) @ B[:, h - 1] + ym, np.ravel(PLSRegression(h, scale=False).fit(X, y).predict(Z)))


def test_forward_selection_finds_the_informative_bands_and_ignores_brightness():
    rng = np.random.default_rng(6)
    A = rng.normal(size=(60, 20))
    y = 10 * (A[:, 4] - A[:, 11]) + 6 * (A[:, 17] - A[:, 11]) + 0.1 * rng.normal(size=60)
    A = A + rng.normal(size=(60, 1)) * 5  # a different brightness for every textile
    order = forward_select(A, y, 4)
    assert set(order[:3]) == {4, 11, 17}
    f = fit_differences(A, y, order[:3])
    assert np.allclose(f(A), f(A + 3.0))


def test_fibre_intervals_cover_new_textiles_and_strange_spectra_are_flagged():
    rng = np.random.default_rng(7)
    ends = np.array([np.sin(np.linspace(0, 3, 15)), np.cos(np.linspace(0, 5, 15))])
    y = rng.uniform(0, 100, 90)
    true = y + rng.normal(size=90) * 4  # labels are off by about 4 points, as in real data
    A = (true[:, None, None] / 100 * ends[0] + (1 - true[:, None, None] / 100) * ends[1]) + rng.normal(size=(90, 10, 15)) * 0.01
    tr, who = np.arange(50), np.repeat(np.arange(50), 10)
    X, yy = A[tr].reshape(-1, 15), np.repeat(y[tr], 10)
    m, cal = FibreModel(X, yy, who, 2), calibrate(X, yy, who, 2)
    new = A[50:]
    covered = np.abs(m.predict(new).mean(axis=1) - y[50:]) <= half_width(m.spread(new).mean(axis=1), cal["textile"])
    assert 0.78 <= covered.mean() <= 1.0
    ok = lambda Z: (m.distance(Z)[0] <= cal["t2"]) & (m.distance(Z)[1] <= cal["q"])
    assert ok(new).mean() > 0.8
    assert ok(new + 0.3 * np.sin(np.linspace(0, 20, 15))).mean() < 0.05


def test_position_drift_is_learned_from_other_textiles_and_keeps_the_average():
    rng = np.random.default_rng(8)
    drift = np.linspace(-1, 2, 512)
    starts = rng.integers(30, 60, 20)
    maps = [50 + rng.normal() * 20 + drift[s:s + 280].reshape(70, 4).mean(axis=1) + rng.normal(size=(60, 70)) * 0.5 for s in starts]
    G = position_profiles(maps, starts, 4)
    fixed = maps[0] - position_correction(G, starts[0], 70, 4, leave_out=0)
    assert abs(fixed.mean() - maps[0].mean()) < 1e-9
    assert fixed.mean(axis=0).std() < 0.2 * maps[0].mean(axis=0).std()
    G[0] = 99.0  # the textile itself must not influence its own correction
    assert np.allclose(maps[0] - position_correction(G, starts[0], 70, 4, leave_out=0), fixed)


def test_match_bands_keeps_flat_spectra_and_band_positions():
    nm = 1e7 / np.linspace(3999.7, 11999.1, 4149)  # evenly spaced in wavenumber, so unevenly in nm
    centres = np.arange(1000.0, 2551.0, 50)
    flat = match_bands(nm, np.full((1, len(nm)), 0.4), centres)
    inside = centres < 2480
    assert np.allclose(flat[0, inside], 0.4) and np.isnan(flat[0, centres > 2500]).all()
    ramp = match_bands(nm, nm[None], centres)  # reflectance equal to wavelength: a band must return its own centre
    assert np.abs(ramp[0, inside] - centres[inside]).max() < 0.05


def test_match_bands_blurs_to_the_camera_width():
    nm = np.arange(1400, 1601, 0.5)
    centres = np.arange(1450, 1551, 1.0)
    line = match_bands(nm, (np.abs(nm - 1500) < 0.3).astype(float)[None], centres)[0]
    assert centres[line.argmax()] == 1500
    assert abs(np.ptp(centres[line > line.max() / 2]) - 12) <= 1


@pytest.mark.skipif(not (NIST_DIR / "SampleInformation.csv").exists(), reason="NIST files not downloaded")
def test_nist_groups():
    t = samples()
    assert len(t) == 155 and (t.group == "loose fibres").sum() == 61
    assert t[t.group == "loose fibres"].fabric.nunique() == 21  # 19 mixes and two pure materials
    assert (t.loc[t.group == "cloth", ["Cotton", "Polyester"]].sum(axis=1) == 100).all()
