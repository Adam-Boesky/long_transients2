"""kron.measure_all (the compiled loop) against the per-source reference functions."""
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from Extracting import kron
from Extracting.images import Image


@pytest.fixture(scope='module')
def frame():
    """A 400 x 400 image of noise with 60 Gaussian sources of assorted widths and fluxes, a masked block and a bright
    neighbour pair, as a KronFrame with its floor set."""
    rng = np.random.default_rng(3)
    ny = nx = 400
    yy, xx = np.mgrid[0:ny, 0:nx]
    data = rng.normal(100.0, 2.0, (ny, nx)).astype(np.float32)
    n = 60
    x, y = rng.uniform(30, nx - 30, n), rng.uniform(30, ny - 30, n)
    x[1], y[1] = x[0] + 4.0, y[0] + 1.0                                     # a close pair: segments must separate them
    sigma = rng.choice([1.0, 1.4, 2.5, 4.0], n)
    flux = 10 ** rng.uniform(2.0, 4.5, n)
    for k in range(n):
        data += (flux[k] / (2 * np.pi * sigma[k] ** 2) * np.exp(-((xx - x[k]) ** 2 + (yy - y[k]) ** 2) / (2 * sigma[k] ** 2))).astype(np.float32)
    data[200:215, 100:140] = np.nan                                          # a masked block some apertures reach into
    w = WCS(naxis=2); w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [10.0, 20.0]; w.wcs.crpix = [nx / 2, ny / 2]; w.wcs.cdelt = [-1.0 / 3600, 1.0 / 3600]
    im = Image(band='r', name='synthetic', data=data, wcs=w, zero_point=26.0, fwhm_px=2.4, pixel_scale=1.0, gain=6.0, mag_limit=None, header=fits.Header())
    ra, dec = w.pixel_to_world_values(x, y)
    f = kron.prepare(im, ra, dec)
    kron.moment_floor(f, np.full(n, 100.0))
    return f


def test_the_compiled_loop_reproduces_the_reference_functions(frame):
    idx = np.arange(len(frame.x))
    fast = kron.measure_all(frame, idx)
    slow = [kron.measure(frame, k) for k in idx]
    assert list(fast['flag']) == [r['flag'] for r in slow]
    for col in ('sky_radius', 'window', 'r1', 'r_ap', 'flux', 'fluxerr', 'masked_frac', 'peak_snr'):
        a, b = fast[col].values, np.array([r[col] for r in slow])
        assert np.array_equal(np.isnan(a), np.isnan(b)), col
        ok = np.isfinite(b)
        assert np.allclose(a[ok], b[ok], rtol=1e-6, atol=1e-6), col
    assert fast['flag'].ne(0).any() and np.isfinite(fast['flux']).sum() > 50     # the fixture exercises both the flagged and the plain paths


def test_kron_photometry_runs_a_subset_and_reports_the_rest_unmeasured(frame):
    which = np.zeros(len(frame.x), bool); which[:5] = True
    out = kron.kron_photometry(frame, which)
    assert len(out) == len(frame.x) and np.isfinite(out['mag'].values[:5]).any() and (out['flag'].values[5:] & kron.FLAG_NOT_ATTEMPTED > 0).all() and not (out['flag'].values[:5] & kron.FLAG_NOT_ATTEMPTED).any()
    assert np.isnan(out['mag'].values[5:]).all()


def _image(data, w):
    return Image(band='r', name='synthetic', data=data.astype(np.float32), wcs=w, zero_point=26.0, fwhm_px=2.4, pixel_scale=1.0, gain=6.0,
                 mag_limit=None, header=fits.Header())


@pytest.fixture(scope='module')
def galaxy_and_peaks():
    """A broad galaxy with a faint bump on its flank (inside its light) and a separate faint star well away from it."""
    rng = np.random.default_rng(5)
    ny = nx = 200
    yy, xx = np.mgrid[0:ny, 0:nx]
    g = lambda x, y, f, s: f / (2 * np.pi * s ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s ** 2))
    data = rng.normal(100.0, 2.0, (ny, nx)) + g(100, 100, 2e5, 6.0) + g(104, 100, 150, 1.0) + g(40, 40, 3e3, 1.0)
    w = WCS(naxis=2); w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [10.0, 20.0]; w.wcs.crpix = [nx / 2, ny / 2]; w.wcs.cdelt = [-1.0 / 3600, 1.0 / 3600]
    ra, dec = w.pixel_to_world_values(np.array([100.0, 104.0, 40.0]), np.array([100.0, 100.0, 40.0]))
    return _image(data, w), ra, dec


def test_peak_culling_drops_a_bump_inside_brighter_light_and_keeps_a_separate_source(galaxy_and_peaks):
    im, ra, dec = galaxy_and_peaks
    fr = kron.prepare(im, ra, dec, do_segment=False)
    sm, rms = kron.segmentation_image(fr)
    always = np.array([True, False, False])
    kept = kron.cull_peaks(fr, sm, rms, always, ~always)
    assert list(kept) == [False, False, True]                      # the bump goes; the separate star stays; `always` is not a candidate


def test_the_segmentation_absorbs_non_seeds_and_kron_skips_them(galaxy_and_peaks):
    im, ra, dec = galaxy_and_peaks
    fr = kron.prepare(im, ra, dec, seeds=np.array([True, False, True]))
    assert list(fr.culled) == [False, True, False]
    kron.moment_floor(fr, np.full(3, 100.0), blended=fr.culled)
    out = kron.kron_photometry(fr)
    assert np.isfinite(out.mag[0]) and np.isfinite(out.mag[2]) and np.isnan(out.mag[1]) and list(out.culled) == [False, True, False]
    assert out.flag[1] == kron.FLAG_ABSORBED and not out.flag[0] & kron.FLAG_NO_KRON and not out.flag[2] & kron.FLAG_NO_KRON
    assert not (out.flag.values & (kron.FLAG_STAR_BASIN | kron.FLAG_SHARED_BASIN | kron.FLAG_NO_BASIN | kron.FLAG_OFF_IMAGE)).any()


def test_the_flag_says_what_each_source_is_on_the_image(galaxy_and_peaks):
    im, ra, dec = galaxy_and_peaks
    w = im.wcs                                                     # the galaxy twice (one pixel), the star, blank sky, off the image
    xra, xdec = w.pixel_to_world_values(np.array([100.0, 100.0, 40.0, 160.0, 500.0]), np.array([100.0, 100.0, 40.0, 30.0, 500.0]))
    fr = kron.prepare(im, xra, xdec, seeds=np.array([True, True, True, False, False]))
    kron.moment_floor(fr, np.array([100.0, 100.0, 100.0, 0.0, 0.0]))
    flag = kron.kron_photometry(fr).flag.values
    special = kron.FLAG_NOT_ATTEMPTED | kron.FLAG_ABSORBED | kron.FLAG_STAR_BASIN | kron.FLAG_SHARED_BASIN | kron.FLAG_NO_BASIN | kron.FLAG_OFF_IMAGE
    assert (flag & special).tolist() == [kron.FLAG_SHARED_BASIN, kron.FLAG_SHARED_BASIN, 0, kron.FLAG_NO_BASIN, kron.FLAG_OFF_IMAGE]
    assert kron.flag_names(flag[4]) == ['FLAG_OFF_IMAGE'] and all(getattr(kron, name) == bit for bit, (name, _) in kron.FLAG_MEANINGS.items())


def test_a_bright_star_core_seeds_its_own_basin(galaxy_and_peaks):
    im, ra, dec = galaxy_and_peaks
    data = im.data.copy(); data[97:104, 97:104] = np.nan                    # the galaxy's saturated core, masked
    star = pd.DataFrame({'ra': [ra[0]], 'dec': [dec[0]], 'radius_arcsec': [10.0]})
    fr = kron.prepare(_image(data, im.wcs), ra, dec, seeds=np.array([False, False, True]), stars=star)
    x, y = int(round(fr.x[1])), int(round(fr.y[1]))
    assert fr.segmap[y, x] == len(ra) + 1 and fr.culled[1]                  # the bump drains into the star's basin
    kron.moment_floor(fr, np.array([0.0, 0.0, 100.0]))
    flag = kron.kron_photometry(fr).flag.values
    assert flag[1] == kron.FLAG_ABSORBED | kron.FLAG_STAR_BASIN and not flag[2] & (kron.FLAG_STAR_BASIN | kron.FLAG_NO_KRON)


def test_the_window_limit_factor_scales_with_the_pixel_from_the_ps1_stack_value():
    assert kron.sb_min_factor(0.25) == kron.KRON_SB_MIN_FACTOR
    assert kron.sb_min_factor(1.0) == 4 * kron.KRON_SB_MIN_FACTOR


def test_the_radius_floor_raises_when_no_source_is_bright_enough_to_set_it(frame):
    with pytest.raises(ValueError, match='no Kron radius floor'):
        kron.moment_floor(frame, np.zeros(len(frame.x)))                   # nothing at S/N >= FLOOR_SNR
    kron.moment_floor(frame, np.full(len(frame.x), 100.0))                 # the module fixture's floor, restored
