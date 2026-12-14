"""psf: the ePSF and the joint fit recover a faint companion beside a bright star."""
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from Extracting import psf
from Extracting.images import Image

SIGMA = 0.8                                     # px; FWHM 1.9 px, as the ZTF coadds


def gaussian(xx, yy, x0, y0, flux):
    return flux / (2 * np.pi * SIGMA ** 2) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * SIGMA ** 2))


@pytest.fixture(scope='module')
def scene():
    """A 400 x 400 image: a grid of isolated stars for the ePSF, and a 2e5 star with a 2e3 companion 3 px away."""
    rng = np.random.default_rng(1)
    ny = nx = 400
    yy, xx = np.mgrid[0:ny, 0:nx]
    data = rng.normal(100.0, 1.0, (ny, nx))
    gx, gy = np.meshgrid(np.arange(40, 361, 40.0), np.arange(40, 361, 40.0))
    stars = np.c_[gx.ravel() + rng.uniform(-0.5, 0.5, gx.size), gy.ravel() + rng.uniform(-0.5, 0.5, gy.size)]
    stars = stars[np.hypot(stars[:, 0] - 200, stars[:, 1] - 200) > 30]
    for x, y in stars:
        data += gaussian(xx, yy, x, y, 3e4)
    pair = [(200.3, 200.2, 2e5), (203.1, 201.0, 2e3)]
    for x, y, f in pair:
        data += gaussian(xx, yy, x, y, f)
    w = WCS(naxis=2); w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [10.0, 20.0]; w.wcs.crpix = [nx / 2, ny / 2]; w.wcs.cdelt = [-1.0 / 3600, 1.0 / 3600]
    im = Image(band='r', name='synthetic', data=data.astype(np.float32), wcs=w, zero_point=26.0, fwhm_px=2.355 * SIGMA, pixel_scale=1.0,
               gain=100.0, mag_limit=None, header=fits.Header())
    quad = psf.Quadrant(im)
    epsf = psf.build_epsf(quad, stars[:, 0] + quad.pad, stars[:, 1] + quad.pad)
    return quad, epsf, pair


def test_the_joint_fit_recovers_both_fluxes_where_a_lone_fit_takes_the_neighbours_wing(scene):
    quad, epsf, pair = scene
    (xb, yb, fb), (xf, yf, ff_) = pair
    p = quad.pad
    f, cov = psf.fit_psf(quad, epsf, np.r_[xf, xb] + p, np.r_[yf, yb] + p)
    assert f[0] == pytest.approx(ff_, rel=0.05) and f[1] == pytest.approx(fb, rel=0.02)
    assert np.sqrt(cov[0, 0]) < 0.05 * ff_
    lone, _ = psf.fit_psf(quad, epsf, np.r_[xf] + p, np.r_[yf] + p)
    assert lone[0] > 1.5 * ff_                                               # without the star in the model its wing is counted


def test_a_position_on_masked_pixels_has_no_fit(scene):
    quad, epsf, _ = scene
    q = psf.Quadrant.__new__(psf.Quadrant); q.__dict__.update(quad.__dict__); q.sub = quad.sub.copy()
    q.sub[150 + q.pad - 5: 150 + q.pad + 6, 150 + q.pad - 5: 150 + q.pad + 6] = np.nan
    assert psf.fit_psf(q, epsf, np.r_[150.0] + q.pad, np.r_[150.0] + q.pad) == (None, None)


def test_a_saved_epsf_loads_as_the_same_model_and_its_width_is_the_stars(scene, tmp_path):
    quad, epsf, _ = scene
    w = psf.epsf_widths(epsf)
    assert len(w) == len(psf.EPSF_ANGLES) and np.allclose(w, 2.355 * SIGMA, rtol=0.12)       # pixel-integrated: a little wider
    path = str(tmp_path / 'epsf.npz')
    np.savez(path, data=np.asarray(epsf.data, float), oversampling=np.asarray(epsf.oversampling), origin=np.asarray(epsf.origin, float))
    back, _ = psf.load_epsf(path)
    yy, xx = np.mgrid[95:106, 95:106].astype(float)
    assert np.array_equal(back.evaluate(xx, yy, 1.0, 100.3, 100.2), epsf.evaluate(xx, yy, 1.0, 100.3, 100.2))


def test_the_field_epsfs_are_built_once_saved_and_read_by_the_forced_photometry(scene, tmp_path, monkeypatch):
    quad, epsf, pair = scene
    im, (xb, yb, fb), (xf, yf, ff_) = quad.image, *pair
    monkeypatch.setattr(psf, 'load_refimg', lambda *a, **k: im)
    gx, gy = np.meshgrid(np.arange(40, 361, 40.0), np.arange(40, 361, 40.0))
    keep = np.hypot(gx.ravel() - 200, gy.ravel() - 200) > 30
    ra, dec = im.wcs.pixel_to_world_values(np.r_[gx.ravel()[keep], xb, xf], np.r_[gy.ravel()[keep], yb, yf])
    n = len(ra)
    src = pd.DataFrame({'ra': ra, 'dec': dec, 'r_ps1_ra': ra, 'r_ps1_dec': dec, 'r_ccd': 5, 'r_qid': 2, 'r_ztf_psf': 18.0,
                        **{f'{b}_{c}': np.nan for b in 'gi' for c in ('ccd', 'qid', 'ztf_psf', 'ps1_ra', 'ps1_dec')}})
    src.loc[n - 1, 'r_ztf_psf'] = np.nan                                         # the companion: PS1 only
    none = np.zeros(n, bool); stars = {'g': none, 'i': none, 'r': np.arange(n) < n - 2}
    psf.build_epsfs(860, src, stars, str(tmp_path))
    path = psf.epsf_path(860, 5, 2, 'r', str(tmp_path))
    saved = psf.load_epsf(path)[1]
    assert int(saved['n_stars']) == n - 2 and saved['widths'].shape == psf.EPSF_ANGLES.shape
    widths, cd = psf.field_epsf_widths(860, str(tmp_path))['r']
    assert np.array_equal(widths[5, 2], saved['widths']) and np.isnan(widths[5, 1]).all() and np.allclose(cd[5, 2], im.wcs.pixel_scale_matrix)
    monkeypatch.setattr(psf, 'build_epsf', lambda *a: pytest.fail('rebuilt a cached ePSF'))
    psf.build_epsfs(860, src, stars, str(tmp_path))                              # the same stars: read from the cache
    targets = {'g': none, 'i': none, 'r': np.arange(n) == n - 1}
    phot = psf.forced_ztf(860, src, targets, str(tmp_path))
    assert len(phot) == 1 and phot.flux.iloc[0] == pytest.approx(ff_, rel=0.1)
    with pytest.raises(RuntimeError, match='fewer than MIN_PSF_STARS'):
        psf.build_epsfs(860, src, {**stars, 'r': np.arange(n) < 5}, str(tmp_path))
    monkeypatch.setattr(psf, 'fit_psf', lambda *a: (None, None))                 # a target without usable pixels is an error
    with pytest.raises(RuntimeError, match='1 of 1 forced targets have no usable pixels'):
        psf.forced_ztf(860, src, targets, str(tmp_path))
