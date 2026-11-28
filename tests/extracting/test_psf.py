"""psf: the ePSF and the joint fit recover a faint companion beside a bright star."""
import numpy as np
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
