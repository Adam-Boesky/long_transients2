"""psf: the ePSF and the joint fit recover a faint companion beside a bright star."""
import os

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from Extracting import blend, epsf as epsf_mod, psf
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
    epsf = epsf_mod.build_epsf(quad.sub, stars[:, 0] + quad.pad, stars[:, 1] + quad.pad).epsf
    return quad, epsf, pair


def test_the_joint_fit_recovers_both_fluxes_where_a_lone_fit_takes_the_neighbours_wing(scene):
    quad, epsf, pair = scene
    (xb, yb, fb), (xf, yf, ff_) = pair
    p = quad.pad
    f, cov, chi, scale = psf.fit_psf(quad, epsf, np.r_[xf, xb] + p, np.r_[yf, yb] + p)
    assert f[0] == pytest.approx(ff_, rel=0.05) and f[1] == pytest.approx(fb, rel=0.02)
    assert np.sqrt(cov[0, 0]) < 0.05 * ff_
    lone, _, lone_chi, lone_scale = psf.fit_psf(quad, epsf, np.r_[xf] + p, np.r_[yf] + p)
    assert lone[0] > 1.5 * ff_                                               # without the star in the model its wing is counted
    assert lone_chi > 2 * chi and lone_scale > scale                         # ... and the poor fit has the larger chi, so the larger error


def test_a_position_on_masked_pixels_has_no_fit(scene):
    quad, epsf, _ = scene
    q = psf.Quadrant.__new__(psf.Quadrant); q.__dict__.update(quad.__dict__); q.sub = quad.sub.copy()
    q.sub[150 + q.pad - 5: 150 + q.pad + 6, 150 + q.pad - 5: 150 + q.pad + 6] = np.nan
    assert psf.fit_psf(q, epsf, np.r_[150.0] + q.pad, np.r_[150.0] + q.pad) == (None, None, None, None)


def test_a_saved_epsf_loads_as_the_same_model_and_its_width_is_the_stars(scene, tmp_path):
    quad, epsf, _ = scene
    w = epsf_mod.epsf_widths(epsf)
    assert len(w) == len(epsf_mod.EPSF_ANGLES) and np.allclose(w, 2.355 * SIGMA, rtol=0.12)       # pixel-integrated: a little wider
    path = str(tmp_path / 'epsf.npz')
    np.savez(path, data=np.asarray(epsf.data, float), oversampling=np.asarray(epsf.oversampling), origin=np.asarray(epsf.origin, float))
    back, _ = epsf_mod.load_epsf(path)
    yy, xx = np.mgrid[95:106, 95:106].astype(float)
    assert np.array_equal(back.evaluate(xx, yy, 1.0, 100.3, 100.2), epsf.evaluate(xx, yy, 1.0, 100.3, 100.2))


def test_the_field_epsfs_are_built_once_saved_and_read_by_the_forced_photometry(scene, tmp_path, monkeypatch):
    quad, epsf, pair = scene
    im, (xb, yb, fb), (xf, yf, ff_) = quad.image, *pair
    for module in (epsf_mod, blend, psf):
        monkeypatch.setattr(module, 'load_refimg', lambda *a, **k: im)
    gx, gy = np.meshgrid(np.arange(40, 361, 40.0), np.arange(40, 361, 40.0))
    keep = np.hypot(gx.ravel() - 200, gy.ravel() - 200) > 30
    ra, dec = im.wcs.pixel_to_world_values(np.r_[gx.ravel()[keep], xb, xf], np.r_[gy.ravel()[keep], yb, yf])
    n = len(ra)
    src = pd.DataFrame({'ra': ra, 'dec': dec, 'r_ps1_ra': ra, 'r_ps1_dec': dec, 'r_ccd': 5, 'r_qid': 2, 'r_ztf_psf': 18.0,
                        **{f'{b}_{c}': np.nan for b in 'gi' for c in ('ccd', 'qid', 'ztf_psf', 'ps1_ra', 'ps1_dec')}})
    src.loc[n - 1, 'r_ztf_psf'] = np.nan                                         # the companion: PS1 only
    none = np.zeros(n, bool); stars = {'g': none, 'i': none, 'r': np.arange(n) < n - 2}
    epsf_mod.build_epsfs(860, src, stars, str(tmp_path))
    path = epsf_mod.epsf_path(860, 5, 2, 'r', str(tmp_path))
    saved = epsf_mod.load_epsf(path)[1]
    assert int(saved['n_stars']) == n - 2 and saved['widths'].shape == epsf_mod.EPSF_ANGLES.shape
    assert 0 < saved['iterations'] <= epsf_mod.EPSF_MAX_ITERS and saved['n_excluded'] == 0 and saved['n_fit_failed'] == 0          # the build's record
    assert saved['converged'] and saved['build_converged']
    assert 0 < saved['converged_fraction'] <= 1 and 0 < saved['epsf_change'] < 0.01 and saved['fit_box'].shape == (2,) and str(saved['photutils'])
    blend.build_blend_grids(860, src, str(tmp_path))
    g = blend.field_blend_grids(860, str(tmp_path))['r']
    assert list(g) == [(5, 2)] and np.allclose(g[5, 2].cd, im.wcs.pixel_scale_matrix)
    assert np.array_equal(g[5, 2].nbr_mags, blend.BLEND_NBR_MAGS) and np.array_equal(g[5, 2].angles, blend.BLEND_ANGLES)   # the axes are saved with the grid
    assert 18 < g[5, 2].src_mags[-1] < 24 and g[5, 2].grid.min() == 0.5 and 3 < g[5, 2].grid.max() <= epsf_mod.EPSF_STAMP_PX // 2    # arcsec; 1" px
    monkeypatch.setattr(epsf_mod, 'build_epsf', lambda *a: pytest.fail('rebuilt a cached ePSF'))
    monkeypatch.setattr(blend, 'blend_grid', lambda *a: pytest.fail('rebuilt a cached blend grid'))
    epsf_mod.build_epsfs(860, src, stars, str(tmp_path))                              # the same stars: read from the cache
    blend.build_blend_grids(860, src, str(tmp_path))
    targets = {'g': none, 'i': none, 'r': np.arange(n) == n - 1}
    phot = psf.forced_ztf(860, src, targets, str(tmp_path))
    assert len(phot) == 1 and phot.flux.iloc[0] == pytest.approx(ff_, rel=0.1)
    monkeypatch.undo()                                                                # an image short of stars: reported, its files removed
    for module in (epsf_mod, psf, blend):
        monkeypatch.setattr(module, 'load_refimg', lambda *a, **k: im)
    failed = epsf_mod.build_epsfs(860, src, {**stars, 'r': np.arange(n) < 5}, str(tmp_path))
    assert failed[epsf_mod.FAILURE_COLS[:5]].values.tolist() == [['r', 5, 2, 'epsf', 5]] and 'fewer than MIN_PSF_STARS' in failed.error[0]
    assert not os.path.exists(path)
    assert blend.build_blend_grids(860, src, str(tmp_path)).step.tolist() == ['blend'] and blend.field_blend_grids(860, str(tmp_path))['r'] == {}
    epsf_mod.build_epsfs(860, src, stars, str(tmp_path))                              # the later tests' ePSF
    monkeypatch.setitem(epsf_mod.EXCLUDED_IMAGES, (860, 'r', 5, 2), 'faulty catalogue')   # an excluded image: reported, its cached file removed
    failed = epsf_mod.build_epsfs(860, src, stars, str(tmp_path))
    assert failed.error.tolist() == ['RuntimeError: excluded: faulty catalogue'] and not os.path.exists(path)
    monkeypatch.delitem(epsf_mod.EXCLUDED_IMAGES, (860, 'r', 5, 2))
    few = {**stars, 'r': np.arange(n) < 40}                                           # under EPSF_FALLBACK_BELOW: built from the fallback stars
    assert not len(epsf_mod.build_epsfs(860, src, few, str(tmp_path), fallback=stars))
    saved = epsf_mod.load_epsf(path)[1]
    assert str(saved['selection']) == 'faint_neighbours' and int(saved['n_stars']) == n - 2 and 'fewer than EPSF_FALLBACK_BELOW' in str(saved['fallback_reason'])
    monkeypatch.setattr(epsf_mod, 'EPSF_FALLBACK_BELOW', 30)                          # enough standard stars, an unsound ePSF: the fallback, and its failure reported
    monkeypatch.setattr(epsf_mod, 'EPSF_CORE_MIN', 1.0)
    failed = epsf_mod.build_epsfs(860, src, few, str(tmp_path), fallback=stars)
    assert failed.n_stars.tolist() == [n - 2] and 'ePSF core falls' in failed.error[0] and not os.path.exists(path)
    monkeypatch.setattr(epsf_mod, 'EPSF_CORE_MIN', -0.01)
    assert not len(epsf_mod.build_epsfs(860, src, few, str(tmp_path), fallback=stars)) and str(epsf_mod.load_epsf(path)[1]['selection']) == 'standard'
    monkeypatch.setattr(epsf_mod, 'EPSF_FALLBACK_BELOW', 100)
    epsf_mod.build_epsfs(860, src, stars, str(tmp_path))
    monkeypatch.setattr(psf, 'fit_psf', lambda *a: (None, None, None, None))                 # a target without usable pixels is an error
    with pytest.raises(RuntimeError, match='1 of 1 forced targets have no usable pixels'):
        psf.forced_ztf(860, src, targets, str(tmp_path))


def test_the_blend_grid_is_the_culling_rule_on_two_scaled_psfs():
    """A round Gaussian ePSF in noise of rms 0.9 (no Poisson term): the grid's limit, its symmetry, and its boundary
    against the rule worked out directly from the smoothed Gaussian."""
    from Extracting.kron import CULL_NSIGMA, SEG_SMOOTH_SIGMA_PSF, SEG_THRESH_SIGMA
    over, n, zp, rms = 4, 77, 26.0, 0.9
    yy, xx = np.mgrid[0:n, 0:n] - n // 2
    src, grid = blend.blend_grid(np.exp(-(xx ** 2 + yy ** 2) / (2 * (SIGMA * over) ** 2)), over, (n // 2, n // 2), zp, 1e12, 1.0, rms, SIGMA)
    s2 = SIGMA ** 2 * (1 + SEG_SMOOTH_SIGMA_PSF ** 2)                            # the smoothed profile's variance
    profile = lambda mag, r: 10 ** (-0.4 * (mag - zp)) / (2 * np.pi * s2) * np.exp(-np.asarray(r) ** 2 / (2 * s2))
    assert profile(src[-1], 0.0) == pytest.approx((CULL_NSIGMA + SEG_THRESH_SIGMA) * rms, rel=0.02)   # the faintest source peaks at 5 rms
    assert np.allclose(np.diff(src), blend.BLEND_MAG_STEP) and grid.shape == (blend.BLEND_N_SRC, len(blend.BLEND_NBR_MAGS), len(blend.BLEND_ANGLES))
    assert np.ptp(grid, axis=2).max() <= 0.051                                   # a round PSF: the same along every direction
    assert (np.diff(grid, axis=1) <= 1e-9).all()                                 # a brighter neighbour hides it at least as far out

    def hidden(ms, mn, sep):
        x = np.linspace(0, sep, 400)
        p = profile(mn, x) + profile(ms, x - sep)
        return p.min() > max(p[-1] - CULL_NSIGMA * rms, SEG_THRESH_SIGMA * rms)
    for k, m in ((-1, 12), (-9, 20), (-17, 8)):                                  # (source, neighbour) cells, the neighbour the brighter
        b = grid[k, m, 0]
        assert 0.5 < b < 9 and hidden(src[k], blend.BLEND_NBR_MAGS[m], b - 0.15) and not hidden(src[k], blend.BLEND_NBR_MAGS[m], b + 0.15)


def test_the_blend_boundary_interpolates_the_images_grid_and_clamps_at_its_edges():
    n_src, n_nbr, n_ang = blend.BLEND_N_SRC, len(blend.BLEND_NBR_MAGS), len(blend.BLEND_ANGLES)
    iu, iv, iw = np.meshgrid(np.arange(n_src), np.arange(n_nbr), np.arange(n_ang), indexing='ij')
    step = blend.BLEND_MAG_STEP; dang = 180 / (n_ang - 1)
    image_grid = blend.BlendGrid(22.0 - step * np.arange(n_src)[::-1], blend.BLEND_NBR_MAGS, blend.BLEND_ANGLES, 1 + iu + 0.1 * iv + 0.01 * ((iw == 0) | (iw == n_ang - 1)), np.eye(2))
    at = lambda ms, mn, ang: image_grid.boundary(np.array([ms]), np.array([mn]), np.array([ang]))[0]
    assert at(22.0 - 2.5 * step, 13.0 + 1.5 * step, dang) == pytest.approx(1 + (n_src - 3.5) + 0.15)
    assert at(25.0, 13.0, dang) == at(22.0, 13.0, dang) == pytest.approx(n_src)             # fainter than the limit: the limit's row
    assert at(5.0, 30.0, dang) == pytest.approx(1 + 0.1 * (n_nbr - 1))                       # beyond both other edges
    assert at(22.0, 13.0, 180 - dang / 2) == at(22.0, 13.0, -dang / 2) == pytest.approx(n_src + 0.005)   # period 180 deg


def test_the_blend_boundary_clamps_float32_magnitudes_on_an_axis_float32_cannot_hold():
    src_mags = 22.7 - blend.BLEND_MAG_STEP * np.arange(blend.BLEND_N_SRC)[::-1]
    grid = np.ones((len(src_mags), len(blend.BLEND_NBR_MAGS), len(blend.BLEND_ANGLES)))
    image_grid = blend.BlendGrid(src_mags, blend.BLEND_NBR_MAGS, blend.BLEND_ANGLES, grid, np.eye(2))
    assert np.allclose(image_grid.boundary(np.array([5, 30], np.float32), np.array([5, 30], np.float32), np.zeros(2)), 1.0)
