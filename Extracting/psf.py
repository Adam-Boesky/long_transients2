"""Forced PSF photometry on ZTF deep reference images, fit the way ZTF's AllStar fits its own PSF catalogs (refpsfcat).

Each image's empirical PSF comes from `epsf` (built by `epsf.build_epsfs`). A target is then fit
at a fixed position jointly with every ZTF detection within NEIGHBOUR_ARCSEC (positions fixed, amplitudes free: one
linear least-squares problem), so a neighbour's wing is not counted in the target's flux and the target's light is not
taken by the neighbour. The fit follows AllStar (Stetson 1987, PASP 99, 191; allstar.f) with ZTF's parameters from the
reference-image log (refimlog.txt): pixels within FIT_RADIUS_PX of any source, weighted by the radial taper
5 / (5 + u / (1 - u)), u = (r / FIT_RADIUS_PX)^2, and by the inverse of the model-based variance
RN^2 + M / gain + (PERCENT_ERR M)^2 + (PROFILE_ERR / HWHM^2 M)^2, re-solved N_ITER times. RN is the image's global
background rms (ZTF sets AllStar's read-noise term from it; Masci et al. 2019, section 7.4). The flux error is
AllStar's: the formal one times the fit's smoothed chi (`fit_psf`), so a poor fit (a galaxy's light under the PSF)
has a larger error. On field 643 (r, c11 q1) that takes ours / refpsfcat from 1.18 with 29% scatter to 1.03 with 12%,
and S/N > 5 on blank sky from 1.0% of positions to 0.2%. Unlike AllStar, positions are fixed and no pixel is clipped.

The magnitudes are uncalibrated: on field 860 (r, c07 q1) forced - refpsfcat is -0.016 mag from 14 to 22.5 mag with
or without a neighbour 2.5-4.5" away (Notebooks/forced_psf_in_pstarr.ipynb, section 6).
"""
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .epsf import epsf_path, load_epsf
from .ztf_objects import quadrant_name
from .ztf_products import refimg_path
from .images import Image, load_refimg
from .ps1_stack import BANDS
from .kron import background
from .utils import chord, get_data_path, run_jobs, sky_xyz

FIT_RADIUS_PX = 1.6          # AllStar FITTING RADIUS as ZTF ran it on the references (refimlog fi_als); fixed, not scaled by FWHM
PERCENT_ERR = 0.0075         # AllStar PE (refimlog)
PROFILE_ERR = 0.05           # AllStar PR (refimlog)
N_ITER = 5                   # re-weightings with the model variance
NEIGHBOUR_ARCSEC = 20.0      # every ZTF detection this close to a target is fit with it
BOX_HALF_PX = 32             # fit box half-size; holds a neighbour at NEIGHBOUR_ARCSEC with its PSF


class Quadrant:
    """A reference image, background-subtracted (`kron.background`, the Kron photometry's mesh) and padded by
    BOX_HALF_PX with NaN, with the pieces of AllStar's noise model."""

    def __init__(self, image: Image):
        bkg = background(image)
        self.image, self.pad = image, BOX_HALF_PX
        self.sub = np.pad(image.data - bkg.back(), self.pad, constant_values=np.nan)     # the image's own NaNs stay NaN
        self.rn = float(bkg.globalrms)
        self.gain, self.hwhm = image.gain, image.fwhm_px / 2

    def to_pixel(self, ra: np.ndarray, dec: np.ndarray):
        """Padded 0-based pixel coordinates."""
        x, y = self.image.wcs.world_to_pixel_values(np.asarray(ra, float), np.asarray(dec, float))
        return np.asarray(x) + self.pad, np.asarray(y) + self.pad

    def model_var(self, m: np.ndarray) -> np.ndarray:
        """AllStar's pixel variance from the model m: RN^2 + m / gain + (PE m)^2 + (PR / HWHM^2 m)^2."""
        mp = np.maximum(m, 0.5)
        return self.rn ** 2 + mp / self.gain + (PERCENT_ERR * mp) ** 2 + (PROFILE_ERR / self.hwhm ** 2 * np.maximum(m, 0)) ** 2


def taper(xx: np.ndarray, yy: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """AllStar's radial weight to the nearest source: 5 / (5 + u / (1 - u)), u = (r / FIT_RADIUS_PX)^2; 0 beyond it."""
    u = np.min([(xx - a) ** 2 + (yy - c) ** 2 for a, c in zip(xs, ys)], 0) / FIT_RADIUS_PX ** 2
    return np.where(u < 1, 5 / (5 + u / np.maximum(1 - u, 1e-12)), 0.0)


def fit_psf(quad: Quadrant, epsf, xs: np.ndarray, ys: np.ndarray):
    """Amplitudes of the ePSF at the fixed padded positions (xs, ys), solved together over the box around the first:
    (flux, covariance, chi, scale), or four None without usable pixels. `chi` is AllStar's for the first source
    (allstar.f): sqrt(pi/2) sum(w |residual| / sigma) / sqrt(W (W - 3)) over its own fitting radius, w the radial
    weight and W its sum; `scale` = ((W - 3) chi + 3) / W, the smoothed chi AllStar multiplies the formal error by.
    W <= 3 (AllStar then borrows the group's chi) counts as no usable pixels."""
    xi, yi = int(round(xs[0])), int(round(ys[0])); h = BOX_HALF_PX
    d = quad.sub[yi - h: yi + h + 1, xi - h: xi + h + 1]
    yy, xx = np.mgrid[yi - h: yi + h + 1, xi - h: xi + h + 1]
    A = np.stack([epsf.evaluate(xx, yy, 1.0, a, c) for a, c in zip(xs, ys)], -1)
    t = taper(xx, yy, xs, ys)
    use = (t > 0) & np.isfinite(d)
    w = taper(xx, yy, xs[:1], ys[:1])[use]                                       # the first source's own radial weight
    W = w.sum()
    if use.sum() <= len(xs) or W <= 3:
        return None, None, None, None
    A, d, t = A[use], d[use], t[use]
    v = quad.rn ** 2 + np.clip(d, 0, None) / quad.gain                           # first pass: the data; then the model
    for _ in range(N_ITER + 1):
        s = np.sqrt(t / v); Aw = A * s[:, None]
        f, *_ = np.linalg.lstsq(Aw, d * s, rcond=None)
        v = quad.model_var(A @ f)
    chi = np.sqrt(np.pi / 2) * (w * np.abs(d - A @ f) / np.sqrt(v)).sum() / np.sqrt(W * (W - 3))
    return f, np.linalg.pinv(Aw.T @ Aw), chi, ((W - 3) * chi + 3) / W


def _measure_image(args) -> list:
    """One image's part of `forced_ztf`: with its saved ePSF (`build_epsfs`; a missing one raises), every `targets` row
    (ps1_ra, ps1_dec) fit with the `detections` (ra, dec, mag) within NEIGHBOUR_ARCSEC. Runs in a worker process: it
    gets only its own rows. Raises if any target has no usable pixels: the filter sends only covered, unmasked positions."""
    data_dir, field, b, ccd, qid, detections, targets = args
    quad = Quadrant(load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b))
    epsf, saved = load_epsf(epsf_path(field, ccd, qid, b, data_dir))
    n_stars = int(saved['n_stars'])
    nx, ny = quad.to_pixel(detections.ra.values, detections.dec.values)
    tree = cKDTree(sky_xyz(detections.ra.values, detections.dec.values)); nb_mag = detections.mag.values
    tx, ty = quad.to_pixel(targets.ps1_ra.values, targets.ps1_dec.values)
    rows, no_pixels = [], []
    for k, (i, ra, dec) in enumerate(zip(targets.index, targets.ps1_ra.values, targets.ps1_dec.values)):
        r = dict(index=i, band=b, ccd=ccd, qid=qid, zp=quad.image.zero_point, n_stars=n_stars, flux=np.nan, flux_err=np.nan, chi=np.nan, n_neighbours=0,
                 nearest_arcsec=np.nan, nearest_mag=np.nan, corr=np.nan)
        n = np.array(tree.query_ball_point(sky_xyz([ra], [dec])[0], chord(NEIGHBOUR_ARCSEC)), int)
        f, cov, chi, scale = fit_psf(quad, epsf, np.r_[tx[k], nx[n]], np.r_[ty[k], ny[n]])
        if f is None:
            no_pixels.append(f'({ra:.5f}, {dec:.5f})'); continue
        r.update(flux=f[0], flux_err=scale * np.sqrt(cov[0, 0]), chi=chi, n_neighbours=len(n))
        if len(n):
            j = int(np.argmin(np.hypot(nx[n] - tx[k], ny[n] - ty[k])))
            r.update(nearest_arcsec=np.hypot(nx[n][j] - tx[k], ny[n][j] - ty[k]) * quad.image.pixel_scale, nearest_mag=nb_mag[n][j],
                     corr=cov[0, 1 + j] / np.sqrt(cov[0, 0] * cov[1 + j, 1 + j]))   # a blend's cost is already in flux_err: 1 / sqrt(1 - corr^2)
        rows.append(r)
    if no_pixels:
        raise RuntimeError(f'field {field} {b} {quadrant_name(ccd, qid)}: {len(no_pixels)} of {len(targets)} forced targets have no usable pixels '
                           f'({"; ".join(no_pixels)})')
    return rows


def forced_ztf(field: int, src: pd.DataFrame, targets: Dict[str, np.ndarray], data_dir: Optional[str] = None,
               n_jobs: Optional[int] = None) -> pd.DataFrame:
    """Forced ZTF PSF photometry of the `targets[b]` rows of a filter table at their PS1 positions, in every band b and
    reference image (`{b}_ccd`, `{b}_qid`) that holds them, each fit with the image's ZTF detections within
    NEIGHBOUR_ARCSEC, with the image's saved ePSF (`epsf.build_epsfs`). Images run in `n_jobs` processes (`run_jobs`). One row per (target, band), indexed by the target's `src` index: flux,
    flux_err (DN; AllStar's, `fit_psf`), chi, mag, mag_err, snr, the nearest neighbour's distance (arcsec), magnitude and correlation with the
    target, the neighbour count and the image's PSF-star count."""
    tasks = []
    for b in BANDS:
        ccd, qid = src[f'{b}_ccd'].values, src[f'{b}_qid'].values
        detected = np.isfinite(src[f'{b}_ztf_psf'].values)
        for c, q in sorted(set(zip(ccd[targets[b]], qid[targets[b]]))):
            if c < 1:
                continue
            here = (ccd == c) & (qid == q)
            det = src.loc[here & detected, ['ra', 'dec', f'{b}_ztf_psf']].rename(columns={f'{b}_ztf_psf': 'mag'})
            tasks.append((data_dir, field, b, int(c), int(q), det,
                          src.loc[here & targets[b], [f'{b}_ps1_ra', f'{b}_ps1_dec']].set_axis(['ps1_ra', 'ps1_dec'], axis=1)))   # the band's own PS1 entry
    parts = run_jobs(_measure_image, tasks, n_jobs)
    rows = [r for part in parts for r in part]
    out = pd.DataFrame(rows, columns=['index', 'band', 'ccd', 'qid', 'zp', 'n_stars', 'flux', 'flux_err', 'chi', 'n_neighbours', 'nearest_arcsec',
                                      'nearest_mag', 'corr']).set_index('index')
    pos = out.flux.values > 0                                                   # a flux <= 0 has no magnitude
    out['mag'] = np.where(pos, out.zp.values - 2.5 * np.log10(np.where(pos, out.flux.values, 1.0)), np.nan)
    out['mag_err'] = np.where(pos, 2.5 / np.log(10) * out.flux_err.values / np.where(pos, out.flux.values, 1.0), np.nan)
    out['snr'] = out.flux / out.flux_err
    return out
