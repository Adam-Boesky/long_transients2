"""Forced PSF photometry on ZTF reference images, fit the way ZTF's AllStar fits its own PSF catalogs (refpsfcat).

A target is fit at a fixed position together with every ZTF detection within NEIGHBOUR_ARCSEC: positions fixed,
amplitudes free, one linear least-squares problem with the image's ePSF (`epsf.build_epsfs`). Fitting the neighbours
keeps their light out of the target's flux.

The fit follows AllStar (Stetson 1987, PASP 99, 191; allstar.f) with ZTF's parameters (refimlog.txt):
  pixels    within FIT_RADIUS_PX of any source
  weights   AllStar's radial taper (`taper`) over its model variance (`Quadrant.model_var`), re-solved N_ITER times
  error     the formal error times the fit's smoothed chi (`fit_psf`), so a poor fit has a larger error
Unlike AllStar, positions are fixed and no pixel is clipped. The magnitudes are uncalibrated: forced - refpsfcat is
-0.016 mag on field 860 (Notebooks/forced_psf_in_pstarr.ipynb, section 6).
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
from .utils import chord, get_data_path, img_flux_to_ab_mag, run_jobs, sky_xyz

FIT_RADIUS_PX = 1.6          # AllStar FITTING RADIUS as ZTF ran it on the references (refimlog fi_als); fixed, not scaled by FWHM
PERCENT_ERR = 0.0075         # AllStar PE (refimlog)
PROFILE_ERR = 0.05           # AllStar PR (refimlog)
N_ITER = 5                   # re-weightings with the model variance
NEIGHBOUR_ARCSEC = 20.0      # every ZTF detection this close to a target is fit with it
BOX_HALF_PX = 32             # fit box half-size; holds a neighbour at NEIGHBOUR_ARCSEC with its PSF


class Quadrant:
    """A reference image, background-subtracted (`kron.background`) and padded by BOX_HALF_PX with NaN, with the
    pieces of AllStar's noise model."""

    def __init__(self, image: Image):
        bkg = background(image)
        self.image, self.pad = image, BOX_HALF_PX
        self.sub = np.pad(image.data - bkg.back(), self.pad, constant_values=np.nan)     # the image's own NaNs stay NaN
        self.rn = float(bkg.globalrms)             # AllStar's read-noise term: ZTF sets it from the background rms (Masci et al. 2019, sec. 7.4)
        self.gain, self.hwhm = image.gain, image.fwhm_px / 2

    def to_pixel(self, ra: np.ndarray, dec: np.ndarray):
        """Padded 0-based pixel coordinates."""
        x, y = self.image.wcs.world_to_pixel_values(np.asarray(ra, float), np.asarray(dec, float))
        return np.asarray(x) + self.pad, np.asarray(y) + self.pad

    def model_var(self, model: np.ndarray) -> np.ndarray:
        """AllStar's pixel variance from the model: RN^2 + model / gain + (PE model)^2 + (PR / HWHM^2 model)^2."""
        poisson = np.maximum(model, 0.5)
        return self.rn ** 2 + poisson / self.gain + (PERCENT_ERR * poisson) ** 2 + (PROFILE_ERR / self.hwhm ** 2 * np.maximum(model, 0)) ** 2


def taper(xx: np.ndarray, yy: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """AllStar's radial weight of each pixel (xx, yy) to the nearest source (xs, ys): 5 / (5 + u / (1 - u)),
    u = (r / FIT_RADIUS_PX)^2; 0 beyond the fitting radius."""
    u = np.min([(xx - x) ** 2 + (yy - y) ** 2 for x, y in zip(xs, ys)], 0) / FIT_RADIUS_PX ** 2
    return np.where(u < 1, 5 / (5 + u / np.maximum(1 - u, 1e-12)), 0.0)


def fit_psf(quad: Quadrant, epsf, xs: np.ndarray, ys: np.ndarray):
    """Fit the ePSF's amplitude at each fixed padded position (xs, ys) together, in the box around the first (the
    target). Returns (fluxes, their covariance, chi, scale), or four None without enough usable pixels.

    `chi` is AllStar's for the target (allstar.f): sqrt(pi/2) sum(w |residual| / sigma) / sqrt(W (W - 3)), with w the
    target's own radial weight and W its sum. `scale` = ((W - 3) chi + 3) / W is the smoothed chi that AllStar
    multiplies the formal error by. W <= 3 counts as too few pixels."""
    x0, y0 = int(round(xs[0])), int(round(ys[0]))
    box = np.s_[y0 - BOX_HALF_PX: y0 + BOX_HALF_PX + 1, x0 - BOX_HALF_PX: x0 + BOX_HALF_PX + 1]
    yy, xx = np.mgrid[box]
    data = quad.sub[box]
    weight = taper(xx, yy, xs, ys)
    use = (weight > 0) & np.isfinite(data)
    own_weight = taper(xx, yy, xs[:1], ys[:1])[use]                              # the target's own radial weight
    own_sum = own_weight.sum()
    if use.sum() <= len(xs) or own_sum <= 3:
        return None, None, None, None
    psfs = np.stack([epsf.evaluate(xx, yy, 1.0, x, y) for x, y in zip(xs, ys)], -1)[use]     # [pixel, source]: each source's unit-flux PSF
    data, weight = data[use], weight[use]
    var = quad.rn ** 2 + np.clip(data, 0, None) / quad.gain                      # first pass: from the data; then from the model
    for _ in range(N_ITER + 1):
        root_weight = np.sqrt(weight / var)
        weighted_psfs = psfs * root_weight[:, None]
        flux, *_ = np.linalg.lstsq(weighted_psfs, data * root_weight, rcond=None)
        var = quad.model_var(psfs @ flux)
    chi = np.sqrt(np.pi / 2) * (own_weight * np.abs(data - psfs @ flux) / np.sqrt(var)).sum() / np.sqrt(own_sum * (own_sum - 3))
    return flux, np.linalg.pinv(weighted_psfs.T @ weighted_psfs), chi, ((own_sum - 3) * chi + 3) / own_sum


FIT_COLS = ['band', 'ccd', 'qid', 'zp', 'n_stars', 'flux', 'flux_err', 'chi', 'n_neighbours', 'nearest_arcsec', 'nearest_mag', 'corr']   # of one forced fit


def _measure_image(args) -> list:
    """One image's part of `forced_ztf`, run in a worker process: every `targets` row (ps1_ra, ps1_dec) fit with the
    `detections` (ra, dec, mag) within NEIGHBOUR_ARCSEC, using the image's saved ePSF (a missing one raises). Raises if
    any target has no usable pixels: the filter sends only covered, unmasked positions."""
    data_dir, field, b, ccd, qid, detections, targets = args
    quad = Quadrant(load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b))
    epsf, saved = load_epsf(epsf_path(field, ccd, qid, b, data_dir))
    image_info = dict(band=b, ccd=ccd, qid=qid, zp=quad.image.zero_point, n_stars=int(saved['n_stars']))
    det_x, det_y = quad.to_pixel(detections.ra.values, detections.dec.values)
    det_tree = cKDTree(sky_xyz(detections.ra.values, detections.dec.values))
    target_x, target_y = quad.to_pixel(targets.ps1_ra.values, targets.ps1_dec.values)
    rows, no_pixels = [], []
    for index, ra, dec, tx, ty in zip(targets.index, targets.ps1_ra.values, targets.ps1_dec.values, target_x, target_y):
        near = np.array(det_tree.query_ball_point(sky_xyz([ra], [dec])[0], chord(NEIGHBOUR_ARCSEC)), int)
        flux, cov, chi, scale = fit_psf(quad, epsf, np.r_[tx, det_x[near]], np.r_[ty, det_y[near]])
        if flux is None:
            no_pixels.append(f'({ra:.5f}, {dec:.5f})'); continue
        row = dict(index=index, **image_info, flux=flux[0], flux_err=scale * np.sqrt(cov[0, 0]), chi=chi, n_neighbours=len(near),
                   nearest_arcsec=np.nan, nearest_mag=np.nan, corr=np.nan)
        if len(near):
            dist_px = np.hypot(det_x[near] - tx, det_y[near] - ty)
            k = int(np.argmin(dist_px))                                          # the nearest neighbour: source 1 + k of the fit
            row.update(nearest_arcsec=dist_px[k] * quad.image.pixel_scale, nearest_mag=detections.mag.values[near][k],
                       corr=cov[0, 1 + k] / np.sqrt(cov[0, 0] * cov[1 + k, 1 + k]))   # a blend's cost is already in flux_err: 1 / sqrt(1 - corr^2)
        rows.append(row)
    if no_pixels:
        raise RuntimeError(f'field {field} {b} {quadrant_name(ccd, qid)}: {len(no_pixels)} of {len(targets)} forced targets have no usable pixels '
                           f'({"; ".join(no_pixels)})')
    return rows


def forced_ztf(field: int, src: pd.DataFrame, targets: Dict[str, np.ndarray], data_dir: Optional[str] = None,
               n_jobs: Optional[int] = None) -> pd.DataFrame:
    """Forced ZTF PSF photometry of the `targets[b]` rows of a filter table, at their PS1 positions, in every band b on
    the reference image that holds them (`{b}_ccd`, `{b}_qid`). Images run in `n_jobs` processes (`run_jobs`).

    Returns one row per (target, band), indexed by the target's `src` index: FIT_COLS (flux and flux_err in DN; the
    nearest neighbour's distance, magnitude and correlation with the target; the neighbour count; the image's
    PSF-star count) plus mag, mag_err and snr."""
    tasks = []
    for b in BANDS:
        ccd, qid = src[f'{b}_ccd'].values, src[f'{b}_qid'].values
        detected = np.isfinite(src[f'{b}_ztf_psf'].values)
        for c, q in sorted(set(zip(ccd[targets[b]], qid[targets[b]]))):
            if c < 1:
                continue
            on_image = (ccd == c) & (qid == q)
            detections = src.loc[on_image & detected, ['ra', 'dec', f'{b}_ztf_psf']].set_axis(['ra', 'dec', 'mag'], axis=1)
            image_targets = src.loc[on_image & targets[b], [f'{b}_ps1_ra', f'{b}_ps1_dec']].set_axis(['ps1_ra', 'ps1_dec'], axis=1)   # the band's own PS1 entry
            tasks.append((data_dir, field, b, int(c), int(q), detections, image_targets))
    rows = [row for image_rows in run_jobs(_measure_image, tasks, n_jobs) for row in image_rows]
    out = pd.DataFrame(rows, columns=['index', *FIT_COLS]).set_index('index')
    out['mag'], out['mag_err'] = img_flux_to_ab_mag(out.flux.values, out.zp.values, fluxerr=out.flux_err.values)   # NaN for a flux <= 0
    out['snr'] = out.flux / out.flux_err
    return out
