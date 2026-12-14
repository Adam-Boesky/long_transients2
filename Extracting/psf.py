"""Forced PSF photometry on ZTF deep reference images, fit the way ZTF's AllStar fits its own PSF catalogs (refpsfcat).

IRSA ships no PSF model with the reference images, so each (band, quadrant) image gets an empirical PSF (Anderson &
King 2000, photutils `EPSFBuilder`) from clean, isolated, well-measured stars the caller selects (`build_epsfs`), saved
under the field's `quadrants/` with its half-maximum width along EPSF_ANGLES (`epsf_widths`; the resolvability check,
`filter_field.annotate_blends`, reads those). An image with fewer than MIN_PSF_STARS stars raises. A target is then fit
at a fixed position jointly with every ZTF detection within NEIGHBOUR_ARCSEC (positions fixed, amplitudes free: one
linear least-squares problem), so a neighbour's wing is not counted in the target's flux and the target's light is not
taken by the neighbour. The fit follows AllStar (Stetson 1987, PASP 99, 191; allstar.f) with ZTF's parameters from the
reference-image log (refimlog.txt): pixels within FIT_RADIUS_PX of any source, weighted by the radial taper
5 / (5 + u / (1 - u)), u = (r / FIT_RADIUS_PX)^2, and by the inverse of the model-based variance
RN^2 + M / gain + (PERCENT_ERR M)^2 + (PROFILE_ERR / HWHM^2 M)^2, re-solved N_ITER times. RN is the image's global
background rms (ZTF sets AllStar's read-noise term from it; Masci et al. 2019, section 7.4).

The magnitudes are uncalibrated: on field 860 (r, c07 q1) forced - refpsfcat is -0.016 mag from 14 to 22.5 mag with
or without a neighbour 2.5-4.5" away (Notebooks/forced_psf_in_pstarr.ipynb, section 6).
"""
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from astropy.nddata import NDData
from astropy.table import Table
from photutils.psf import EPSFBuilder, EPSFFitter, ImagePSF, extract_stars
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .field_tables import _digest, field_dir, quadrant_name, refimg_path
from .images import Image, load_refimg
from .kron import background
from .utils import chord, get_data_path, sky_xyz

BANDS = ('g', 'r', 'i')
EPSF_OVERSAMPLING = 4        # photutils default; the coadd's ~1.8 px FWHM is undersampled
EPSF_STAMP_PX = 19           # star cutouts for the ePSF, radius 9 px: ZTF's own reference PSF radius (refimlog PSF RADIUS)
EPSF_MAX_ITERS = 10
MIN_PSF_STARS = 30           # an image with fewer has no ePSF: `build_epsfs` raises
EPSF_ANGLES = np.arange(0.0, 180.0, 5.0)   # deg, from +x towards +y in image pixels: the directions the ePSF's width is measured along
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


def build_epsf(quad: Quadrant, x: np.ndarray, y: np.ndarray):
    """The ePSF from stars at padded pixel positions (x, y); stars whose stamp leaves the image are dropped."""
    h = EPSF_STAMP_PX // 2 + 1
    ny, nx = quad.image.shape
    x, y = np.asarray(x), np.asarray(y)
    inside = (x >= quad.pad + h) & (x < quad.pad + nx - h) & (y >= quad.pad + h) & (y < quad.pad + ny - h)
    x, y = x[inside], y[inside]
    stars = extract_stars(NDData(np.nan_to_num(quad.sub)), Table({'x': x, 'y': y}), size=EPSF_STAMP_PX)
    fitter = EPSFFitter()
    fitter.fit_boxsize = tuple(int(n) for n in fitter.fit_boxsize)     # as an array, astropy's overlap check crashes on a star that drifts off its stamp
    epsf, _ = EPSFBuilder(oversampling=EPSF_OVERSAMPLING, maxiters=EPSF_MAX_ITERS, progress_bar=False, fitter=fitter)(stars)
    return epsf


def epsf_widths(epsf) -> np.ndarray:
    """The ePSF's half-maximum width (image px) through its centre along each of EPSF_ANGLES: the two half-widths of the
    cut, each where it first falls to half the central value."""
    d = np.asarray(epsf.data, float)
    oy, ox = np.broadcast_to(np.atleast_1d(epsf.oversampling), 2).astype(float)
    x0, y0 = np.asarray(epsf.origin, float)
    half = float(map_coordinates(d, [[y0], [x0]], order=3)[0]) / 2
    r = np.arange(0.0, EPSF_STAMP_PX / 2, 0.01)

    def half_width(deg):
        t = np.radians(deg)
        cut = map_coordinates(d, [y0 + r * oy * np.sin(t), x0 + r * ox * np.cos(t)], order=3)
        j = int(np.argmax(cut < half))
        if j == 0:
            raise RuntimeError(f'ePSF never falls to half its peak along {deg:g} deg')
        return np.interp(half, [cut[j], cut[j - 1]], [r[j], r[j - 1]])
    return np.array([half_width(a) + half_width(a + 180) for a in EPSF_ANGLES])


def epsf_path(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> str:
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'epsf_{quadrant_name(ccd, qid)}_{band}.npz')


def load_epsf(path: str):
    """(the saved ePSF as a model, its file's arrays): `key`, `n_stars`, `widths` (arcsec, at `angles`), `cd` (the image's
    pixel-to-sky matrix, deg per px) and `fwhm_header` (arcsec)."""
    with np.load(path) as z:
        f = {k: z[k] for k in z.files}
    return ImagePSF(f['data'], oversampling=f['oversampling'], origin=f['origin']), f


def _epsf_job(args) -> int:
    """One image's ePSF from its stars (ra, dec), saved with its widths; cached, keyed by the stars and the build's
    parameters. Returns the star count."""
    field, b, ccd, qid, data_dir, ra, dec, overwrite = args
    path = epsf_path(field, ccd, qid, b, data_dir)
    key = _digest(np.asarray(ra, float), np.asarray(dec, float), np.array([EPSF_OVERSAMPLING, EPSF_STAMP_PX, EPSF_MAX_ITERS], float), EPSF_ANGLES)
    if os.path.exists(path) and not overwrite:
        with np.load(path) as z:
            if str(z['key']) == key:
                return int(z['n_stars'])
    image = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b)
    quad = Quadrant(image)
    epsf = build_epsf(quad, *quad.to_pixel(ra, dec))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'wb') as fh:
        np.savez(fh, data=np.asarray(epsf.data, float), oversampling=np.asarray(epsf.oversampling), origin=np.asarray(epsf.origin, float), key=key,
                 n_stars=len(ra), widths=epsf_widths(epsf) * image.pixel_scale, angles=EPSF_ANGLES, cd=image.wcs.pixel_scale_matrix,
                 fwhm_header=image.fwhm_px * image.pixel_scale)
    os.replace(path + '.part', path)
    return len(ra)


def build_epsfs(field: int, src: pd.DataFrame, stars: Dict[str, np.ndarray], data_dir: Optional[str] = None, n_jobs: Optional[int] = None,
                overwrite: bool = False) -> None:
    """Build and save the ePSF of every reference image (band b, `{b}_ccd`, `{b}_qid`) the table's rows lie on, each from
    its `stars[b]` rows. Images run in `n_jobs` processes (default: `SLURM_CPUS_PER_TASK`, else 1). Raises, naming
    every such image, if any has fewer than MIN_PSF_STARS stars."""
    n_jobs = n_jobs or int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    tasks = []
    for b in BANDS:
        ccd, qid = (np.nan_to_num(src[f'{b}_{c}'].values.astype(float), nan=-1).astype(int) for c in ('ccd', 'qid'))
        for c, q in sorted(set(zip(ccd[ccd >= 1], qid[ccd >= 1]))):
            st = (ccd == c) & (qid == q) & stars[b]
            tasks.append((field, b, int(c), int(q), data_dir, src.ra.values[st], src.dec.values[st], overwrite))
    short = [f'{t[1]} {quadrant_name(t[2], t[3])}: {len(t[5])}' for t in tasks if len(t[5]) < MIN_PSF_STARS]
    if short:
        raise RuntimeError(f'field {field}: {len(short)} of {len(tasks)} images have fewer than MIN_PSF_STARS = {MIN_PSF_STARS} PSF stars, '
                           f'so no ePSF ({"; ".join(short)})')
    if n_jobs > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(n_jobs, len(tasks))) as pool:
            list(pool.map(_epsf_job, tasks))
    else:
        for t in tasks:
            _epsf_job(t)


def field_epsf_widths(field: int, data_dir: Optional[str] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Per band, the saved ePSFs' (widths, cd) as [ccd, quadrant] tables: the half-maximum width (arcsec) along each of
    EPSF_ANGLES, and the image's pixel-to-sky matrix (deg per px). NaN where an image has no saved ePSF."""
    out = {b: (np.full((17, 5, len(EPSF_ANGLES)), np.nan), np.full((17, 5, 2, 2), np.nan)) for b in BANDS}
    for b in BANDS:
        for c in range(1, 17):
            for q in range(1, 5):
                path = epsf_path(field, c, q, b, data_dir)
                if os.path.exists(path):
                    with np.load(path) as z:
                        out[b][0][c, q], out[b][1][c, q] = z['widths'], z['cd']
    return out


def taper(xx: np.ndarray, yy: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """AllStar's radial weight to the nearest source: 5 / (5 + u / (1 - u)), u = (r / FIT_RADIUS_PX)^2; 0 beyond it."""
    u = np.min([(xx - a) ** 2 + (yy - c) ** 2 for a, c in zip(xs, ys)], 0) / FIT_RADIUS_PX ** 2
    return np.where(u < 1, 5 / (5 + u / np.maximum(1 - u, 1e-12)), 0.0)


def fit_psf(quad: Quadrant, epsf, xs: np.ndarray, ys: np.ndarray):
    """Amplitudes of the ePSF at the fixed padded positions (xs, ys), solved together over the box around the first:
    (flux, covariance), or (None, None) without usable pixels."""
    xi, yi = int(round(xs[0])), int(round(ys[0])); h = BOX_HALF_PX
    d = quad.sub[yi - h: yi + h + 1, xi - h: xi + h + 1]
    yy, xx = np.mgrid[yi - h: yi + h + 1, xi - h: xi + h + 1]
    A = np.stack([epsf.evaluate(xx, yy, 1.0, a, c) for a, c in zip(xs, ys)], -1)
    t = taper(xx, yy, xs, ys)
    use = (t > 0) & np.isfinite(d)
    if use.sum() <= len(xs):
        return None, None
    A, d, t = A[use], d[use], t[use]
    v = quad.rn ** 2 + np.clip(d, 0, None) / quad.gain                           # first pass: the data; then the model
    for _ in range(N_ITER + 1):
        s = np.sqrt(t / v); Aw = A * s[:, None]
        f, *_ = np.linalg.lstsq(Aw, d * s, rcond=None)
        v = quad.model_var(A @ f)
    return f, np.linalg.pinv(Aw.T @ Aw)


def _measure_image(data_dir: Optional[str], field: int, b: str, ccd: int, qid: int, detections: pd.DataFrame, targets: pd.DataFrame) -> list:
    """One image's part of `forced_ztf`: with its saved ePSF (`build_epsfs`; a missing one raises), every `targets` row
    (ps1_ra, ps1_dec) fit with the `detections` (ra, dec, mag) within NEIGHBOUR_ARCSEC. Runs in a worker process: it
    gets only its own rows. Raises if any target has no usable pixels: the filter sends only covered, unmasked positions."""
    quad = Quadrant(load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b))
    epsf, saved = load_epsf(epsf_path(field, ccd, qid, b, data_dir))
    n_stars = int(saved['n_stars'])
    nx, ny = quad.to_pixel(detections.ra.values, detections.dec.values)
    tree = cKDTree(sky_xyz(detections.ra.values, detections.dec.values)); nb_mag = detections.mag.values
    tx, ty = quad.to_pixel(targets.ps1_ra.values, targets.ps1_dec.values)
    rows, no_pixels = [], []
    for k, (i, ra, dec) in enumerate(zip(targets.index, targets.ps1_ra.values, targets.ps1_dec.values)):
        r = dict(index=i, band=b, ccd=ccd, qid=qid, zp=quad.image.zero_point, n_stars=n_stars, flux=np.nan, flux_err=np.nan, n_neighbours=0,
                 nearest_arcsec=np.nan, nearest_mag=np.nan, corr=np.nan)
        n = np.array(tree.query_ball_point(sky_xyz([ra], [dec])[0], chord(NEIGHBOUR_ARCSEC)), int)
        f, cov = fit_psf(quad, epsf, np.r_[tx[k], nx[n]], np.r_[ty[k], ny[n]])
        if f is None:
            no_pixels.append(f'({ra:.5f}, {dec:.5f})'); continue
        r.update(flux=f[0], flux_err=np.sqrt(cov[0, 0]), n_neighbours=len(n))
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
    NEIGHBOUR_ARCSEC, with the image's saved ePSF (`build_epsfs`). Images run in `n_jobs` processes (default: the Slurm
    allocation, `SLURM_CPUS_PER_TASK`, else 1). One row per (target, band), indexed by the target's `src` index: flux,
    flux_err (DN), mag, mag_err, snr, the nearest neighbour's distance (arcsec), magnitude and correlation with the
    target, the neighbour count and the image's PSF-star count."""
    n_jobs = n_jobs or int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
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
    if n_jobs > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(n_jobs, len(tasks))) as pool:
            parts = list(pool.map(_measure_image, *zip(*tasks)))
    else:
        parts = [_measure_image(*t) for t in tasks]
    rows = [r for part in parts for r in part]
    out = pd.DataFrame(rows, columns=['index', 'band', 'ccd', 'qid', 'zp', 'n_stars', 'flux', 'flux_err', 'n_neighbours', 'nearest_arcsec',
                                      'nearest_mag', 'corr']).set_index('index')
    pos = out.flux.values > 0                                                   # a flux <= 0 has no magnitude
    out['mag'] = np.where(pos, out.zp.values - 2.5 * np.log10(np.where(pos, out.flux.values, 1.0)), np.nan)
    out['mag_err'] = np.where(pos, 2.5 / np.log(10) * out.flux_err.values / np.where(pos, out.flux.values, 1.0), np.nan)
    out['snr'] = out.flux / out.flux_err
    return out
