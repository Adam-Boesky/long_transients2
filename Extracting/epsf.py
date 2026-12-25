"""The empirical PSF of each ZTF deep reference image.

IRSA ships no PSF model with the reference images, so the build gives each (band, quadrant) image an empirical PSF
(Anderson & King 2000, photutils `EPSFBuilder`) from the merged table's clean, isolated point sources (`psf_stars`,
`build_epsfs`), saved under the field's `quadrants/` with its half-maximum width along EPSF_ANGLES (`epsf_widths`). An
image in EXCLUDED_IMAGES, with fewer than MIN_PSF_STARS stars, or whose build raises, is left without one and reported
(`image_failures`).
The forced photometry (`psf`) and the blend grids (`blend`) read the saved files.
"""
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
from astropy.nddata import NDData
from astropy.table import Table
from photutils.psf import EPSFBuilder, EPSFFitter, ImagePSF, extract_stars
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .bright_stars import bright_star_masked
from .ztf_objects import field_dir, quadrant_name
from .ztf_products import refimg_path
from .images import load_refimg
from .kron import background
from .ps1_stack import BANDS
from .utils import _digest, cached_npz, chord, get_data_path, images_of, row_images, run_jobs, sky_xyz

EPSF_OVERSAMPLING = 4        # photutils default; the coadd's ~1.8 px FWHM is undersampled
EPSF_STAMP_PX = 19           # star cutouts for the ePSF, radius 9 px: ZTF's own reference PSF radius (refimlog PSF RADIUS)
EPSF_MAX_ITERS = 10
MIN_PSF_STARS = 30           # an image with fewer has no ePSF: `build_epsfs` reports it
EPSF_ANGLES = np.arange(0.0, 180.0, 5.0)   # deg, from +x towards +y in image pixels: the directions the ePSF's width is measured along
# (field, band, ccd, qid) -> why: images left without an ePSF on purpose, so the filter fails that band on them
EXCLUDED_IMAGES = {(715, 'r', 4, 3): "ZTF's PSF catalogue does not describe the image: no stars below a diagonal, false ones along it"}
# the stars
PSF_STAR_SNR_MIN = 30.0           # ZTF PSF S/N; it plateaus near 45 brighter than ~18.5 mag (DAOPhot error ~ chi), so 30 keeps every bright star
PSF_STAR_MAG_MIN = 15.0           # brighter than this ZTF saturates
PSF_STAR_CHI, PSF_STAR_SHARP = 1.2, 0.1
PSF_STAR_NAN_DIST = 13.0          # px from a masked pixel: a clean 25 px stamp
PSF_STAR_PSF_KRON_MAX = 0.05      # point-like in PS1: PSF - Kron below this (Chambers et al. 2016)
PSF_STAR_ISOLATION = 15.0         # arcsec clear of other PS1 objects: the 19 px (~9.6" radius) stamp plus a neighbour's wing
PSF_STAR_NEIGHBOUR_NSTACK = 3     # ... detected in more stacks than this (ps1_nStackDetections); fewer are mostly spurious


# ----------------------------------------------------------------------------------------------- the stars

def isolated(merged: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Which of `rows` (bool over the table) have no other row's PS1 object within PSF_STAR_ISOLATION, counting only
    those detected in more than PSF_STAR_NEIGHBOUR_NSTACK stacks."""
    nb = np.flatnonzero((merged.ps1_idx.values >= 0) & (merged.ps1_nStackDetections.values > PSF_STAR_NEIGHBOUR_NSTACK))
    cand = np.flatnonzero(rows)
    pairs = cKDTree(sky_xyz(merged.ra.values[cand], merged.dec.values[cand])).sparse_distance_matrix(
        cKDTree(sky_xyz(merged.ps1_ra.values[nb], merged.ps1_dec.values[nb])), chord(PSF_STAR_ISOLATION), output_type='ndarray')
    out = np.asarray(rows, bool).copy()
    out[cand[pairs['i'][nb[pairs['j']] != cand[pairs['i']]]]] = False
    return out


def psf_stars(merged: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Per band, the merged table's rows each image's ePSF is built from: ZTF detections matched to a PS1 object that
    is point-like in the band, with S/N >= PSF_STAR_SNR_MIN, inside the tight chi / sharp locus, clear of masked pixels and
    of bright stars' masks (`bright_star_masked`), and `isolated`. Depends on no filter cut."""
    base = (merged.ztf_idx.values >= 0) & (merged.ps1_idx.values >= 0) & ~bright_star_masked(merged)   # matched, unmasked
    col = lambda b, c: merged[f'{b}_{c}'].values
    with np.errstate(invalid='ignore'):
        clean = {b: base & (col(b, 'ztf_snr') >= PSF_STAR_SNR_MIN) & (col(b, 'ztf_psf') > PSF_STAR_MAG_MIN)
                    & (col(b, 'ztf_chi') <= PSF_STAR_CHI) & (np.abs(col(b, 'ztf_sharp')) <= PSF_STAR_SHARP)
                    & (col(b, 'ztf_nan_dist') > PSF_STAR_NAN_DIST) & (col(b, 'ps1_psf') - col(b, 'ps1_kron') < PSF_STAR_PSF_KRON_MAX)
                 for b in BANDS}
    iso = isolated(merged, np.any(list(clean.values()), axis=0))
    return {b: clean[b] & iso for b in BANDS}


# ----------------------------------------------------------------------------------------------- one ePSF

def build_epsf(sub: np.ndarray, x: np.ndarray, y: np.ndarray):
    """The ePSF of the background-subtracted image `sub` from stars at its pixel positions (x, y); stars whose stamp
    leaves the array are dropped."""
    h = EPSF_STAMP_PX // 2 + 1
    ny, nx = sub.shape
    x, y = np.asarray(x), np.asarray(y)
    inside = (x >= h) & (x < nx - h) & (y >= h) & (y < ny - h)
    stars = extract_stars(NDData(np.nan_to_num(sub)), Table({'x': x[inside], 'y': y[inside]}), size=EPSF_STAMP_PX)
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


# ----------------------------------------------------------------------------------------------- saved per image

def epsf_path(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> str:
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'epsf_{quadrant_name(ccd, qid)}_{band}.npz')


def load_epsf(path: str):
    """(the saved ePSF as a model, its file's arrays): `key`, `n_stars`, `widths` (arcsec, at `angles`), `cd` (the image's
    pixel-to-sky matrix, deg per px) and `fwhm_header` (arcsec)."""
    with np.load(path) as z:
        f = {k: z[k] for k in z.files}
    return ImagePSF(f['data'], oversampling=f['oversampling'], origin=f['origin']), f


# ----------------------------------------------------------------------------------------------- the field

FAILURE_COLS = ['band', 'ccd', 'qid', 'step', 'n_stars', 'error']    # of `image_failures`


def image_failures(step: str, tasks: list, errors: list, n_stars: Optional[list] = None) -> pd.DataFrame:
    """The images a build step left without its file: one FAILURE_COLS row per task (field, band, ccd, qid, ...) whose
    job returned an error. `n_stars` is each task's PSF-star count (-1 if not given)."""
    n_stars = n_stars or [-1] * len(tasks)
    return pd.DataFrame([(t[1], t[2], t[3], step, n, e) for t, n, e in zip(tasks, n_stars, errors) if e is not None], columns=FAILURE_COLS)


def try_image(path: str, build) -> Optional[str]:
    """Runs `build()`, which saves an image's file at `path`. Returns None, or the error it raised, with any file an
    earlier build left at `path` removed: an image has the file only if its last build succeeded."""
    try:
        build()
    except Exception as e:
        if os.path.exists(path):
            os.remove(path)
        return f'{type(e).__name__}: {e}'
    return None


def _epsf_job(args) -> Optional[str]:
    """One image's ePSF from its stars (ra, dec), saved with its widths; cached, keyed by the stars and the build's
    parameters. Returns the error that left it without one (`try_image`): in EXCLUDED_IMAGES, too few stars, or whatever
    the build raised."""
    field, b, ccd, qid, data_dir, ra, dec, overwrite = args
    key = _digest(np.asarray(ra, float), np.asarray(dec, float), np.array([EPSF_OVERSAMPLING, EPSF_STAMP_PX, EPSF_MAX_ITERS], float), EPSF_ANGLES)

    def build():
        if len(ra) < MIN_PSF_STARS:
            raise RuntimeError(f'{len(ra)} PSF stars, fewer than MIN_PSF_STARS = {MIN_PSF_STARS}')
        image = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b)
        epsf = build_epsf(image.data - background(image).back(), *image.wcs.world_to_pixel_values(np.asarray(ra, float), np.asarray(dec, float)))
        return dict(data=np.asarray(epsf.data, float), oversampling=np.asarray(epsf.oversampling), origin=np.asarray(epsf.origin, float),
                    n_stars=len(ra), widths=epsf_widths(epsf) * image.pixel_scale, angles=EPSF_ANGLES, cd=image.wcs.pixel_scale_matrix,
                    fwhm_header=image.fwhm_px * image.pixel_scale)
    def cached():
        if (field, b, ccd, qid) in EXCLUDED_IMAGES:      # before the cache: an earlier build's file must go
            raise RuntimeError(f'excluded: {EXCLUDED_IMAGES[field, b, ccd, qid]}')
        return cached_npz(path, key, build, overwrite)
    path = epsf_path(field, ccd, qid, b, data_dir)
    return try_image(path, cached)


def build_epsfs(field: int, src: pd.DataFrame, stars: Dict[str, np.ndarray], data_dir: Optional[str] = None, n_jobs: Optional[int] = None,
                overwrite: bool = False) -> pd.DataFrame:
    """Build and save the ePSF of every reference image (band b, `{b}_ccd`, `{b}_qid`) the table's rows lie on, each from
    its `stars[b]` rows. Images run in `n_jobs` processes (`run_jobs`). Returns the images left without one
    (`image_failures`)."""
    tasks = []
    for b in BANDS:
        ccd, qid = row_images(src, b)
        for c, q in images_of(src, b):
            st = (ccd == c) & (qid == q) & stars[b]
            tasks.append((field, b, c, q, data_dir, src.ra.values[st], src.dec.values[st], overwrite))
    return image_failures('epsf', tasks, run_jobs(_epsf_job, tasks, n_jobs), [len(t[5]) for t in tasks])
