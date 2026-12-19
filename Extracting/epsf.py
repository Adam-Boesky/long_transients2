"""The empirical PSF of each ZTF deep reference image.

IRSA ships no PSF model with the reference images, so each (band, quadrant) image gets an empirical PSF (Anderson &
King 2000, photutils `EPSFBuilder`) from clean, isolated, well-measured stars the caller selects (`build_epsfs`), saved
under the field's `quadrants/` with its half-maximum width along EPSF_ANGLES (`epsf_widths`). An image with fewer than
MIN_PSF_STARS stars raises. The forced photometry (`psf`) and the blend grids (`blend`) read the saved files.
"""
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
from astropy.nddata import NDData
from astropy.table import Table
from photutils.psf import EPSFBuilder, EPSFFitter, ImagePSF, extract_stars
from scipy.ndimage import map_coordinates

from .ztf_kron import _digest, cached_npz, images_of, row_images, run_jobs
from .ztf_objects import field_dir, quadrant_name
from .ztf_products import refimg_path
from .images import load_refimg
from .kron import background
from .utils import get_data_path

BANDS = ('g', 'r', 'i')
EPSF_OVERSAMPLING = 4        # photutils default; the coadd's ~1.8 px FWHM is undersampled
EPSF_STAMP_PX = 19           # star cutouts for the ePSF, radius 9 px: ZTF's own reference PSF radius (refimlog PSF RADIUS)
EPSF_MAX_ITERS = 10
MIN_PSF_STARS = 30           # an image with fewer has no ePSF: `build_epsfs` raises
EPSF_ANGLES = np.arange(0.0, 180.0, 5.0)   # deg, from +x towards +y in image pixels: the directions the ePSF's width is measured along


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
    key = _digest(np.asarray(ra, float), np.asarray(dec, float), np.array([EPSF_OVERSAMPLING, EPSF_STAMP_PX, EPSF_MAX_ITERS], float), EPSF_ANGLES)

    def build():
        image = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b)
        epsf = build_epsf(image.data - background(image).back(), *image.wcs.world_to_pixel_values(np.asarray(ra, float), np.asarray(dec, float)))
        return dict(data=np.asarray(epsf.data, float), oversampling=np.asarray(epsf.oversampling), origin=np.asarray(epsf.origin, float),
                    n_stars=len(ra), widths=epsf_widths(epsf) * image.pixel_scale, angles=EPSF_ANGLES, cd=image.wcs.pixel_scale_matrix,
                    fwhm_header=image.fwhm_px * image.pixel_scale)
    return int(cached_npz(epsf_path(field, ccd, qid, b, data_dir), key, build, overwrite)['n_stars'])


def build_epsfs(field: int, src: pd.DataFrame, stars: Dict[str, np.ndarray], data_dir: Optional[str] = None, n_jobs: Optional[int] = None,
                overwrite: bool = False) -> None:
    """Build and save the ePSF of every reference image (band b, `{b}_ccd`, `{b}_qid`) the table's rows lie on, each from
    its `stars[b]` rows. Images run in `n_jobs` processes (`run_jobs`). Raises, naming every such image, if any has
    fewer than MIN_PSF_STARS stars."""
    tasks = []
    for b in BANDS:
        ccd, qid = row_images(src, b)
        for c, q in images_of(src, b):
            st = (ccd == c) & (qid == q) & stars[b]
            tasks.append((field, b, c, q, data_dir, src.ra.values[st], src.dec.values[st], overwrite))
    short = [f'{t[1]} {quadrant_name(t[2], t[3])}: {len(t[5])}' for t in tasks if len(t[5]) < MIN_PSF_STARS]
    if short:
        raise RuntimeError(f'field {field}: {len(short)} of {len(tasks)} images have fewer than MIN_PSF_STARS = {MIN_PSF_STARS} PSF stars, '
                           f'so no ePSF ({"; ".join(short)})')
    run_jobs(_epsf_job, tasks, n_jobs)
