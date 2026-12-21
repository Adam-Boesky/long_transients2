"""Whether ZTF could have shown a source as its own peak beside a brighter neighbour, from each image's ePSF.

Per reference image, a grid (`blend_grid`, saved by `build_blend_grids` in the build) of the separation inside which a neighbour of
one magnitude hides a source of another, the pair lying along a given direction in the image: `kron.cull_peaks`' rule
applied to the pair as the image's ePSF (`epsf`), header zero point and segmentation-image noise predict it. A filter
table's PS1-only bands are then judged against the grids of the images they lie on (`blend_columns`).
Notebooks/resolvability_cut.ipynb has the method and its checks on field 515.
"""
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .epsf import EPSF_ANGLES, EPSF_STAMP_PX, epsf_path, load_epsf
from .ztf_objects import field_dir, quadrant_name
from .ztf_products import refimg_path
from .images import load_refimg
from .ps1_stack import BANDS
from .kron import CULL_NSIGMA, SEG_SMOOTH_SIGMA_PSF, SEG_THRESH_SIGMA, prepare, segmentation_image
from .utils import _digest, cached_npz, chord, chord_to_arcsec, get_data_path, images_of, row_images, run_jobs, sky_xyz

BLEND_ANGLES = EPSF_ANGLES[::3]              # the directions of a pair the blend grid is built along
BLEND_MAG_STEP = 0.25                        # grid step in both magnitudes
BLEND_N_SRC = 40                             # source magnitudes: this many steps up from the faintest the grid holds
BLEND_NBR_MAGS = np.arange(13.0, 24.01, BLEND_MAG_STEP)
BLEND_SEP_PX = np.arange(0.5, EPSF_STAMP_PX // 2 + 1e-9, 0.05)   # separations tried, out to the ePSF stamp's edge


def blend_grid(data: np.ndarray, oversampling, origin, zero_point: float, gain: float, sigma_sky: float, rms: float,
               sigma_psf: float) -> Tuple[np.ndarray, np.ndarray]:
    """(source mags [BLEND_N_SRC], grid [source mag, BLEND_NBR_MAGS, BLEND_ANGLES]): the widest separation (px) at which
    a source of that magnitude is still hidden by a neighbour of that magnitude, the pair lying along that direction.
    Hidden is `kron.cull_peaks`' rule on the predicted segmentation image: the ePSF (`data`, with its `oversampling`
    and `origin`) smoothed as that image is, scaled to each flux by the header `zero_point`, cut along the direction;
    the source is hidden where the lowest value between the two exceeds max(peak - CULL_NSIGMA sigma,
    SEG_THRESH_SIGMA rms), sigma the pixel noise at the source (`sigma_sky` and the Poisson term of the model light
    over `gain`) scaled to the segmentation image's `rms`. The faintest source magnitude is the one whose own peak is
    (CULL_NSIGMA + SEG_THRESH_SIGMA) rms; the rest step up from it by BLEND_MAG_STEP. The smallest value is
    BLEND_SEP_PX[0], the largest the stamp's radius (hidden out to its edge)."""
    over = float(np.atleast_1d(oversampling)[0]); x0, y0 = np.asarray(origin, float)
    psf = np.clip(np.asarray(data, float), 0, None); psf /= psf.sum() / over ** 2                 # DN per px of a 1 DN source
    sm = gaussian_filter(psf, SEG_SMOOTH_SIGMA_PSF * sigma_psf * over)
    src = zero_point - 2.5 * np.log10((CULL_NSIGMA + SEG_THRESH_SIGMA) * rms / sm.max()) - BLEND_MAG_STEP * np.arange(BLEND_N_SRC)[::-1]
    ft, fn = 10 ** (-0.4 * (src - zero_point))[:, None], 10 ** (-0.4 * (BLEND_NBR_MAGS - zero_point))[None, :]
    rmax = float(EPSF_STAMP_PX // 2); r = np.arange(-rmax, rmax + 1e-9, 0.05)
    out = np.full((len(src), len(BLEND_NBR_MAGS), len(BLEND_ANGLES)), BLEND_SEP_PX[0])
    for j, deg in enumerate(BLEND_ANGLES):
        t = np.radians(deg)
        raw, smooth = (map_coordinates(a, [y0 + r * over * np.sin(t), x0 + r * over * np.cos(t)], order=3, mode='constant') for a in (psf, sm))
        raw, smooth = (raw + raw[::-1]) / 2, (smooth + smooth[::-1]) / 2                          # the two senses of the cut
        at = lambda cut, x: np.interp(x, r, cut, left=0.0, right=0.0)
        for sep in BLEND_SEP_PX:                                                                  # neighbour at 0, source at sep
            s = np.linspace(0, sep, max(int(sep / 0.05), 8) + 1)
            p = fn[..., None] * at(smooth, s) + ft[..., None] * at(smooth, s - sep)
            sig = np.sqrt(sigma_sky ** 2 + (fn * at(raw, sep) + ft * at(raw, 0.0)) / gain) * rms / sigma_sky
            hidden = p.min(-1) > np.maximum(p[..., -1] - CULL_NSIGMA * sig, SEG_THRESH_SIGMA * rms)
            out[hidden, j] = min(sep + 0.05, rmax)
    return src, out


def blend_path(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> str:
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'blend_{quadrant_name(ccd, qid)}_{band}.npz')


def _blend_job(args) -> None:
    """One image's blend grid (`blend_grid`, in arcsec) from its saved ePSF and its segmentation image's noise; cached,
    keyed by the ePSF and the grid's parameters."""
    field, b, ccd, qid, data_dir, overwrite = args
    _, f = load_epsf(epsf_path(field, ccd, qid, b, data_dir))
    key = _digest(np.frombuffer(str(f['key']).encode(), np.uint8), BLEND_ANGLES, BLEND_NBR_MAGS, BLEND_SEP_PX,
                  np.array([BLEND_MAG_STEP, BLEND_N_SRC, CULL_NSIGMA, SEG_THRESH_SIGMA, SEG_SMOOTH_SIGMA_PSF], float))

    def build():
        image = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b)
        frame = prepare(image, np.zeros(0), np.zeros(0), do_segment=False)
        _, rms = segmentation_image(frame)
        src, grid = blend_grid(f['data'], f['oversampling'], f['origin'], image.zero_point, image.gain, frame.sigma_sky, rms, frame.sigma_psf)
        return dict(grid=(grid * image.pixel_scale).astype(np.float32), limit=src[-1], cd=image.wcs.pixel_scale_matrix, rms=rms, sigma_sky=frame.sigma_sky)
    cached_npz(blend_path(field, ccd, qid, b, data_dir), key, build, overwrite)


def build_blend_grids(field: int, src: pd.DataFrame, data_dir: Optional[str] = None, n_jobs: Optional[int] = None, overwrite: bool = False) -> None:
    """Build and save the blend grid of every reference image the table's rows lie on, from its saved ePSF
    (`epsf.build_epsfs` first; a missing one raises). Images run in `n_jobs` processes (`run_jobs`)."""
    run_jobs(_blend_job, [(field, b, c, q, data_dir, overwrite) for b in BANDS for c, q in images_of(src, b)], n_jobs)


@dataclass
class BlendGrids:
    """One band's saved blend grids as [ccd, quadrant] tables; NaN where an image has none."""
    limit: np.ndarray        # [17, 5]: the grid's faintest source magnitude
    grid: np.ndarray         # [17, 5, source mag, neighbour mag, angle]: `blend_grid`'s, in arcsec
    cd: np.ndarray           # [17, 5, 2, 2]: the image's pixel-to-sky matrix (deg per px)

    def boundary(self, ccd: np.ndarray, qid: np.ndarray, src_mag: np.ndarray, nbr_mag: np.ndarray, angle: np.ndarray) -> np.ndarray:
        """The separation (arcsec) inside which each pair's source is hidden: the image's grid interpolated linearly at
        the source's magnitude, the neighbour's and the pair's direction in the image (deg from +x towards +y, period
        180). Magnitudes beyond the grid take its edge, so a source fainter than the image's limit is judged as one at
        the limit."""
        n_src, n_nbr, n_ang = self.grid.shape[2:]
        u = np.clip((np.asarray(src_mag, float) - self.limit[ccd, qid]) / BLEND_MAG_STEP + n_src - 1, 0, n_src - 1)
        v = np.clip((np.asarray(nbr_mag, float) - BLEND_NBR_MAGS[0]) / BLEND_MAG_STEP, 0, n_nbr - 1)
        w = (np.asarray(angle, float) % 180) / (180 / n_ang)
        iu, iv, iw = np.minimum(u.astype(int), n_src - 2), np.minimum(v.astype(int), n_nbr - 2), np.floor(w).astype(int) % n_ang
        tu, tv, tw = u - iu, v - iv, w - np.floor(w)
        out = np.zeros(len(u))
        for du, wu in ((0, 1 - tu), (1, tu)):
            for dv, wv in ((0, 1 - tv), (1, tv)):
                for dw, ww in ((0, 1 - tw), (1, tw)):
                    out += wu * wv * ww * self.grid[ccd, qid, iu + du, iv + dv, (iw + dw) % n_ang]
        return out


def field_blend_grids(field: int, data_dir: Optional[str] = None) -> Dict[str, BlendGrids]:
    """Per band, the field's saved blend grids."""
    shape = (BLEND_N_SRC, len(BLEND_NBR_MAGS), len(BLEND_ANGLES))
    out = {b: BlendGrids(np.full((17, 5), np.nan), np.full((17, 5) + shape, np.nan, np.float32), np.full((17, 5, 2, 2), np.nan)) for b in BANDS}
    for b in BANDS:
        for c in range(1, 17):
            for q in range(1, 5):
                path = blend_path(field, c, q, b, data_dir)
                if os.path.exists(path):
                    with np.load(path) as z:
                        out[b].limit[c, q], out[b].grid[c, q], out[b].cd[c, q] = z['limit'], z['grid'], z['cd']
    return out


def blend_columns(src: pd.DataFrame, grids: Dict[str, BlendGrids]) -> Dict[str, np.ndarray]:
    """Per band, for every PS1 object of a filter table that ZTF's catalog does not have in it and ZTF could not have
    shown as its own peak, the nearest neighbour that hides it: `{b}_ztf_blend_arcsec` (their separation),
    `{b}_ztf_blend_dmag` (how much brighter the neighbour is) and `{b}_ztf_blend_limit_arcsec` (the separation inside
    which that neighbour hides it); all NaN where nothing hides it. A neighbour is an object matched in both surveys
    with a ZTF detection in the band, at its ZTF position and ZTF PSF magnitude (what ZTF recorded: a merged detection
    sits towards the hidden object and holds its flux). It hides the object, at its PS1 position and PS1 PSF magnitude,
    if it is at least as bright and closer than the image's grid gives for the two magnitudes and the pair's direction
    in the image (`BlendGrids.boundary`). A fainter neighbour hides nothing: the merged peak would be on the object,
    which would then be matched. An object on an image with no saved grid raises."""
    n = len(src); cols = {}
    matched = (src.ztf_idx.values >= 0) & (src.ps1_idx.values >= 0)
    for b in BANDS:
        g = grids[b]
        zmag, pmag = src[f'{b}_ztf_psf'].values, src[f'{b}_ps1_psf'].values
        ccd, qid = row_images(src, b)
        on = (ccd >= 1) & (ccd <= 16) & (qid >= 1) & (qid <= 4)
        tgt = np.flatnonzero((src.ps1_idx.values >= 0) & np.isfinite(pmag) & ~np.isfinite(zmag) & on)
        nbr = np.flatnonzero(matched & np.isfinite(zmag))
        sep_out, dm_out, lim_out = (np.full(n, np.nan, np.float32) for _ in range(3))
        if len(tgt) and len(nbr):
            images = np.unique(np.c_[ccd[tgt], qid[tgt]], axis=0)
            bad = [(int(c), int(q)) for c, q in images if not np.isfinite(g.limit[c, q])]
            if bad:
                raise RuntimeError(f'{b}: no saved blend grid for the images (ccd, quadrant) {bad}')
            reach = float(g.grid[images[:, 0], images[:, 1]].max())
            pairs = cKDTree(sky_xyz(src.ps1_ra.values[tgt], src.ps1_dec.values[tgt])).sparse_distance_matrix(
                cKDTree(sky_xyz(src.ra.values[nbr], src.dec.values[nbr])), chord(reach), output_type='coo_matrix')
            i, j, sep = tgt[pairs.row], nbr[pairs.col], chord_to_arcsec(pairs.data)
            dm = pmag[i] - zmag[j]
            cd = g.cd[ccd[i], qid[i]]
            dx = (src.ra.values[j] - src.ps1_ra.values[i] + 180) % 360 - 180                   # the pair's sky offset (deg) ...
            east, north = dx * np.cos(np.radians(src.ps1_dec.values[i])), src.dec.values[j] - src.ps1_dec.values[i]
            det = cd[:, 0, 0] * cd[:, 1, 1] - cd[:, 0, 1] * cd[:, 1, 0]                         # ... and its direction in pixels (cd^-1)
            angle = np.degrees(np.arctan2((cd[:, 0, 0] * north - cd[:, 1, 0] * east) / det, (cd[:, 1, 1] * east - cd[:, 0, 1] * north) / det))
            bound = g.boundary(ccd[i], qid[i], pmag[i], zmag[j], angle)
            hides = np.flatnonzero((dm >= 0) & (sep < bound))
            hides = hides[np.argsort(-sep[hides])]                         # the nearest written last: it is the one recorded
            sep_out[i[hides]], dm_out[i[hides]], lim_out[i[hides]] = sep[hides], dm[hides], bound[hides]
        cols[f'{b}_ztf_blend_arcsec'], cols[f'{b}_ztf_blend_dmag'], cols[f'{b}_ztf_blend_limit_arcsec'] = sep_out, dm_out, lim_out
    return cols
