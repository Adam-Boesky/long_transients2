"""Whether ZTF could have shown a source as its own peak beside a brighter neighbour, from each image's ePSF.

Per reference image, a grid (`blend_grid`, saved by `build_blend_grids` in the build) of the separation inside which a neighbour of
one magnitude hides a source of another, the pair lying along a given direction in the image: `kron.cull_peaks`' rule
applied to the pair as the image's ePSF (`epsf`), header zero point and segmentation-image noise predict it. A filter
table's PS1-only bands are then judged against the grids of the images they lie on (`annotate_blends`).
Notebooks/resolvability_cut.ipynb has the method and its checks on field 515.
"""
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .epsf import EPSF_ANGLES, EPSF_STAMP_PX, epsf_path, image_failures, load_epsf, try_image
from .ztf_objects import field_dir, quadrant_name
from .ztf_products import refimg_path
from .images import load_refimg
from .ps1_stack import BANDS
from .kron import CULL_NSIGMA, SEG_SMOOTH_SIGMA_PSF, SEG_THRESH_SIGMA, prepare, segmentation_image
from .utils import _digest, attach_columns, cached_npz, chord, chord_to_arcsec, get_data_path, images_of, row_images, run_jobs, sky_xyz

BLEND_ANGLES = np.r_[EPSF_ANGLES[::3], 180.0]   # the directions of a pair the blend grid holds; 180 repeats 0, so every direction lies between two
BLEND_MAG_STEP = 0.25                        # grid step in both magnitudes
BLEND_N_SRC = 40                             # source magnitudes: this many steps up from the faintest the grid holds
BLEND_NBR_MAGS = np.arange(13.0, 24.01, BLEND_MAG_STEP)
BLEND_SEP_PX = np.arange(0.5, EPSF_STAMP_PX // 2 + 1e-9, 0.05)   # separations tried, out to the ePSF stamp's edge
BLEND_FILE_VERSION = 2                       # of the saved file's layout (2: the grid's axes are saved with it)


def blend_grid(data: np.ndarray, oversampling, origin, zero_point: float, gain: float, sigma_sky: float, rms: float,
               sigma_psf: float) -> Tuple[np.ndarray, np.ndarray]:
    """For one image: how close a neighbour must be to hide a source, by their two magnitudes and the pair's direction.

    Returns (source mags [BLEND_N_SRC], grid [source mag, BLEND_NBR_MAGS, BLEND_ANGLES]). A grid value is the widest
    separation (px) at which the source is still hidden: BLEND_SEP_PX[0] if never, the stamp's radius if out to its edge.

    The pair is modelled as two copies of the ePSF (`data`, `oversampling`, `origin`), scaled to their fluxes by
    `zero_point` and smoothed like the segmentation image. The source is hidden when `kron.cull_peaks` would cull it:
    the lowest value between the two peaks exceeds max(source peak - CULL_NSIGMA sigma, SEG_THRESH_SIGMA `rms`), with
    sigma the pixel noise at the source (`sigma_sky` plus the model light's Poisson term over `gain`) scaled to `rms`.

    The faintest source magnitude is the one whose own peak is (CULL_NSIGMA + SEG_THRESH_SIGMA) `rms`; the others are
    brighter in steps of BLEND_MAG_STEP."""
    over = float(np.atleast_1d(oversampling)[0]); x0, y0 = np.asarray(origin, float)
    psf = np.clip(np.asarray(data, float), 0, None); psf /= psf.sum() / over ** 2                 # DN per px of a 1 DN source
    sm = gaussian_filter(psf, SEG_SMOOTH_SIGMA_PSF * sigma_psf * over)
    src = zero_point - 2.5 * np.log10((CULL_NSIGMA + SEG_THRESH_SIGMA) * rms / sm.max()) - BLEND_MAG_STEP * np.arange(BLEND_N_SRC)[::-1]
    ft, fn = 10 ** (-0.4 * (src - zero_point))[:, None], 10 ** (-0.4 * (BLEND_NBR_MAGS - zero_point))[None, :]
    rmax = float(EPSF_STAMP_PX // 2); r = np.arange(-rmax, rmax + 1e-9, 0.05)
    out = np.full((len(src), len(BLEND_NBR_MAGS), len(BLEND_ANGLES)), BLEND_SEP_PX[0])
    for j, deg in enumerate(BLEND_ANGLES[:-1]):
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
    out[..., -1] = out[..., 0]                                                                    # 180 deg is the same direction as 0
    return src, out


def blend_path(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> str:
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'blend_{quadrant_name(ccd, qid)}_{band}.npz')


def _blend_job(args) -> Optional[str]:
    """One image's blend grid (`blend_grid`, in arcsec) from its saved ePSF and its segmentation image's noise, saved with
    its three axes; cached, keyed by the ePSF and the grid's parameters. Returns the error that left it without one
    (`try_image`): no ePSF, or whatever the build raised."""
    field, b, ccd, qid, data_dir, overwrite = args
    path = blend_path(field, ccd, qid, b, data_dir)
    return try_image(path, lambda: _save_blend(path, *args))


def _save_blend(path: str, field: int, b: str, ccd: int, qid: int, data_dir: Optional[str], overwrite: bool) -> None:
    _, f = load_epsf(epsf_path(field, ccd, qid, b, data_dir))
    key = _digest(np.frombuffer(str(f['key']).encode(), np.uint8), BLEND_ANGLES, BLEND_NBR_MAGS, BLEND_SEP_PX,
                  np.array([BLEND_MAG_STEP, BLEND_N_SRC, CULL_NSIGMA, SEG_THRESH_SIGMA, SEG_SMOOTH_SIGMA_PSF, BLEND_FILE_VERSION], float))

    def build():
        image = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b)
        frame = prepare(image, np.zeros(0), np.zeros(0), do_segment=False)
        _, rms = segmentation_image(frame)
        src, grid = blend_grid(f['data'], f['oversampling'], f['origin'], image.zero_point, image.gain, frame.sigma_sky, rms, frame.sigma_psf)
        return dict(grid=(grid * image.pixel_scale).astype(np.float32), src_mags=src, nbr_mags=BLEND_NBR_MAGS, angles=BLEND_ANGLES,
                    cd=image.wcs.pixel_scale_matrix, rms=rms, sigma_sky=frame.sigma_sky)
    cached_npz(path, key, build, overwrite)


def build_blend_grids(field: int, src: pd.DataFrame, data_dir: Optional[str] = None, n_jobs: Optional[int] = None, overwrite: bool = False) -> pd.DataFrame:
    """Build and save the blend grid of every reference image the table's rows lie on, from its saved ePSF
    (`epsf.build_epsfs` first). Images run in `n_jobs` processes (`run_jobs`). Returns the images left without one
    (`epsf.image_failures`), those without an ePSF included: an image has a grid only if its whole build succeeded."""
    tasks = [(field, b, c, q, data_dir, overwrite) for b in BANDS for c, q in images_of(src, b)]
    return image_failures('blend', tasks, run_jobs(_blend_job, tasks, n_jobs))


@dataclass
class BlendGrid:
    """One image's saved blend grid with its axes."""
    src_mags: np.ndarray     # source magnitudes, ascending; the last is the faintest the image can show as a peak
    nbr_mags: np.ndarray     # neighbour magnitudes, ascending
    angles: np.ndarray       # the pair's direction in the image (deg from +x towards +y), from 0 to 180; 180 repeats 0
    grid: np.ndarray         # [source mag, neighbour mag, angle]: `blend_grid`'s, in arcsec
    cd: np.ndarray           # [2, 2]: the image's pixel-to-sky matrix (deg per px)

    def boundary(self, src_mag: np.ndarray, nbr_mag: np.ndarray, angle: np.ndarray) -> np.ndarray:
        """The separation (arcsec) inside which each pair's source is hidden: the grid, interpolated linearly in source
        magnitude, neighbour magnitude and the pair's direction in the image. Magnitudes off the grid take its edge;
        the angle wraps every 180 deg."""
        src_mag, nbr_mag = np.asarray(src_mag, float), np.asarray(nbr_mag, float)   # float32 would round the clip past the edge
        return RegularGridInterpolator((self.src_mags, self.nbr_mags, self.angles), self.grid)(
            (np.clip(src_mag, self.src_mags[0], self.src_mags[-1]), np.clip(nbr_mag, self.nbr_mags[0], self.nbr_mags[-1]), np.asarray(angle) % 180))


def field_blend_grids(field: int, data_dir: Optional[str] = None) -> Dict[str, Dict[Tuple[int, int], BlendGrid]]:
    """Per band, the field's saved blend grids by (ccd, quadrant)."""
    out = {b: {} for b in BANDS}
    for b in BANDS:
        for c in range(1, 17):
            for q in range(1, 5):
                path = blend_path(field, c, q, b, data_dir)
                if os.path.exists(path):
                    with np.load(path) as z:
                        out[b][c, q] = BlendGrid(z['src_mags'], z['nbr_mags'], z['angles'], z['grid'], z['cd'])
    return out


def annotate_blends(src: pd.DataFrame, grids: Dict[str, Dict[Tuple[int, int], BlendGrid]]) -> pd.DataFrame:
    """Adds, per band, the brighter neighbour that hides each PS1 object ZTF did not detect (NaN if none):
      `{b}_ztf_blend_arcsec`        separation from the neighbour
      `{b}_ztf_blend_dmag`          how much brighter the neighbour is
      `{b}_ztf_blend_limit_arcsec`  separation below which the neighbour hides it (`BlendGrid.boundary`)
    and `{b}_ztf_image_built`: the row's image has a saved grid, so its build succeeded (True off every image).
    A neighbour is a ZTF detection in the band that is matched to PS1. An image without a grid hides nothing."""
    cols = {}
    in_both = (src.ztf_idx.values >= 0) & (src.ps1_idx.values >= 0)
    for b in BANDS:
        band_grids = grids[b]
        ztf_mag, ps1_mag = src[f'{b}_ztf_psf'].values, src[f'{b}_ps1_psf'].values
        ccd, qid = row_images(src, b)
        on_image = (ccd >= 1) & (ccd <= 16) & (qid >= 1) & (qid <= 4)
        built = ~on_image | np.array([image in band_grids for image in zip(ccd.tolist(), qid.tolist())], bool)
        targets = np.flatnonzero((src.ps1_idx.values >= 0) & np.isfinite(ps1_mag) & ~np.isfinite(ztf_mag) & on_image & built)   # in PS1, not in ZTF
        neighbours = np.flatnonzero(in_both & np.isfinite(ztf_mag))
        blend_sep, blend_dmag, blend_limit = (np.full(len(src), np.nan, np.float32) for _ in range(3))
        if len(targets) and len(neighbours):
            images = [(int(c), int(q)) for c, q in np.unique(np.c_[ccd[targets], qid[targets]], axis=0)]

            # every (target, neighbour) pair closer than the widest limit of any grid
            max_limit = max(float(band_grids[image].grid.max()) for image in images)
            pairs = cKDTree(sky_xyz(src.ps1_ra.values[targets], src.ps1_dec.values[targets])).sparse_distance_matrix(
                cKDTree(sky_xyz(src.ra.values[neighbours], src.dec.values[neighbours])), chord(max_limit), output_type='coo_matrix')
            target, neighbour, sep = targets[pairs.row], neighbours[pairs.col], chord_to_arcsec(pairs.data)
            dmag = ps1_mag[target] - ztf_mag[neighbour]

            # each pair's limit from its image's grid, at the two magnitudes and the pair's direction in the image
            dra = (src.ra.values[neighbour] - src.ps1_ra.values[target] + 180) % 360 - 180
            east, north = dra * np.cos(np.radians(src.ps1_dec.values[target])), src.dec.values[neighbour] - src.ps1_dec.values[target]
            limit = np.full(len(sep), np.nan)
            for c, q in images:
                here = (ccd[target] == c) & (qid[target] == q)
                image_grid = band_grids[c, q]
                dx, dy = np.linalg.solve(image_grid.cd, [east[here], north[here]])          # the sky offset (deg) in pixels
                limit[here] = image_grid.boundary(ps1_mag[target[here]], ztf_mag[neighbour[here]], np.degrees(np.arctan2(dy, dx)))

            hidden = np.flatnonzero((dmag >= 0) & (sep < limit))
            hidden = hidden[np.argsort(-sep[hidden])]                      # the nearest written last: it is the one recorded
            blend_sep[target[hidden]], blend_dmag[target[hidden]], blend_limit[target[hidden]] = sep[hidden], dmag[hidden], limit[hidden]
        cols[f'{b}_ztf_blend_arcsec'], cols[f'{b}_ztf_blend_dmag'], cols[f'{b}_ztf_blend_limit_arcsec'] = blend_sep, blend_dmag, blend_limit
        cols[f'{b}_ztf_image_built'] = built
    return attach_columns(src, cols)
