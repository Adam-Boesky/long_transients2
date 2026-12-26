"""The empirical PSF of each ZTF deep reference image.

IRSA ships no PSF model with the reference images, so the build gives each (band, quadrant) image an empirical PSF
(Anderson & King 2000, photutils `EPSFBuilder`) from the merged table's clean, isolated point sources (`psf_stars`,
`build_epsfs`), saved under the field's `quadrants/` with its half-maximum width along EPSF_ANGLES (`epsf_widths`). An
image with fewer than EPSF_FALLBACK_BELOW stars, or whose ePSF is unsound (`check_epsf`), is built instead from the stars
isolated from all but faint neighbours (`psf_stars(faint_neighbours=True)`); the file records which (`selection`). An
image in EXCLUDED_IMAGES, with fewer than MIN_PSF_STARS of those, or whose ePSF is still unsound, is left without one
and reported (`image_failures`). Each file also records how its build went (`build_record`).
The forced photometry (`psf`) and the blend grids (`blend`) read the saved files.
"""
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import photutils
from astropy.nddata import NDData
from astropy.table import Table
from photutils.psf import EPSFBuilder, ImagePSF, extract_stars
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
EPSF_MAX_ITERS = 20          # a build stops when its star centres settle: the slowest of 39 test images took 18
EPSF_ALIAS_PASSBAND = 0.7    # cycles per px; photutils' value for seeing-limited data (default 0.8): the same ePSF in fewer iterations
EPSF_REFINEMENT_ITERS = 0    # the refinement restores signal near 1 cycle per px, which a ~2 px FWHM has none of, at 2.7x the time
MIN_PSF_STARS = 30           # an image with fewer has no ePSF: `build_epsfs` reports it
EPSF_FALLBACK_BELOW = 100    # with fewer standard stars most ePSFs are noisy or diverge: the image uses the faint-neighbour stars
SELECTIONS = ('standard', 'faint_neighbours')      # a saved ePSF's `selection`: `psf_stars`, plain or with `faint_neighbours`
EPSF_WIDTH_RANGE = (0.6, 1.6)                # a sound ePSF's widths, over the header seeing (`check_epsf`)
EPSF_CORE_PX, EPSF_CORE_MIN = 3.0, -0.01     # ... and the least value within this radius of its centre, over its peak
EPSF_ANGLES = np.arange(0.0, 180.0, 5.0)   # deg, from +x towards +y in image pixels: the directions the ePSF's width is measured along
# (field, band, ccd, qid) -> why: images left without an ePSF on purpose, so the filter fails that band on them
BAD_ZTF_CATALOGUE = "ZTF's PSF catalogue does not describe the image: no stars below a diagonal, false ones along it"
# MAST blanked every magnitude in these skycells (`ps1_skycells`), so the image's stars cannot be shown point-like and PS1 has nothing to compare with
PS1_POLAR_SKYCELLS = "PS1 DR2 gives its stars no magnitudes: the image lies on skycells MAST lists as mis-registered stacks near the north pole"
# the field's corner nearest the Galactic plane (b = -10 to -11): ~35,000 point sources per image, 12 to 24 of them clear of neighbours
CROWDED = "too crowded for PSF stars: fewer than MIN_PSF_STARS point sources are clear of neighbours, even faint ones"
# M33 fills the quadrant: PS1 splits its disc into ~255,000 objects, so g and r have 10 and 7 PSF stars; i (105) goes with them
RESOLVED_GALAXY = "M33 covers the image: its resolved disc leaves too few isolated point sources, and no clean comparison with PS1"
EXCLUDED_IMAGES = {
    (715, 'r', 4, 3): BAD_ZTF_CATALOGUE,
    **{(651, b, 3, 1): RESOLVED_GALAXY for b in 'gri'},
    (284, 'r', 12, 2): CROWDED, (284, 'i', 12, 2): CROWDED, (284, 'i', 16, 1): CROWDED, (284, 'i', 16, 2): CROWDED,
    **{(862, b, c, q): PS1_POLAR_SKYCELLS for b in 'gri' for c, q in ((1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (2, 4)) if (b, c, q) != ('i', 2, 2)},   # i c02_q2 has 30 stars
    **{(871, b, c, q): PS1_POLAR_SKYCELLS for b in 'gri' for c, q in ((14, 2), (15, 1))},
    **{(870, b, 14, 2): PS1_POLAR_SKYCELLS for b in 'gri'},
    (845, 'g', 16, 1): PS1_POLAR_SKYCELLS,
}
# the stars
PSF_STAR_SNR_MIN = 30.0           # ZTF PSF S/N; it plateaus near 45 brighter than ~18.5 mag (DAOPhot error ~ chi), so 30 keeps every bright star
PSF_STAR_MAG_MIN = 15.0           # brighter than this ZTF saturates
PSF_STAR_CHI, PSF_STAR_SHARP = 1.2, 0.1
PSF_STAR_NAN_DIST = 13.0          # px from a masked pixel: a clean 25 px stamp
PSF_STAR_PSF_KRON_MAX = 0.05      # point-like in PS1: PSF - Kron below this (Chambers et al. 2016)
PSF_STAR_ISOLATION = 15.0         # arcsec clear of other PS1 objects: the 19 px (~9.6" radius) stamp plus a neighbour's wing
PSF_STAR_NEIGHBOUR_NSTACK = 3     # ... detected in more stacks than this (ps1_nStackDetections); fewer are mostly spurious
# the faint-neighbour stars: beyond the inner radius, a neighbour this much fainter than the star (PS1 PSF mag, the image's band) is ignored
PSF_STAR_FAINT_DMAG, PSF_STAR_FAINT_INNER = 3.0, 6.0     # mag (6% of the star's flux), arcsec


# ----------------------------------------------------------------------------------------------- the stars

def isolated(merged: pd.DataFrame, rows: np.ndarray, faint_band: Optional[str] = None) -> np.ndarray:
    """Which of `rows` (bool over the table) have no other row's PS1 object within PSF_STAR_ISOLATION, counting only
    those detected in more than PSF_STAR_NEIGHBOUR_NSTACK stacks. With `faint_band`, a neighbour beyond
    PSF_STAR_FAINT_INNER that is PSF_STAR_FAINT_DMAG fainter than the row in that band does not count; one without a
    magnitude does."""
    nb = np.flatnonzero((merged.ps1_idx.values >= 0) & (merged.ps1_nStackDetections.values > PSF_STAR_NEIGHBOUR_NSTACK))
    cand = np.flatnonzero(rows)
    pairs = cKDTree(sky_xyz(merged.ra.values[cand], merged.dec.values[cand])).sparse_distance_matrix(
        cKDTree(sky_xyz(merged.ps1_ra.values[nb], merged.ps1_dec.values[nb])), chord(PSF_STAR_ISOLATION), output_type='ndarray')
    row, other = cand[pairs['i']], nb[pairs['j']]
    crowds = other != row
    if faint_band is not None:
        mag = merged[f'{faint_band}_ps1_psf'].values
        with np.errstate(invalid='ignore'):
            crowds &= (pairs['v'] < chord(PSF_STAR_FAINT_INNER)) | ~(mag[other] >= mag[row] + PSF_STAR_FAINT_DMAG)
    out = np.asarray(rows, bool).copy()
    out[row[crowds]] = False
    return out


def psf_stars(merged: pd.DataFrame, faint_neighbours: bool = False) -> Dict[str, np.ndarray]:
    """Per band, the merged table's rows each image's ePSF is built from: ZTF detections matched to a PS1 object that
    is point-like in the band, with S/N >= PSF_STAR_SNR_MIN, inside the tight chi / sharp locus, clear of masked pixels and
    of bright stars' masks (`bright_star_masked`), and `isolated`; with `faint_neighbours`, isolated from all but faint
    neighbours in the band. Depends on no filter cut."""
    base = (merged.ztf_idx.values >= 0) & (merged.ps1_idx.values >= 0) & ~bright_star_masked(merged)   # matched, unmasked
    col = lambda b, c: merged[f'{b}_{c}'].values
    with np.errstate(invalid='ignore'):
        clean = {b: base & (col(b, 'ztf_snr') >= PSF_STAR_SNR_MIN) & (col(b, 'ztf_psf') > PSF_STAR_MAG_MIN)
                    & (col(b, 'ztf_chi') <= PSF_STAR_CHI) & (np.abs(col(b, 'ztf_sharp')) <= PSF_STAR_SHARP)
                    & (col(b, 'ztf_nan_dist') > PSF_STAR_NAN_DIST) & (col(b, 'ps1_psf') - col(b, 'ps1_kron') < PSF_STAR_PSF_KRON_MAX)
                 for b in BANDS}
    if faint_neighbours:
        return {b: isolated(merged, clean[b], b) for b in BANDS}
    iso = isolated(merged, np.any(list(clean.values()), axis=0))
    return {b: clean[b] & iso for b in BANDS}


# ----------------------------------------------------------------------------------------------- one ePSF

def build_epsf(sub: np.ndarray, x: np.ndarray, y: np.ndarray):
    """The ePSF build (photutils `EPSFBuildResults`: `.epsf` and the build's diagnostics) of the background-subtracted
    image `sub` from stars at its pixel positions (x, y); stars whose stamp leaves the array are dropped."""
    h = EPSF_STAMP_PX // 2 + 1
    ny, nx = sub.shape
    x, y = np.asarray(x), np.asarray(y)
    inside = (x >= h) & (x < nx - h) & (y >= h) & (y < ny - h)
    stars = extract_stars(NDData(np.nan_to_num(sub)), Table({'x': x[inside], 'y': y[inside]}), size=EPSF_STAMP_PX)
    return EPSFBuilder(oversampling=EPSF_OVERSAMPLING, maxiters=EPSF_MAX_ITERS, alias_passband=EPSF_ALIAS_PASSBAND,
                       refinement_iters=EPSF_REFINEMENT_ITERS, progress_bar=False)(stars)


def build_record(result) -> dict:
    """What photutils reports of an ePSF build, as saved with the ePSF: whether the star centres settled (`converged`
    after the last iteration, `build_converged` after the last before any refinement), the `iterations` run, the last
    one's `converged_fraction` of stars, largest and common centre shift (px) and `epsf_change` (largest, over the peak),
    the stars excluded and those whose fit failed, the smoothing kernel's side (ePSF grid points; 0: none) and the fit
    box (px) it chose, and `center_asymmetry` (px: the ePSF's centre of mass from its centre of symmetry)."""
    info = result.iteration_info
    last, built = info[-1], info[info['stage'] == 'build'][-1]
    asym = result.center_asymmetry
    return dict(converged=bool(result.converged), build_converged=bool(built['converged']), iterations=int(result.iterations),
                converged_fraction=float(result.final_converged_fraction), center_shift_max=float(result.final_center_accuracy),
                center_shift_common=float(last['common_center_shift']), epsf_change=float(last['max_epsf_change']),
                n_excluded=int(result.n_excluded_stars), n_fit_failed=int(last['n_fit_failed']),
                smoothing_px=0 if result.smoothing_kernel is None else result.smoothing_kernel.shape[0],
                fit_box=np.array(result.fit_shape if result.fit_shape is not None else (0, 0), int),
                center_asymmetry=np.array(asym if asym is not None else (np.nan, np.nan), float), photutils=photutils.__version__)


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


def check_epsf(f: dict) -> None:
    """Raises unless a saved ePSF (`load_epsf`'s arrays) is a sound PSF: its widths within EPSF_WIDTH_RANGE of the header
    seeing, and no value within EPSF_CORE_PX of its centre below EPSF_CORE_MIN of its peak (a diverged build has a hole)."""
    w = np.asarray(f['widths'], float) / float(f['fwhm_header'])
    if w.min() < EPSF_WIDTH_RANGE[0] or w.max() > EPSF_WIDTH_RANGE[1]:
        raise RuntimeError(f'ePSF width {w.min():.2f} to {w.max():.2f} of the header seeing, outside {EPSF_WIDTH_RANGE[0]:g} to {EPSF_WIDTH_RANGE[1]:g}')
    d = np.asarray(f['data'], float)
    oy, ox = np.broadcast_to(np.atleast_1d(f['oversampling']), 2).astype(float)
    yy, xx = np.indices(d.shape)
    core = d[np.hypot((xx - f['origin'][0]) / ox, (yy - f['origin'][1]) / oy) < EPSF_CORE_PX].min() / d.max()
    if core < EPSF_CORE_MIN:
        raise RuntimeError(f'ePSF core falls to {100 * core:.0f}% of its peak, below {100 * EPSF_CORE_MIN:g}%')


# ----------------------------------------------------------------------------------------------- saved per image

def epsf_path(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> str:
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'epsf_{quadrant_name(ccd, qid)}_{band}.npz')


def load_epsf(path: str):
    """(the saved ePSF as a model, its file's arrays): `key`, `n_stars`, `widths` (arcsec, at `angles`), `cd` (the image's
    pixel-to-sky matrix, deg per px), `fwhm_header` (arcsec), `selection` (SELECTIONS: the stars it was built from) and
    the build's diagnostics (`build_record`)."""
    with np.load(path) as z:
        f = {k: z[k] for k in z.files}
    f.setdefault('selection', np.array(SELECTIONS[0]))      # files from before the fallback: all standard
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
    """One image's ePSF, saved with its widths and its stars' `selection`; cached, keyed by the stars and the build's
    parameters. From the standard stars (ra, dec) if there are EPSF_FALLBACK_BELOW and the ePSF is sound (`check_epsf`),
    else from `fallback`'s (ra, dec), if given. Returns the error that left it without one (`try_image`): in
    EXCLUDED_IMAGES, too few stars, whatever the build raised, or an unsound ePSF."""
    field, b, ccd, qid, data_dir, ra, dec, overwrite, fallback = args
    path = epsf_path(field, ccd, qid, b, data_dir)

    def saved(ra, dec, selection, why=''):
        ra, dec = np.asarray(ra, float), np.asarray(dec, float)
        key = _digest(ra, dec, np.array([EPSF_OVERSAMPLING, EPSF_STAMP_PX, EPSF_MAX_ITERS, EPSF_ALIAS_PASSBAND, EPSF_REFINEMENT_ITERS], float), EPSF_ANGLES,
                      np.frombuffer(photutils.__version__.encode(), np.uint8),                                   # another photutils builds another ePSF
                      *([] if selection == SELECTIONS[0] else [np.frombuffer(selection.encode(), np.uint8)]))    # the standard key predates `selection`

        def build():
            if len(ra) < MIN_PSF_STARS:
                raise RuntimeError(f'{len(ra)} {selection} PSF stars, fewer than MIN_PSF_STARS = {MIN_PSF_STARS}')
            image = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, b), b)
            result = build_epsf(image.data - background(image).back(), *image.wcs.world_to_pixel_values(ra, dec))
            epsf = result.epsf
            return dict(data=np.asarray(epsf.data, float), oversampling=np.asarray(epsf.oversampling), origin=np.asarray(epsf.origin, float),
                        n_stars=len(ra), widths=epsf_widths(epsf) * image.pixel_scale, angles=EPSF_ANGLES, cd=image.wcs.pixel_scale_matrix,
                        fwhm_header=image.fwhm_px * image.pixel_scale, selection=selection, fallback_reason=why, **build_record(result))
        check_epsf(cached_npz(path, key, build, overwrite))

    def one():
        if (field, b, ccd, qid) in EXCLUDED_IMAGES:      # before the cache: an earlier build's file must go
            raise RuntimeError(f'excluded: {EXCLUDED_IMAGES[field, b, ccd, qid]}')
        if fallback is None:
            return saved(ra, dec, SELECTIONS[0])
        why = f'{len(ra)} standard PSF stars, fewer than EPSF_FALLBACK_BELOW = {EPSF_FALLBACK_BELOW}'
        if len(ra) >= EPSF_FALLBACK_BELOW:
            try:
                return saved(ra, dec, SELECTIONS[0])
            except Exception as e:
                why = f'{type(e).__name__}: {e}'
        saved(*fallback, SELECTIONS[1], why)
    return try_image(path, one)


def build_epsfs(field: int, src: pd.DataFrame, stars: Dict[str, np.ndarray], data_dir: Optional[str] = None, n_jobs: Optional[int] = None,
                overwrite: bool = False, fallback: Optional[Dict[str, np.ndarray]] = None) -> pd.DataFrame:
    """Build and save the ePSF of every reference image (band b, `{b}_ccd`, `{b}_qid`) the table's rows lie on, each from
    its `stars[b]` rows, or from its `fallback[b]` rows where those are too few or give an unsound ePSF (`_epsf_job`).
    Images run in `n_jobs` processes (`run_jobs`). Returns the images left without one (`image_failures`, `n_stars`
    the last selection tried)."""
    tasks, n_stars = [], []
    for b in BANDS:
        ccd, qid = row_images(src, b)
        for c, q in images_of(src, b):
            on = (ccd == c) & (qid == q)
            st, fb = on & stars[b], on & fallback[b] if fallback is not None else None
            tasks.append((field, b, c, q, data_dir, src.ra.values[st], src.dec.values[st], overwrite,
                          None if fb is None else (src.ra.values[fb], src.dec.values[fb])))
            n_stars.append(int(st.sum() if fb is None else fb.sum()))
    return image_failures('epsf', tasks, run_jobs(_epsf_job, tasks, n_jobs), n_stars)
