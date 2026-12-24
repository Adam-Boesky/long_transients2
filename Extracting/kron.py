"""Kron photometry on an `Image` at known source positions, with PS1's radius estimator measured on our own pixels,
so the ZTF Kron magnitudes are an independent measurement that can be compared with PS1's afterwards.

Per image: background and per-pixel noise, a copy smoothed by 0.9 sigma_PSF (used only for the radius), and a
segmentation that mirrors psphot's deblending (`segment`): a compact marker watershed of a 0.6 sigma_PSF-smoothed copy
above 1 sigma, seeded at the positions the caller keeps (`seeds`) and at the cores of bright stars; a position that is
not a seed is absorbed into the basin it lies in (no Kron of its own, `culled`), and leftover above-threshold positions
get basins in a second pass. Which positions to keep is the caller's choice; `cull_peaks` is psphot's rule for it. The floor on the radius is the median plain first moment,
inside a 4 sigma_PSF window, of every source with S/N >= 2 PSF_SN_LIM. Per source, twice:
  window W   = the sky radius (log-spaced annuli, robust median profile, stop where the slope flattens below the sky
               model's sigma or the profile reaches the sky) on the first pass, then
               min(6 R1, sqrt(F_Kron / (pi * sb_min_factor * sigma_sky))); never below 4 sigma_PSF;
  radius R1  = sum sign(f1) sqrt(|f1 f2|) r / sum (f1 + f2)/2 over unmasked mirror-pixel pairs inside W on the
               smoothed image; undefined (no Kron) if either sum is not positive; floored at the stars' R1 and, for
               faint peaks, capped at W;
  flux       = whole-pixel sum inside 2.5 R1 on the unsmoothed image, other sources' segments and bad pixels
               masked, error sqrt(sum variance).
Everything is in pixels inside and arcseconds at the interface.

References
  Kron 1980, ApJS 43, 305: the first-moment radius and the 2.5 R1 aperture.
  Magnier et al. 2020, ApJS 251, 5 (arXiv:1612.05244), section IV.4.3 (eq. 18, the radial moment; R_min from the PSF
    stars) and section IV.6.4 (the refined Kron measurement on the stacks).
  PS1 IPP source, github.com/ps-ipp/ipp-trunk-20250502 (referred to below as IPP:<path>):
    psphot/src/psphotKronIterate.c      psphotKronIterateReadout (windows, iterations, smoothing, floor and cap),
                                        psphotKronRadiusMeasure (the symmetrised moment), psphotKronFluxMeasure (the sum);
    psphot/src/psphotRadialProfileWings.c  the sky radius;
    psphot/src/psphotSourceStats.c and psModules/src/objects/pmSourceMoments.c  pmSourceMinKronRadius (the floor);
    ippconfig/recipes/psphot.config     the recipe values quoted at the constants below.
  Beucher & Meyer 1993, in Mathematical Morphology in Image Processing, ch. 12: marker-controlled watershed, as
    implemented in skimage.segmentation.watershed and used by photutils.segmentation.deblend_sources.
  Bertin & Arnouts 1996, A&AS 117, 393: the filtered-image threshold convention for the segmentation mask.
  Neubert & Protzel 2014, ICPR, 996: the compact watershed (skimage `compactness`).
  IPP:psModules/src/objects/pmFootprintCullPeaks.c and psphot/src/psphotCullPeaks.c: the peak culling (`cull_peaks`).
Differences from psphot that remain: neighbours are masked by segment rather than removed by subtracting their fitted
models; the faint cap and floor are evaluated in this image's own units, the surface-brightness window per PS1 stack
pixel of sky (`sb_min_factor`).
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import sep
from numba import njit
from scipy.ndimage import find_objects, gaussian_filter, label as nd_label
from skimage.segmentation import watershed

from .images import Image
from .utils import img_flux_to_ab_mag

BKG_BOX_ARCSEC = 64.0          # sep background mesh (Source_Extractor used bw=bh=64 px on ZTF)


def _filled(image: Image) -> Tuple[np.ndarray, np.ndarray]:
    """Image with NaNs zeroed, and the boolean bad mask, as sep wants them."""
    bad = image.bad
    return np.where(bad, 0.0, image.data).astype(np.float32), bad


def background(image: Image, box_arcsec: float = BKG_BOX_ARCSEC, filter_size: int = 3) -> sep.Background:
    filled, bad = _filled(image)
    box = int(round(box_arcsec / image.pixel_scale))
    return sep.Background(filled, mask=bad, bw=box, bh=box, fw=filter_size, fh=filter_size)


def noise(image: Image, bkg: sep.Background) -> Tuple[np.ndarray, float]:
    """(err, gain): the background mesh's local rms map plus the gain for a Poisson term. The local map follows
    coverage variations that a global rms misses; it tracks IRSA's `refunc` to within ~1% in the median."""
    return bkg.rms().astype(np.float32), image.gain


# Recipe values. "psphot.config" means the PS1 value in IPP:ippconfig/recipes/psphot.config; "default" means the
# fallback compiled into psphotKronIterate.c when the recipe does not set it.
KRON_FACTOR = 2.5           # aperture radius in units of R1 (Kron 1980; psphotKronFluxMeasure: radKron = 2.5 Mrf)
KRON_ITERATIONS = 2         # psphot.config KRON_ITERATIONS
KRON_WINDOW_FACTOR = 6.0    # second-pass window in units of the first-pass R1 (psphotKronIterateReadout: 6.0 * Mrf)
KRON_SB_MIN_FACTOR = 2.0    # psphot.config KRON_SB_MIN_FACTOR: window limited where mean surface brightness < factor * sigma_sky, per PS1 stack pixel
PS1_STACK_PIXEL_ARCSEC = 0.25   # the pixel that factor is defined on (`sb_min_factor`)
MIN_WINDOW_SIGMA = 4.0      # window never below this many PSF sigma (psphotSourceStats.c: PSF_MOMENTS_RADIUS = 4 Sigma)
SMOOTH_SIGMA_PSF = 0.9      # smoothing sigma in units of sigma_PSF (psphot.config KRON_SMOOTH_SIGMA 1.7 px on a ~1.9 px PSF)
SMOOTH_TRUNCATE = 2.0       # kernel truncated at this many sigma (psphot.config KRON_SMOOTH_NSIGMA)
FAINT_PEAK_SNR = 10.0       # below this peak S/N, R1 is capped at the window (psphotKronRadiusMeasure: sqrt(detValue) < 10)
FLOOR_SNR = 40.0            # sources with S/N above this set the floor (psphotSourceStats.c: 2 * PSF_SN_LIM, PSF_SN_LIM = 20)
SEG_THRESH_SIGMA = 1.0      # pixels above this many sigma (segmentation image) belong to a segment; psphot's footprints (FOOTPRINT_CULL_NSIGMA_MIN = 1)
SEG_SMOOTH_SIGMA_PSF = 0.6  # segmentation image smoothed by this many sigma_PSF (tuned by eye on field 860)
SEG_COMPACTNESS = 0.01      # compact watershed, in units of the segmentation image's rms per pixel of distance (tuned on field 860)
CULL_NSIGMA = 4.0           # a peak survives culling if it stands this many sigma above its saddle to every brighter kept peak (FOOTPRINT_CULL_NSIGMA_DELTA)
STAR_CORE_TOUCH_PX = 3.0    # a bright star's masked core is the masked blob inside its mask circle that comes within this of its position
SKY_NSTEP = 25              # sky-radius profile: log-spaced annuli from 4 sigma_PSF to MAX_RADIUS (psphotRadialProfileWings.c NSTEP)
SKY_MIN_DR_ARCSEC = 0.5     # minimum annulus width (psphotRadialProfileWings.c MIN_DR = 2 PS1 px)
SKY_NSIGMA = 1.0            # profile has reached the sky when its annular median is within this many sigma of zero (NSIGMA = 1.0)
MAX_RADIUS_ARCSEC = 15.0    # cap on the windows and apertures measured here (psphot's stack recipe: EXT_FIT_MAX_RADIUS = 50 px = 12.5")
# `flag` bits: 1-16 say how the measurement went (`measure`), 32-1024 what the source is on this image (`kron_photometry`)
FLAG_NO_RADIUS, FLAG_AT_FLOOR, FLAG_FAINT_CAP, FLAG_TRUNCATED, FLAG_NEGATIVE = 1, 2, 4, 8, 16
FLAG_NOT_ATTEMPTED, FLAG_ABSORBED, FLAG_STAR_BASIN, FLAG_SHARED_BASIN, FLAG_NO_BASIN, FLAG_OFF_IMAGE = 32, 64, 128, 256, 512, 1024
FLAG_NO_KRON = FLAG_NO_RADIUS | FLAG_NEGATIVE | FLAG_NOT_ATTEMPTED | FLAG_ABSORBED | FLAG_OFF_IMAGE   # any of these: no Kron magnitude
FLAG_MEANINGS = {   # bit -> (name, meaning)
    FLAG_NO_RADIUS: ('FLAG_NO_RADIUS', 'the first moment is undefined: no Kron'),
    FLAG_AT_FLOOR: ('FLAG_AT_FLOOR', "radius raised to the image's floor (`moment_floor`)"),
    FLAG_FAINT_CAP: ('FLAG_FAINT_CAP', 'faint peak: radius capped at the window'),
    FLAG_TRUNCATED: ('FLAG_TRUNCATED', 'aperture cut at MAX_RADIUS_ARCSEC'),
    FLAG_NEGATIVE: ('FLAG_NEGATIVE', 'flux <= 0: no magnitude'),
    FLAG_NOT_ATTEMPTED: ('FLAG_NOT_ATTEMPTED', 'the caller did not ask for it (in the band tables: PSF S/N < SEED_SNR_MIN): no Kron'),
    FLAG_ABSORBED: ('FLAG_ABSORBED', "not a seed, and inside another source's basin: no Kron"),
    FLAG_STAR_BASIN: ('FLAG_STAR_BASIN', "the basin at its position is a bright star's core"),
    FLAG_SHARED_BASIN: ('FLAG_SHARED_BASIN', "measured in a basin it owns with another source (a seed on the same pixel, or a star's core)"),
    FLAG_NO_BASIN: ('FLAG_NO_BASIN', 'measured, but below the segmentation threshold: no basin of its own'),
    FLAG_OFF_IMAGE: ('FLAG_OFF_IMAGE', 'position outside the image: no Kron'),
}


def flag_names(flag: int) -> list:
    """The names of the bits set in a `flag` value, e.g. 192 -> ['FLAG_ABSORBED', 'FLAG_STAR_BASIN']."""
    return [name for bit, (name, _) in FLAG_MEANINGS.items() if int(flag) & bit]


def sb_min_factor(pixel_scale: float) -> float:
    """KRON_SB_MIN_FACTOR for an image of this pixel scale (arcsec): the same surface brightness against the noise in
    equal sky area as on a PS1 stack pixel. Per-pixel noise grows as the pixel's side, flux per pixel as its area."""
    return KRON_SB_MIN_FACTOR * pixel_scale / PS1_STACK_PIXEL_ARCSEC


@dataclass
class KronFrame:
    image: Image
    sub: np.ndarray          # background-subtracted, padded, bad -> 0
    smooth: np.ndarray       # sub smoothed, padded
    var: np.ndarray          # per-pixel variance, padded
    bad: np.ndarray          # bad pixels, padded
    segmap: np.ndarray       # 0 = sky, k = source k-1 (into the positions given to `prepare`), > n a bright star's basin, padded
    pad: int
    x: np.ndarray            # padded pixel coordinates of the sources
    y: np.ndarray
    inside: np.ndarray
    sigma_psf: float         # px
    sigma_sky: float         # per-pixel rms of the background-subtracted image (psphot MSKY_DEV)
    sigma_smooth: float      # per-pixel rms of the smoothed image
    sky_slope_min: float     # rms of the background model (psphot.config SKY_SLOPE_MIN: "the sigma of the sky model")
    r_min: float = np.nan    # floor on R1 (px)
    culled: Optional[np.ndarray] = None   # positions absorbed into another seed's basin: no Kron of their own


def prepare(image: Image, ra: np.ndarray, dec: np.ndarray, seeds: Optional[np.ndarray] = None, stars: Optional[pd.DataFrame] = None,
            do_segment: bool = True) -> KronFrame:
    """Background, noise, smoothed copy (psphotKronIterateReadout: psImageSmoothNoMask) and the segmentation (`segment`)
    seeded at `seeds` (boolean over the positions; default every position) and the `stars` cores; `do_segment=False`
    leaves the segmap empty (for `cull_peaks`, which needs only the pixels)."""
    bkg = background(image)
    bad = image.bad
    back = bkg.back()
    sub = np.where(bad, 0.0, image.data - back).astype(np.float64)       # float64 throughout: the compiled loop and the reference functions then agree to rounding
    err, gain = noise(image, bkg)                    # local background rms; source Poisson term from the gain
    var = (err ** 2 + np.clip(sub, 0.0, None) / gain).astype(np.float64)
    sigma_psf = image.fwhm_px / 2.3548
    smooth = gaussian_filter(sub, SMOOTH_SIGMA_PSF * sigma_psf, truncate=SMOOTH_TRUNCATE).astype(np.float64)
    sigma_sky = float(bkg.globalrms)
    sigma_smooth = _rstd(smooth[~bad])
    sky_slope_min = _rstd(back[~bad])

    # pad every array by the largest possible cutout so edge sources get centred, in-bounds cutouts; padding is masked
    pad = int(np.ceil(KRON_FACTOR * MAX_RADIUS_ARCSEC / image.pixel_scale)) + 2
    P = lambda a, fill: np.pad(a, pad, constant_values=fill)
    x, y = (np.asarray(v, float) + pad for v in image.wcs.world_to_pixel_values(np.asarray(ra, float), np.asarray(dec, float)))
    ny, nx = image.shape
    inside = np.isfinite(x) & np.isfinite(y) & (x >= pad) & (x < nx + pad) & (y >= pad) & (y < ny + pad)
    frame = KronFrame(image=image, sub=P(sub, 0.0), smooth=P(smooth, 0.0), var=P(var, np.nan), bad=P(bad, True),
                      segmap=np.zeros((ny + 2 * pad, nx + 2 * pad), np.int32), pad=pad, x=x, y=y, inside=inside, sigma_psf=sigma_psf,
                      sigma_sky=sigma_sky, sigma_smooth=sigma_smooth, sky_slope_min=sky_slope_min)
    if do_segment:
        segment(frame, np.ones(len(x), bool) if seeds is None else seeds, stars)
    return frame


def _rstd(a: np.ndarray) -> float:
    return float(1.4826 * np.nanmedian(np.abs(a - np.nanmedian(a))))


# ----------------------------------------------------------------------------------------------- segmentation

def segmentation_image(frame: KronFrame) -> Tuple[np.ndarray, float]:
    """(the padded background-subtracted image smoothed by SEG_SMOOTH_SIGMA_PSF sigma_PSF, its robust per-pixel rms over
    usable pixels): what the footprints, the culling and the watershed all work on."""
    sm = gaussian_filter(frame.sub, SEG_SMOOTH_SIGMA_PSF * frame.sigma_psf, truncate=SMOOTH_TRUNCATE)
    return sm, _rstd(sm[~frame.bad])


def _pixel(frame: KronFrame) -> Tuple[np.ndarray, np.ndarray]:
    return np.round(np.nan_to_num(frame.x)).astype(int), np.round(np.nan_to_num(frame.y)).astype(int)


def _star_pixels(frame: KronFrame, stars: Optional[pd.DataFrame]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Padded pixel positions and mask radii (px) of the `stars` (columns ra, dec, radius_arcsec) on the image,
    brightest (largest radius) first."""
    if stars is None or not len(stars):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    s = stars.sort_values('radius_arcsec', ascending=False)
    sx, sy = (np.asarray(v, float) + frame.pad for v in frame.image.wcs.world_to_pixel_values(s.ra.values, s.dec.values))
    ny, nx = frame.image.shape
    on = np.isfinite(sx) & np.isfinite(sy) & (sx >= frame.pad) & (sy >= frame.pad) & (sx < nx + frame.pad) & (sy < ny + frame.pad)
    return sx[on], sy[on], s.radius_arcsec.values[on] / frame.image.pixel_scale


def cull_peaks(frame: KronFrame, sm: np.ndarray, rms: float, always: np.ndarray, candidates: np.ndarray,
               stars: Optional[pd.DataFrame] = None, nsigma: float = CULL_NSIGMA) -> np.ndarray:
    """psphot's peak culling (IPP:psModules/src/objects/pmFootprintCullPeaks.c), on the segmentation image `sm`.
    Footprints are the connected pixels above SEG_THRESH_SIGMA rms. The `candidates` are taken brightest first; one is
    culled if the connected region above max(peak - nsigma sigma, SEG_THRESH_SIGMA rms) that holds it, within its
    footprint, also holds a brighter kept peak, by any path. Kept peaks: the `always` positions (never culled), the
    stars' positions (brighter than anything) and the candidates kept so far. sigma is the pixel noise at the peak,
    scaled to the smoothed image. Returns the boolean `kept` over the positions (False outside `candidates`)."""
    n = len(frame.x); ins = frame.inside
    xi, yi = _pixel(frame)
    peak = np.full(n, np.nan); peak[ins] = sm[yi[ins], xi[ins]]
    v = np.full(n, np.nan); v[ins] = frame.var[yi[ins], xi[ins]]
    sig = np.sqrt(np.where(np.isfinite(v), v, frame.sigma_sky ** 2)) * rms / frame.sigma_sky
    fp, _ = nd_label((sm > SEG_THRESH_SIGMA * rms) & ~frame.bad)
    boxes = find_objects(fp)
    fid = np.zeros(n, np.int64); fid[ins] = fp[yi[ins], xi[ins]]
    kept_in = {}                                                   # footprint -> [(x, y, peak)] of its kept peaks
    for k in np.flatnonzero(np.asarray(always, bool) & ins & (fid > 0)):
        kept_in.setdefault(fid[k], []).append((xi[k], yi[k], peak[k]))
    sx, sy, _ = _star_pixels(frame, stars)
    for x_, y_ in zip(np.round(sx).astype(int), np.round(sy).astype(int)):
        if fp[y_, x_] > 0:
            kept_in.setdefault(fp[y_, x_], []).append((x_, y_, np.inf))
    keep = np.zeros(n, bool)
    cand = np.flatnonzero(ins & np.asarray(candidates, bool))
    for k in cand[np.argsort(-np.nan_to_num(peak[cand], nan=-np.inf), kind='stable')]:
        f_ = fid[k]
        if f_ == 0:                                                # below the footprint threshold: nothing to be culled into
            keep[k] = True; continue
        brighter = [(x_, y_) for x_, y_, pk in kept_in.get(f_, []) if pk > peak[k]]
        if brighter:
            sl = boxes[f_ - 1]
            region, _ = nd_label((sm[sl] > max(peak[k] - nsigma * sig[k], SEG_THRESH_SIGMA * rms)) & (fp[sl] == f_))
            mine = region[yi[k] - sl[0].start, xi[k] - sl[1].start]
            if mine > 0 and any(region[y_ - sl[0].start, x_ - sl[1].start] == mine for x_, y_ in brighter):
                continue
        keep[k] = True
        kept_in.setdefault(f_, []).append((xi[k], yi[k], peak[k]))
    return keep


def segment(frame: KronFrame, seeds: np.ndarray, stars: Optional[pd.DataFrame] = None,
            sm: Optional[np.ndarray] = None, rms: Optional[float] = None) -> np.ndarray:
    """The segmentation, set on the frame (`frame.segmap`, `frame.culled`). A compact marker watershed
    (SEG_COMPACTNESS) of the segmentation image over its pixels above SEG_THRESH_SIGMA rms, with markers at the `seeds`
    (label k + 1) and at each bright star's core (label n + 1 + its rank, brightest first): the masked blob inside the
    star's mask circle that comes within STAR_CORE_TOUCH_PX of its position, never pixels a brighter star took; without
    one, the unmasked pixels within STAR_CORE_TOUCH_PX. A position that is not a seed and lies in a basin is absorbed
    (`culled`: no Kron). Above-threshold positions left in no basin get their own in a second watershed of the
    unclaimed pixels. Returns `culled`."""
    if sm is None:
        sm, rms = segmentation_image(frame)
    n = len(frame.x); ins = frame.inside; seeds = np.asarray(seeds, bool) & ins
    xi, yi = _pixel(frame)
    above = (sm > SEG_THRESH_SIGMA * rms) & ~frame.bad
    markers = np.zeros(sm.shape, np.int32)
    k = np.flatnonzero(seeds)
    markers[yi[k[::-1]], xi[k[::-1]]] = k[::-1] + 1                # the first seed wins a shared pixel
    claimed = np.zeros(sm.shape, bool)
    sx, sy, sr = _star_pixels(frame, stars)
    for rank, (x, y, R) in enumerate(zip(sx, sy, sr)):
        x0, x1 = int(np.floor(x - R)), int(np.ceil(x + R)) + 1
        y0, y1 = int(np.floor(y - R)), int(np.ceil(y + R)) + 1
        sl = (slice(max(y0, 0), min(y1, sm.shape[0])), slice(max(x0, 0), min(x1, sm.shape[1])))
        yy, xx = np.ogrid[sl[0].start:sl[0].stop, sl[1].start:sl[1].stop]
        r2 = (xx - x) ** 2 + (yy - y) ** 2
        disc, near = r2 <= R * R, r2 <= STAR_CORE_TOUCH_PX ** 2
        blob, _ = nd_label(frame.bad[sl] & disc)
        ids = np.unique(blob[near & (blob > 0)])
        core = np.isin(blob, ids[ids > 0]) & ~claimed[sl]
        if not core.any():
            core = near & disc & ~frame.bad[sl] & ~claimed[sl]
        if core.any():
            markers[sl][core] = n + 1 + rank; above[sl][core] = True; claimed[sl][core] = True
    above[yi[k], xi[k]] = True
    seg = watershed(-sm, markers, mask=above, compactness=SEG_COMPACTNESS * rms).astype(np.int32)
    at = np.zeros(n, np.int64); at[ins] = seg[yi[ins], xi[ins]]
    culled = ins & ~seeds & (at > 0)
    second = ins & ~seeds & (at == 0) & above[yi.clip(0, sm.shape[0] - 1), xi.clip(0, sm.shape[1] - 1)]
    if second.any():
        k2 = np.flatnonzero(second); m2 = np.zeros(sm.shape, np.int32); m2[yi[k2[::-1]], xi[k2[::-1]]] = k2[::-1] + 1
        free = seg == 0
        seg = np.where(free, watershed(-sm, m2, mask=above & free, compactness=SEG_COMPACTNESS * rms).astype(np.int32), seg)
    frame.segmap, frame.culled = seg, culled
    return culled


def _cutout(frame: KronFrame, k: int, half: int):
    """Arrays around source k with the source's own pixel offsets; other sources' basins count as masked.

    psphot instead subtracts the other sources' fitted models and adds the target back (psphotKronIterate_Threaded:
    pmSourceAdd / pmSourceSub); masking by segment is our stand-in.
    """
    xc, yc = frame.x[k], frame.y[k]
    x0, y0 = int(round(xc)), int(round(yc))
    sl = (slice(y0 - half, y0 + half + 1), slice(x0 - half, x0 + half + 1))
    seg = frame.segmap[sl]
    masked = frame.bad[sl] | ((seg != 0) & (seg != k + 1))
    yy, xx = np.mgrid[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1]
    return frame.sub[sl], frame.smooth[sl], frame.var[sl], masked, xx - xc, yy - yc


def sky_radius(frame: KronFrame, k: int, r_max: float) -> float:
    """psphot's `skyRadius` (IPP:psphot/src/psphotRadialProfileWings.c), px: log-spaced annuli from 4 sigma_PSF outward,
    robust median per annulus; stop where the profile slope flattens below the sky model's sigma (interpolating to
    zero flux: lastRadius + lastFlux / SKY_SLOPE_MIN), reaches the sky within NSIGMA, or rises."""
    r_min = MIN_WINDOW_SIGMA * frame.sigma_psf
    if r_min >= r_max:
        return r_max
    half = int(np.ceil(r_max)) + 1
    sub, _, var, masked, dx, dy = _cutout(frame, k, half)
    r = np.hypot(dx, dy)
    alpha = (r_max / r_min) ** (1.0 / SKY_NSTEP) - 1.0
    min_dr = SKY_MIN_DR_ARCSEC / frame.image.pixel_scale
    last_med = last_rmean = np.nan
    r_in = r_min
    while r_in < r_max:
        dr = max(r_in * alpha, min_dr)
        r_out = r_in + dr
        r_mean = (2.0 / 3.0) * (r_out ** 3 - r_in ** 3) / (r_out ** 2 - r_in ** 2)     # flux-weighted mean radius of the annulus
        ann = (r >= r_in) & (r < r_out) & ~masked
        if ann.sum() >= 4:
            med = float(np.median(sub[ann]))
            err = float(np.sqrt(np.nanmean(var[ann]) / ann.sum()))
            if np.isfinite(last_med):
                slope = (med - last_med) / (r_mean - last_rmean)
                if abs(slope) < frame.sky_slope_min:
                    return float(min(max(last_rmean + last_med / frame.sky_slope_min, r_min), r_max))
                if med > last_med:
                    return float(min(r_out, r_max))
            if med - SKY_NSIGMA * err <= 0.0:
                return float(min(r_out, r_max))
            last_med, last_rmean = med, r_mean
        r_in = r_out
    return float(r_max)


def plain_moment(frame: KronFrame, k: int, window: float) -> float:
    """Ordinary first radial moment sum f r / sum f inside `window` on the unsmoothed image (Magnier et al. 2020 eq. 18;
    psphot's source-statistics moment, used for the floor). NaN if the flux is not positive."""
    half = int(np.ceil(window)) + 1
    sub, _, _, masked, dx, dy = _cutout(frame, k, half)
    r = np.hypot(dx, dy)
    ok = (r <= window) & ~masked
    den = sub[ok].sum()
    return float((sub[ok] * r[ok]).sum() / den) if den > 0 else np.nan


def kron_radius(frame: KronFrame, k: int, window: float):
    """psphotKronRadiusMeasure: symmetrised first radial moment inside `window` on the smoothed image.

    Each pixel is paired with its mirror through the centre (both must be unmasked); the pair contributes
    sign(f1) sqrt(|f1 f2|) r to the numerator and (f1 + f2)/2 to the denominator. Returns (R1 px, peak S/N);
    R1 is NaN when either sum is not positive, which psphot treats as no measurement.
    """
    half = int(np.ceil(window)) + 1
    _, sm, _, masked, dx, dy = _cutout(frame, k, half)
    r = np.hypot(dx, dy)
    xc_i, yc_i = frame.x[k] - (int(round(frame.x[k])) - half), frame.y[k] - (int(round(frame.y[k])) - half)
    rows, cols = np.indices(sm.shape)
    mr, mc = (yc_i - (rows - yc_i)).astype(int), (xc_i - (cols - xc_i)).astype(int)      # mirror pixel, as psphot indexes it
    ok = (r <= window) & ~masked & (mr >= 0) & (mr < sm.shape[0]) & (mc >= 0) & (mc < sm.shape[1])
    mr, mc = np.clip(mr, 0, sm.shape[0] - 1), np.clip(mc, 0, sm.shape[1] - 1)
    ok &= ~masked[mr, mc]
    f1, f2 = sm[ok], sm[mr[ok], mc[ok]]
    num = np.sum(np.sign(f1) * np.sqrt(np.abs(f1 * f2)) * r[ok])
    den = np.sum(0.5 * (f1 + f2))
    peak_snr = float(sm[int(round(yc_i)), int(round(xc_i))] / frame.sigma_smooth)
    if not (num > 0 and den > 0):
        return np.nan, peak_snr
    return float(num / den), peak_snr


def aperture_sum(frame: KronFrame, k: int, radius: float):
    """psphotKronFluxMeasure: whole-pixel sum (pixel centre inside `radius`, px) on the unsmoothed image, no sub-pixel
    sampling and no aperture correction; error sqrt(sum variance). Returns (flux, fluxerr, masked_frac)."""
    half = int(np.ceil(radius)) + 1
    sub, _, var, masked, dx, dy = _cutout(frame, k, half)
    inside = np.hypot(dx, dy) < radius
    use = inside & ~masked
    return float(sub[use].sum()), float(np.sqrt(np.nansum(var[use]))), float(1.0 - use.sum() / max(inside.sum(), 1))


def moment_floor(frame: KronFrame, snr: np.ndarray, blended: Optional[np.ndarray] = None) -> float:
    """psphot's MOMENTS_MIN_KRON (pmSourceMinKronRadius, called from psphotSourceStats.c): the median plain first moment,
    inside the 4 sigma_PSF window, of every non-blended source with S/N >= FLOOR_SNR. Sets and returns frame.r_min (px)."""
    w = MIN_WINDOW_SIGMA * frame.sigma_psf
    sel = frame.inside & (np.asarray(snr, float) >= FLOOR_SNR)
    if blended is not None:
        sel &= ~np.asarray(blended, bool)
    r1 = np.array([plain_moment(frame, k, w) for k in np.flatnonzero(sel)])
    if not np.isfinite(r1).any():
        raise ValueError(f'no Kron radius floor: none of the {int(sel.sum())} non-blended sources with S/N >= {FLOOR_SNR:g} on this image has a first moment')
    frame.r_min = float(np.nanmedian(r1))
    return frame.r_min


def measure(frame: KronFrame, k: int) -> dict:
    """psphotKronIterate_Threaded for one source: the two-pass window, radius, floor, cap and flux."""
    im = frame.image
    r_max = MAX_RADIUS_ARCSEC / im.pixel_scale
    w_min = MIN_WINDOW_SIGMA * frame.sigma_psf
    out = dict(sky_radius=np.nan, window=np.nan, r1=np.nan, r_ap=np.nan, flux=np.nan, fluxerr=np.nan, masked_frac=np.nan, peak_snr=np.nan, flag=0)
    if not frame.inside[k]:
        return out
    out['sky_radius'] = sky_radius(frame, k, r_max)
    window = min(max(out['sky_radius'], w_min), r_max)       # pass 1: skyRadius, never below PSF_MOMENTS_RADIUS
    r1 = flux = np.nan
    for it in range(KRON_ITERATIONS):
        if it > 0:
            # pass 2: min(6 Mrf, Rmax) with Rmax = sqrt(KronFlux) / sqrt(pi * KRON_SB_MIN_FACTOR * SKY_STDEV), the factor per `sb_min_factor`
            window = KRON_WINDOW_FACTOR * r1
            if flux > 0:
                window = min(window, np.sqrt(flux) / np.sqrt(np.pi * sb_min_factor(im.pixel_scale) * frame.sigma_sky))
            window = min(max(window, w_min), r_max)
        r1_try, peak_snr = kron_radius(frame, k, window)
        out['peak_snr'] = peak_snr
        if not np.isfinite(r1_try):
            out['flag'] |= FLAG_NO_RADIUS          # psphot: Mrf = NaN, no Kron for this source
            out['window'] = window
            return out
        r1 = max(r1_try, frame.r_min)              # Mrf = MAX(minKronRadius, MrfTry)
        if r1 > r1_try:
            out['flag'] |= FLAG_AT_FLOOR
        if peak_snr < FAINT_PEAK_SNR and r1 > window:   # "saturate the 1st radial moment" for faint peaks
            r1 = window
            out['flag'] |= FLAG_FAINT_CAP
        r_ap = KRON_FACTOR * r1
        if r_ap > r_max:
            r_ap = r_max
            out['flag'] |= FLAG_TRUNCATED
        flux, fluxerr, masked_frac = aperture_sum(frame, k, r_ap)
    out.update(window=window, r1=r1, r_ap=r_ap, flux=flux, fluxerr=fluxerr, masked_frac=masked_frac)
    if not flux > 0:
        out['flag'] |= FLAG_NEGATIVE
    return out


# ----------------------------------------------------------------------------------------------- compiled loop
# `measure` for every source at once, compiled with numba: the same arithmetic as the per-source functions above
# (which stay as the readable reference and are what the tests compare against), with explicit pixel loops instead
# of array cutouts. Python spends ~0.3 ms per source on the cutouts and reductions; compiled it is ~10 us.

@njit(cache=True)
def _masked(bad, seg, y, x, k):
    s = seg[y, x]
    return bad[y, x] or (s != 0 and s != k + 1)


@njit(cache=True)
def _sky_radius_px(sub, var, bad, seg, k, xc, yc, r_min, r_max, nstep, min_dr, slope_min, nsigma, buf):
    """`sky_radius` for source k, px."""
    if r_min >= r_max:
        return r_max
    half = int(np.ceil(r_max)) + 1
    x0, y0 = int(round(xc)), int(round(yc))
    alpha = (r_max / r_min) ** (1.0 / nstep) - 1.0
    last_med = np.nan; last_rmean = np.nan
    r_in = r_min
    while r_in < r_max:
        dr = max(r_in * alpha, min_dr); r_out = r_in + dr
        r_mean = (2.0 / 3.0) * (r_out ** 3 - r_in ** 3) / (r_out ** 2 - r_in ** 2)
        n = 0; vsum = 0.0
        for yy in range(y0 - half, y0 + half + 1):
            for xx in range(x0 - half, x0 + half + 1):
                r = np.hypot(xx - xc, yy - yc)
                if r >= r_in and r < r_out and not _masked(bad, seg, yy, xx, k):
                    buf[n] = sub[yy, xx]; vsum += var[yy, xx]; n += 1
        if n >= 4:
            med = np.median(buf[:n])
            err = np.sqrt((vsum / n) / n)
            if np.isfinite(last_med):
                slope = (med - last_med) / (r_mean - last_rmean)
                if abs(slope) < slope_min:
                    return min(max(last_rmean + last_med / slope_min, r_min), r_max)
                if med > last_med:
                    return min(r_out, r_max)
            if med - nsigma * err <= 0.0:
                return min(r_out, r_max)
            last_med = med; last_rmean = r_mean
        r_in = r_out
    return r_max


@njit(cache=True)
def _kron_radius_px(sm, bad, seg, k, xc, yc, window, sigma_smooth):
    """`kron_radius` for source k: (R1 px, peak S/N)."""
    half = int(np.ceil(window)) + 1
    x0, y0 = int(round(xc)), int(round(yc))
    xc_i, yc_i = xc - (x0 - half), yc - (y0 - half)
    n = 2 * half + 1
    num = 0.0; den = 0.0
    for row in range(n):
        for col in range(n):
            yy, xx = y0 - half + row, x0 - half + col
            r = np.hypot(xx - xc, yy - yc)
            if r > window or _masked(bad, seg, yy, xx, k):
                continue
            mr = int(yc_i - (row - yc_i)); mc = int(xc_i - (col - xc_i))          # mirror pixel, as psphot indexes it
            if mr < 0 or mr >= n or mc < 0 or mc >= n or _masked(bad, seg, y0 - half + mr, x0 - half + mc, k):
                continue
            f1 = sm[yy, xx]; f2 = sm[y0 - half + mr, x0 - half + mc]
            num += np.sign(f1) * np.sqrt(abs(f1 * f2)) * r
            den += 0.5 * (f1 + f2)
    peak = sm[y0 - half + int(round(yc_i)), x0 - half + int(round(xc_i))] / sigma_smooth
    if not (num > 0 and den > 0):
        return np.nan, peak
    return num / den, peak


@njit(cache=True)
def _aperture_sum_px(sub, var, bad, seg, k, xc, yc, radius):
    """`aperture_sum` for source k: (flux, fluxerr, masked_frac)."""
    half = int(np.ceil(radius)) + 1
    x0, y0 = int(round(xc)), int(round(yc))
    flux = 0.0; v = 0.0; n_in = 0; n_use = 0
    for yy in range(y0 - half, y0 + half + 1):
        for xx in range(x0 - half, x0 + half + 1):
            if np.hypot(xx - xc, yy - yc) < radius:
                n_in += 1
                if not _masked(bad, seg, yy, xx, k):
                    n_use += 1; flux += sub[yy, xx]
                    if not np.isnan(var[yy, xx]):
                        v += var[yy, xx]
    return flux, np.sqrt(v), 1.0 - n_use / max(n_in, 1)


@njit(cache=True)
def _measure_all(sub, sm, var, bad, seg, x, y, inside, idx, r_min_floor, sigma_psf, sigma_sky, sigma_smooth, slope_min, pixel_scale,
                 max_radius_arcsec, min_window_sigma, kron_factor, window_factor, sb_min_factor, faint_peak_snr, sky_nstep, sky_min_dr_arcsec, sky_nsigma):
    """`measure` for the sources `idx`: (sky_radius, window, r1, r_ap [px], flux, fluxerr, masked_frac, peak_snr, flag), an array each."""
    n = len(idx)
    sky_radius = np.full(n, np.nan); windows = np.full(n, np.nan); r1s = np.full(n, np.nan); r_aps = np.full(n, np.nan)
    fluxes = np.full(n, np.nan); fluxerrs = np.full(n, np.nan); masked_fracs = np.full(n, np.nan); peak_snrs = np.full(n, np.nan)
    flags = np.zeros(n, np.int64)
    r_max = max_radius_arcsec / pixel_scale
    w_min = min_window_sigma * sigma_psf
    min_dr = sky_min_dr_arcsec / pixel_scale
    buf = np.empty((2 * (int(np.ceil(r_max)) + 1) + 1) ** 2)
    for j in range(n):
        k = idx[j]
        if not inside[k]:
            continue
        xc, yc = x[k], y[k]
        skyr = _sky_radius_px(sub, var, bad, seg, k, xc, yc, w_min, r_max, sky_nstep, min_dr, slope_min, sky_nsigma, buf)
        window = min(max(skyr, w_min), r_max)                      # pass 1: skyRadius, never below PSF_MOMENTS_RADIUS
        r1 = np.nan; r_ap = np.nan; flux = np.nan; fluxerr = np.nan; mfrac = np.nan; peak = np.nan; flag = 0
        for it in range(KRON_ITERATIONS):
            if it > 0:                                             # pass 2: min(6 Mrf, Rmax)
                window = window_factor * r1
                if flux > 0:
                    window = min(window, np.sqrt(flux) / np.sqrt(np.pi * sb_min_factor * sigma_sky))
                window = min(max(window, w_min), r_max)
            r1_try, peak = _kron_radius_px(sm, bad, seg, k, xc, yc, window, sigma_smooth)
            if not np.isfinite(r1_try):                            # no Kron for this source: only the window and the peak stand
                flag |= FLAG_NO_RADIUS
                r1 = np.nan; r_ap = np.nan; flux = np.nan; fluxerr = np.nan; mfrac = np.nan
                break
            r1 = max(r1_try, r_min_floor)
            if r1 > r1_try:
                flag |= FLAG_AT_FLOOR
            if peak < faint_peak_snr and r1 > window:
                r1 = window; flag |= FLAG_FAINT_CAP
            r_ap = kron_factor * r1
            if r_ap > r_max:
                r_ap = r_max; flag |= FLAG_TRUNCATED
            flux, fluxerr, mfrac = _aperture_sum_px(sub, var, bad, seg, k, xc, yc, r_ap)
        if not flag & FLAG_NO_RADIUS and not flux > 0:
            flag |= FLAG_NEGATIVE
        sky_radius[j] = skyr; windows[j] = window; r1s[j] = r1; r_aps[j] = r_ap
        fluxes[j] = flux; fluxerrs[j] = fluxerr; masked_fracs[j] = mfrac; peak_snrs[j] = peak; flags[j] = flag
    return sky_radius, windows, r1s, r_aps, fluxes, fluxerrs, masked_fracs, peak_snrs, flags


MEASURE_COLS = ('sky_radius', 'window', 'r1', 'r_ap', 'flux', 'fluxerr', 'masked_frac', 'peak_snr', 'flag')   # what `_measure_all` returns, in order


def measure_all(frame: KronFrame, idx: np.ndarray) -> pd.DataFrame:
    """`measure` for the sources `idx` through the compiled loop; the same columns, radii in px."""
    f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    arrays = _measure_all(f64(frame.sub), f64(frame.smooth), f64(frame.var), frame.bad, frame.segmap, f64(frame.x), f64(frame.y), frame.inside,
                          np.asarray(idx, np.int64), frame.r_min, frame.sigma_psf, frame.sigma_sky, frame.sigma_smooth, frame.sky_slope_min,
                          frame.image.pixel_scale, MAX_RADIUS_ARCSEC, MIN_WINDOW_SIGMA, KRON_FACTOR, KRON_WINDOW_FACTOR, sb_min_factor(frame.image.pixel_scale),
                          FAINT_PEAK_SNR, SKY_NSTEP, SKY_MIN_DR_ARCSEC, SKY_NSIGMA)
    return pd.DataFrame(dict(zip(MEASURE_COLS, arrays)), index=idx)


def kron_photometry(frame: KronFrame, which: Optional[np.ndarray] = None) -> pd.DataFrame:
    """`measure` for every source (or those in the boolean `which`) not culled by the segmentation, through the
    compiled loop (`measure_all`), with magnitudes. Radii and windows in arcsec. A source owns the basin at its
    position: its own seed's, or, where it shares one (a seed hidden under another at the same pixel, a star's core),
    that basin, measured in turn with each owner's neighbours masked. `flag` carries `measure`'s bits and, for every
    source, what it is on this image (FLAG_NOT_ATTEMPTED ... FLAG_OFF_IMAGE)."""
    if not np.isfinite(frame.r_min):
        raise ValueError('call moment_floor(frame, snr) first')
    n = len(frame.x)
    asked = np.ones(n, bool) if which is None else np.asarray(which, bool)
    culled = frame.culled if frame.culled is not None else np.zeros(n, bool)
    want = asked & ~culled
    idx = np.flatnonzero(want)
    xi, yi = _pixel(frame)
    at = np.zeros(len(idx), np.int64); ok = frame.inside[idx]; at[ok] = frame.segmap[yi[idx[ok]], xi[idx[ok]]]
    own = pd.DataFrame({'k': idx, 'L': at})
    own['round'] = np.where(own.L.values > 0, own.groupby('L').cumcount().values, 0)
    if (own['round'] == 0).all() and (own.L.values[own.L.values > 0] == own.k.values[own.L.values > 0] + 1).all():
        res = measure_all(frame, idx)                              # every source owns its own seed's basin
    else:
        base = (n + 1 + np.arange(frame.segmap.max() + 1)).astype(np.int32)   # every label someone else's ...
        base[0] = 0
        parts = []
        for _, g in own.groupby('round'):
            lut = base.copy(); mine = g[g.L > 0]
            lut[mine.L.values] = (mine.k.values + 1).astype(np.int32)       # ... except the basins this round's sources own
            parts.append(measure_all(_with_segmap(frame, lut[frame.segmap]), g.k.values))
        res = pd.concat(parts)
    out = res.reindex(np.arange(n))
    label = np.zeros(n, np.int64); label[frame.inside] = frame.segmap[yi[frame.inside], xi[frame.inside]]   # the basin at each position
    measured = want & frame.inside
    owners = np.bincount(label[measured & (label > 0)], minlength=int(label.max()) + 1)
    flag = out['flag'].fillna(0).astype(int).values
    flag[~asked] |= FLAG_NOT_ATTEMPTED
    flag[culled] |= FLAG_ABSORBED
    flag[label > n] |= FLAG_STAR_BASIN
    flag[measured & (label > 0) & ((label != np.arange(n) + 1) | (owners[label] > 1))] |= FLAG_SHARED_BASIN
    flag[measured & (label == 0)] |= FLAG_NO_BASIN
    flag[~frame.inside] |= FLAG_OFF_IMAGE
    out['flag'] = flag
    for c in ('sky_radius', 'window', 'r1', 'r_ap'):
        out[c] *= frame.image.pixel_scale
    mag, magerr = img_flux_to_ab_mag(out['flux'].values, frame.image.zero_point, fluxerr=out['fluxerr'].values)
    out['mag'] = np.where(out['flux'].values > 0, mag, np.nan)
    out['magerr'] = np.where(out['flux'].values > 0, magerr, np.nan)
    out['culled'] = culled
    return out


def _with_segmap(frame: KronFrame, segmap: np.ndarray) -> KronFrame:
    from dataclasses import replace
    return replace(frame, segmap=np.ascontiguousarray(segmap))
