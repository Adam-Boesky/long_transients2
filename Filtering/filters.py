"""The filter's rules: `Cuts`, the constants, every check a band or an object goes through, and the checks grouped into
the filters `Filtering.filter_field.filter_prepared` applies (`quality_filters`, `confident_filters`, ...).
"""
import warnings
from dataclasses import dataclass, replace
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

from Extracting.ps1_stack import (BANDS, BAD_STACK, DEFECT, ON_BURNTOOL, ON_SPIKE, ON_STARCORE, PEAK_ON_SPIKE, SATSTAR,
    SATSTAR_PROFILE, SUSPECT_STACK)
from Extracting import ps1_stack, ps1_skycells
from Extracting.bright_stars import bright_star_masked
from Extracting.utils import attach_columns

CATALOG = {0: 'in_both', 1: 'in_ztf', 2: 'in_pstarr'}
NOT_COMPARABLE = 'not comparable'   # catalog -1
REASONS = ('fewer than two measured bands', 'no comparable band', 'one comparable band', 'one two-sided band', 'mixed one-sided kinds')   # why an object is not comparable
SNR_MIN = 5.0                   # a side is detected (D) at this S/N, else sub-threshold (L)
SIGMA_BOUNDARY = 3.0            # |sigma| a band must exceed to count as changed

# morphology
PSF_KRON_CUT = 0.05             # point/extended cut on PSF - Kron (Chambers et al. 2016)
PSF_KRON_NSIGMA = 5.0           # extended: the combined excess over the cut exceeds this many sigma
PSF_KRON_VOTE_NSIGMA = 3.0      # ... and each survey's own excess exceeds this
PSF_KRON_MAG_MAX = 21.0         # a band fainter than this in PSF counts as point-like (the cut is unreliable there)
MORPHOLOGIES = ('point', 'extended')   # each has its own dmag envelopes
BRIGHT_MAG_MIN = 15.0           # a band measured brighter than this is not compared (saturation); the envelopes start here

# limits and errors
LIMIT_COMPLETENESS = 0.75       # a survey's limit is the magnitude at which it recovers this fraction of point sources
REC_LIMIT_COL = f'rec{round(100 * LIMIT_COMPLETENESS)}_limit'   # suffix of the limit columns: {b}_ztf_rec75_limit
ERR_FLOOR_MAG = 0.01            # calibration floor per survey, added in quadrature
MAG_SNR = 2.5 / np.log(10)      # S/N of a magnitude with error e is MAG_SNR / e


@dataclass(frozen=True)
class Cuts:
    """Every threshold that is one step of the filter. The defaults are the full pipeline; None (or False) turns a
    step off. The constants above are definitions the whole pipeline shares, and are not varied."""
    bright_star_mask: bool = True             # a ZTF side inside a bright star's mask circle or spike strips is X
    ztf_chi_max: Optional[float] = 6.0        # a ZTF detection with DAOPhot chi above this is X
    ps1_chisq_max: Optional[float] = 36.0     # a PS1 band with PSF-fit reduced chi^2 above this is X (ztf_chi_max squared)
    chi_point_only: bool = True               # ... both for point sources only
    nan_radius_px: Optional[int] = 5          # a ZTF measurement or limit this close (px) to a masked pixel is X
    kron_masked_max: Optional[float] = 0.10   # an extended object's ZTF band whose Kron aperture is more than this fraction masked is X
    ps1_psf_qf_min: Optional[float] = 0.85    # a PS1 band with psfQfPerfect at or below this is X (Magnier et al. 2020)
    ps1_require_primary: bool = True          # a PS1 band needs a primary-skycell row and, if detected, a primary-stack measurement
    sharp_max: Optional[float] = 0.5          # a ZTF detection at S/N >= SNR_MIN with DAOPhot |sharp| above this is X
    sharp_point_only: bool = True             # ... point sources only
    in_ztf_chi_max: Optional[float] = 2.5     # an in_ztf point source's ZTF band with chi above this is dropped
    ps1_sky_max: Optional[float] = 1e-7       # a PS1 band with residual sky above this (Jy/arcsec^2) is X
    ps1_min_nframes: Optional[int] = 4        # a PS1 band from a stack of fewer input frames is X
    in_ztf_basin_px_max: Optional[float] = 150 # an extended in_ztf object with a larger ZTF segmentation basin (px) in some band is dropped
    ps1_min_stack_detections: Optional[int] = 2          # an in_pstarr object PS1 detected in fewer stacks is dropped
    ps1_min_stack_detections_no_ztf: Optional[int] = 2   # ... the same without a ZTF match (4 until 2026-12-16)
    ztf_resolved: bool = True                 # an in_pstarr band ZTF would have merged into a brighter neighbour is dropped (`annotate_blends`)
    gaia_nsigma: Optional[float] = 5.0        # an object with a Gaia proper motion or parallax this significant is dropped (a Galactic star)
    quaia_pm_g0: Optional[float] = 18.25      # ... a proper motion only above 10^(0.4 (G - this)) mas/yr (Storey-Fisher et al. 2024); None: significance alone
    snr_keep: Optional[float] = None          # optional last step: every measured side of a candidate's band at this S/N (off: the site filters on S/N)
    envelope_clip_mad: Optional[float] = 5.0  # the envelope sample is clipped at this many MAD-sigma of its rolling median
    ztf_forced: bool = True                   # forced ZTF photometry of the in_pstarr candidates, then re-judged (`rejudge_forced`)

    def replace(self, **changes) -> 'Cuts':
        return replace(self, **changes)


NO_CUTS = Cuts(bright_star_mask=False, ztf_chi_max=None, ps1_chisq_max=None, kron_masked_max=None, ps1_require_primary=False, sharp_max=None, sharp_point_only=False, in_ztf_chi_max=None, ps1_sky_max=None, ps1_min_nframes=None, ztf_resolved=False, nan_radius_px=None, ps1_psf_qf_min=None,
               ps1_min_stack_detections=None, ps1_min_stack_detections_no_ztf=None, gaia_nsigma=None, quaia_pm_g0=None,
               in_ztf_basin_px_max=None, snr_keep=None, envelope_clip_mad=None, ztf_forced=False)


# ----------------------------------------------------------------------------------------------- PS1 flags

# per-band PS1 flags that make the band unusable: (label, column, bit)
PS1_BAND_FLAGS = [
    ('PS1: not DEFECT', 'infoFlag', DEFECT),
    ('PS1: not PEAK_ON_SPIKE', 'infoFlag', PEAK_ON_SPIKE),
    ('PS1: not ON_SPIKE', 'infoFlag2', ON_SPIKE),
    ('PS1: not ON_STARCORE', 'infoFlag2', ON_STARCORE),
    ('PS1: not ON_BURNTOOL', 'infoFlag2', ON_BURNTOOL),
    ('PS1: not SATSTAR', 'infoFlag', SATSTAR),
    ('PS1: not SATSTAR_PROFILE', 'infoFlag2', SATSTAR_PROFILE),
]
# qualityFlag bits of a band's PS1 entry that make its detection unusable: (label, bit)
PS1_ENTRY_FLAGS = [('PS1: not BAD_STACK', BAD_STACK),           # <= 1 good or suspect stack measurement
                   ('PS1: not SUSPECT_STACK', SUSPECT_STACK)]   # <= 1 good one


# ----------------------------------------------------------------------------------------------- helpers and limits

def floor_err(err_mag: np.ndarray) -> np.ndarray:
    """A magnitude error with ERR_FLOOR_MAG added in quadrature."""
    return np.hypot(err_mag, ERR_FLOOR_MAG)


def floor_flux_err(flux: np.ndarray, flux_err: np.ndarray) -> np.ndarray:
    """A flux error with the same floor, as a fraction of the flux, added in quadrature."""
    return np.hypot(flux_err, ERR_FLOOR_MAG / 1.0857 * np.abs(flux))


def floor_snr(snr: np.ndarray) -> np.ndarray:
    """S/N once the floor is in the error: 1 / sqrt(1/snr^2 + floor_frac^2), capped near 1.0857 / ERR_FLOOR_MAG."""
    return snr / np.sqrt(1.0 + (snr * ERR_FLOOR_MAG / 1.0857) ** 2)


def limit_col(survey: str, b: str) -> str:
    """The column holding a survey's LIMIT_COMPLETENESS recovery limit in band b: `{b}_{survey}_rec75_limit` at 0.75."""
    return f'{b}_{survey}_{REC_LIMIT_COL}'


def ztf_recovery_mag(m5: np.ndarray, gpctsig: np.ndarray, medpunc: np.ndarray, completeness: float = LIMIT_COMPLETENESS,
                     snr_min: float = SNR_MIN) -> np.ndarray:
    """Magnitude at which a ZTF reference image recovers `completeness` of point sources at S/N >= `snr_min`, from its
    5-sigma depth `m5` and its real over modelled pixel noise, `gpctsig` / `medpunc`. NaN where not reached. Derived
    in Notebooks/recovery_completeness.ipynb."""
    m5, gpctsig, medpunc = (np.asarray(v, float) for v in (m5, gpctsig, medpunc))
    with np.errstate(divide='ignore', invalid='ignore'):
        noise_ratio = gpctsig / medpunc
        depth = m5 + 2.5 * np.log10(5.0 / snr_min)
        return depth - 2.5 * np.log10(1 + norm.ppf(completeness) * noise_ratio / snr_min)


# ----------------------------------------------------------------------------------------------- morphology

def _psf_kron_excess(src: pd.DataFrame, b: str, side: str) -> Tuple[np.ndarray, np.ndarray]:
    """(PSF - Kron - PSF_KRON_CUT, its variance) of band b on one side. The excess is NaN without both magnitudes, and
    at most 0 where the PSF magnitude is fainter than PSF_KRON_MAG_MAX."""
    psf = src[f'{b}_{side}_psf'].values
    excess = psf - src[f'{b}_{side}_kron'].values - PSF_KRON_CUT
    excess = np.where(psf > PSF_KRON_MAG_MAX, np.minimum(excess, 0.0), excess)
    var = src[f'{b}_{side}_psf_err'].values ** 2 + src[f'{b}_{side}_kron_err'].values ** 2
    return np.where(var > 0, excess, np.nan), var


def survey_extendedness(src: pd.DataFrame, b: str, side: str) -> np.ndarray:
    """The PSF - Kron excess of band b over its error, on one side alone; -inf without both magnitudes."""
    excess, var = _psf_kron_excess(src, b, side)
    return np.where(np.isfinite(excess), excess / np.sqrt(np.where(var > 0, var, 1.0)), -np.inf)


def extendedness(src: pd.DataFrame, b: str) -> np.ndarray:
    """The PSF - Kron excess of band b over its error, the two surveys combined by inverse variance; -inf where
    neither has both magnitudes."""
    weighted_sum = np.zeros(len(src)); weight_sum = np.zeros(len(src))
    for side in ('ps1', 'ztf'):
        excess, var = _psf_kron_excess(src, b, side)
        ok = np.isfinite(excess)
        weighted_sum[ok] += excess[ok] / var[ok]; weight_sum[ok] += 1.0 / var[ok]
    return np.where(weight_sum > 0, weighted_sum / np.sqrt(np.where(weight_sum > 0, weight_sum, 1.0)), -np.inf)


def _over_in_two_bands(stat: np.ndarray, nsigma: float) -> np.ndarray:
    """Per object, `stat` (bands x objects; -inf unmeasured) exceeds `nsigma` in >= 2 measured bands, or in the one
    band if only one is measured."""
    n_over, n_measured = (stat > nsigma).sum(axis=0), np.isfinite(stat).sum(axis=0)
    return (n_measured > 0) & (n_over >= np.minimum(2, n_measured))


def morphology(src: pd.DataFrame) -> np.ndarray:
    """'point' or 'extended' per object, from `point_source`."""
    return np.where(src.point_source.values, MORPHOLOGIES[0], MORPHOLOGIES[1])


def ztf_own_peak(src: pd.DataFrame) -> np.ndarray:
    """The ZTF object is its own peak, not one on a brighter object's light (`ztf_own_peak`, from the builder). True
    where there is no ZTF object."""
    return src.ztf_own_peak.values.astype(bool)


def ztf_basin_px(src: pd.DataFrame) -> np.ndarray:
    """The object's largest ZTF segmentation basin over its bands, in pixels (`{b}_ztf_basin_px`); NaN with none."""
    basins = np.column_stack([src[f'{b}_ztf_basin_px'].values.astype(float) for b in BANDS])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmax(basins, axis=1)


def point_source(src: pd.DataFrame) -> np.ndarray:
    """One morphology per object. Extended: `extendedness` > PSF_KRON_NSIGMA in >= 2 measured bands, and each survey
    with both magnitudes agrees on its own (`survey_extendedness` > PSF_KRON_VOTE_NSIGMA). Otherwise a point source."""
    extended = _over_in_two_bands(np.array([extendedness(src, b) for b in BANDS]), PSF_KRON_NSIGMA)
    for side in ('ps1', 'ztf'):
        vote = np.array([survey_extendedness(src, b, side) for b in BANDS])
        extended &= ~np.isfinite(vote).any(axis=0) | _over_in_two_bands(vote, PSF_KRON_VOTE_NSIGMA)
    return ~extended


def annotate_morphology(src: pd.DataFrame, point: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Adds `point_source` (`point_source`) and `{b}_extendedness`. With `point`, the morphology is taken as given and
    an extendedness the table already has is kept (`rejudge_forced`)."""
    decided = point is not None
    cols = {'point_source': np.asarray(point, bool) if decided else point_source(src)}
    for b in BANDS:
        cols[f'{b}_extendedness'] = src[f'{b}_extendedness'].values if decided and f'{b}_extendedness' in src else extendedness(src, b)
    return attach_columns(src, cols)


def band_photometry(src: pd.DataFrame, b: str, side: str, point: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(magnitude, error, S/N, measured) of band b on `side` ('ztf' or 'ps1'), in the photometry the morphology sets:
    PSF for a point source, Kron for an extended object. PSF S/N is the catalog's (<= 0 for some forced fluxes); Kron
    S/N is MAG_SNR / error."""
    point = src.point_source.values if point is None else np.asarray(point, bool)
    psf, psf_err = src[f'{b}_{side}_psf'].values, src[f'{b}_{side}_psf_err'].values
    kron, kron_err = src[f'{b}_{side}_kron'].values, src[f'{b}_{side}_kron_err'].values
    psf_measured = src[f'{b}_ps1_meas'].values if side == 'ps1' else np.isfinite(psf) | ztf_forced(src, b)
    kron_measured = np.isfinite(kron) & (kron_err > 0)
    mag, err = np.where(point, psf, kron), np.where(point, psf_err, kron_err)
    snr = np.where(point, src[f'{b}_{side}_snr'].values, MAG_SNR / np.where(kron_err > 0, kron_err, np.nan))
    measured = np.where(point, psf_measured, kron_measured)
    return mag, err, np.where(measured, snr, np.nan), measured


# ----------------------------------------------------------------------------------------------- trust, detection, catalogs

def ztf_forced(src: pd.DataFrame, b: str) -> np.ndarray:
    """The ZTF side of band b is a forced fit at the PS1 position (`apply_forced`). False before the fits are run."""
    return src[f'{b}_ztf_forced'].values.astype(bool) if f'{b}_ztf_forced' in src else np.zeros(len(src), bool)


def ztf_detected(src: pd.DataFrame, b: str, point: Optional[np.ndarray] = None) -> np.ndarray:
    """ZTF measured the object in band b: a catalog magnitude, a forced fit, or, for an extended object, a Kron
    measured at its position (`{b}_ztf_kron_seeded`)."""
    psf_measured = np.isfinite(src[f'{b}_ztf_psf'].values) | ztf_forced(src, b)
    if point is None:
        point = src.point_source.values if 'point_source' in src else np.ones(len(src), bool)
    return psf_measured | (src[f'{b}_ztf_kron_seeded'].values.astype(bool) & ~np.asarray(point, bool))


def ztf_checks(src: pd.DataFrame, b: str, point: np.ndarray, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """ZTF's quality checks of band b, as (label, passes) in order. Most apply to a detection only; coverage and
    masked pixels are judged at the PS1 position where ZTF detected nothing."""
    detected = ztf_detected(src, b, point)
    strong = src[f'{b}_ztf_snr'].values >= SNR_MIN
    checks = [('ZTF: its own peak (kept by the culling, or matched to PS1)', ztf_own_peak(src))]
    if cuts.bright_star_mask:
        checks.append(('ZTF: outside bright-star masks', ~bright_star_masked(src)))
    checks += [('ZTF image covers the position', detected | src[f'{b}_ztf_covered'].values),
               ('ZTF: DAOPhot flags = 0', ~detected | (src[f'{b}_ztf_flags'].values == 0))]
    if cuts.ztf_chi_max is not None:
        exempt = ~point if cuts.chi_point_only else False
        checks.append((f'ZTF: DAOPhot chi <= {cuts.ztf_chi_max:g}' + (' (point sources)' if cuts.chi_point_only else ''),
                       ~detected | exempt | ~(src[f'{b}_ztf_chi'].values > cuts.ztf_chi_max)))
    if cuts.sharp_max is not None:
        exempt = ~point if cuts.sharp_point_only else False
        checks.append((f'ZTF: |sharp| <= {cuts.sharp_max:g} at S/N >= {SNR_MIN:g}' + (' (point sources)' if cuts.sharp_point_only else ''),
                       ~detected | exempt | ~strong | ~(np.abs(src[f'{b}_ztf_sharp'].values) > cuts.sharp_max)))
    if cuts.nan_radius_px is not None:                                     # the detection's image, or the limit's
        checks.append((f'ZTF: > {cuts.nan_radius_px} px from a masked pixel', src[f'{b}_ztf_nan_dist'].values > cuts.nan_radius_px))
    checks.append((f'extended: ZTF Kron measured for a detection at S/N >= {SNR_MIN:g}', ~detected | band_photometry(src, b, 'ztf', point)[3] | ~strong))
    if cuts.kron_masked_max is not None:
        checks.append((f'extended: ZTF Kron aperture <= {100 * cuts.kron_masked_max:g}% masked',
                       ~detected | point | ~(src[f'{b}_ztf_kron_masked'].values > cuts.kron_masked_max)))
    return checks


def ps1_checks(src: pd.DataFrame, b: str, point: np.ndarray, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """PS1's quality checks of band b, as (label, passes) in order: that the catalog and the band's stack cover the
    position, then, for a PS1 object, the quality of its measurement. An object-less position passes the latter."""
    no_object = src.ps1_idx.values < 0
    _, _, snr, measured = band_photometry(src, b, 'ps1', point)
    detected = ~no_object & (snr >= SNR_MIN)
    flag = lambda column, bit: ps1_stack.flag_set(src[f'{b}_ps1_{column}'].values, bit)

    checks = [('PS1: not in a flagged polar skycell', ~ps1_skycell_bad(src, b)),
              ('PS1: catalog covers the position', ~src.ps1_catalog_missing.values),
              ("PS1: objects within 1' in the band", ~no_object | src[f'{b}_ps1_covered'].values),
              (f'PS1: stack reaches {100 * LIMIT_COMPLETENESS:g}% at the position', detected | np.isfinite(ps1_limit(src, b)))]
    if cuts.ps1_sky_max is not None:
        checks.append((f'PS1: residual sky <= {cuts.ps1_sky_max:g}', no_object | ~(src[f'{b}_ps1_sky'].values > cuts.ps1_sky_max)))
    if cuts.ps1_min_nframes is not None:
        checks.append((f'PS1: stack nFrames >= {cuts.ps1_min_nframes}',
                       no_object | (ps1_stack.count(src[f'{b}_ps1_nFrames'].values) >= cuts.ps1_min_nframes)))
    checks += [(label, no_object | ~flag(column, bit)) for label, column, bit in PS1_BAND_FLAGS]
    checks += [(label, ~detected | ~flag('qualityFlag', bit)) for label, bit in PS1_ENTRY_FLAGS]
    checks += [('PS1: measured in the band', no_object | src[f'{b}_ps1_meas'].values),
               (f'extended: PS1 Kron measured for a detection at S/N >= {SNR_MIN:g}', no_object | measured | ~(src[f'{b}_ps1_snr'].values >= SNR_MIN))]
    if cuts.ps1_psf_qf_min is not None:
        checks.append((f'PS1: psfQfPerfect > {cuts.ps1_psf_qf_min}', no_object | (src[f'{b}_ps1_psfQfPerfect'].values > cuts.ps1_psf_qf_min)))
    if cuts.ps1_chisq_max is not None:
        exempt = ~point if cuts.chi_point_only else False
        checks.append((f'PS1: psfChiSq <= {cuts.ps1_chisq_max:g}' + (' (point sources)' if cuts.chi_point_only else ''),
                       no_object | exempt | ~(src[f'{b}_ps1_psfChiSq'].values > cuts.ps1_chisq_max)))
    if cuts.ps1_require_primary:
        checks += [('PS1: a row from the primary skycell', no_object | (src[f'{b}_ps1_idx'].values < 0) | (src[f'{b}_ps1_n_primary_rows'].values > 0)),
                   ('PS1: the detection from the primary stack', ~detected | flag('infoFlag3', ps1_stack.STACK_PRIMARY))]
    return checks


def detection_status(src: pd.DataFrame, b: str, point: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(ZTF, PS1) status of band b per object: 'D' measured at S/N >= SNR_MIN, 'L' measured below it (forced fluxes
    included), 'U' nothing measured, so the survey's limit stands in."""
    ztf_snr, ps1_snr = band_photometry(src, b, 'ztf', point)[2], band_photometry(src, b, 'ps1', point)[2]
    ztf = np.where(~ztf_detected(src, b, point), 'U', np.where(ztf_snr >= SNR_MIN, 'D', 'L'))
    ps1 = np.where(src.ps1_idx.values < 0, 'U', np.where(ps1_snr >= SNR_MIN, 'D', 'L'))
    return ztf, ps1


# (ZTF status, PS1 status) -> the band's comparison; every other pair compares nothing (-1)
COMPARISON = {('D', 'D'): 0,                       # ZTF against PS1
              ('D', 'L'): 1, ('D', 'U'): 1,        # ZTF against the PS1 limit
              ('L', 'D'): 2, ('U', 'D'): 2}        # PS1 against the ZTF limit


def comparison(ztf_status: np.ndarray, ps1_status: np.ndarray) -> np.ndarray:
    """What each band compares (COMPARISON), from its two statuses; -1 for nothing."""
    kind = np.full(len(ztf_status), -1, np.int8)
    for (ztf, ps1), k in COMPARISON.items():
        kind[(ztf_status == ztf) & (ps1_status == ps1)] = k
    return kind


def object_catalog(kinds: Dict[str, np.ndarray], n_measured: np.ndarray,
                   status: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """(catalog, reason) from what each band compares (`comparison`). 0 in_both: >= 2 two-sided bands, or one plus a
    one-sided band whose other side is measured (L). 1 in_ztf / 2 in_pstarr: >= 2 one-sided bands of that kind and no
    two-sided band. Else -1, with the reason (REASONS)."""
    count = lambda rows: sum(rows[b].astype(int) for b in BANDS)
    n_two_sided = count({b: kinds[b] == 0 for b in BANDS})
    n_ztf_only, n_ps1_only = count({b: kinds[b] == 1 for b in BANDS}), count({b: kinds[b] == 2 for b in BANDS})
    n_ztf_over_l = count({b: (kinds[b] == 1) & (status[b][1] == 'L') for b in BANDS})     # ZTF against a sub-threshold PS1 measurement
    n_ps1_over_l = count({b: (kinds[b] == 2) & (status[b][0] == 'L') for b in BANDS})
    one_plus_l = (n_two_sided == 1) & (((n_ztf_over_l >= 1) & (n_ps1_only == 0)) | ((n_ps1_over_l >= 1) & (n_ztf_only == 0)))
    catalog = np.select([n_two_sided >= 2, one_plus_l,
                         (n_two_sided == 0) & (n_ztf_only >= 2) & (n_ps1_only == 0),
                         (n_two_sided == 0) & (n_ps1_only >= 2) & (n_ztf_only == 0)], [0, 0, 1, 2], -1).astype(np.int8)
    reason = np.select([catalog >= 0, n_measured < 2, n_two_sided == 1, (n_ztf_only > 0) & (n_ps1_only > 0), n_ztf_only + n_ps1_only == 1],
                       ['', REASONS[0], REASONS[3], REASONS[4], REASONS[2]], REASONS[1])
    return catalog, reason


def annotate_limits(src: pd.DataFrame) -> pd.DataFrame:
    """Adds each survey's limit at each object, `{b}_ztf_rec75_limit` and `{b}_ps1_rec75_limit` (`limit_col`): ZTF's
    from its image's depth columns (`ztf_recovery_mag`), PS1's from the band's stack (`ps1_limit`)."""
    cols = {}
    for b in BANDS:
        cols[limit_col('ps1', b)] = ps1_limit(src, b).astype(np.float32)
        cols[limit_col('ztf', b)] = ztf_recovery_mag(src[f'{b}_ztf_mag_5sigma'].values, src[f'{b}_ztf_gpctsig'].values, src[f'{b}_ztf_medpunc'].values).astype(np.float32)
    return attach_columns(src, cols)


def ps1_limit(src: pd.DataFrame, b: str) -> np.ndarray:
    """PS1's limit in band b at each object: the column once `annotate_limits` has run, else read off the stack's
    injection test (`ps1_stack.stack_recovery_mag`); NaN where the stack has none."""
    if limit_col('ps1', b) in src:
        return src[limit_col('ps1', b)].values
    return ps1_stack.stack_recovery_mag(b, *ps1_stack_cell(src, b), LIMIT_COMPLETENESS)


def ps1_stack_cell(src: pd.DataFrame, b: str) -> Tuple[np.ndarray, np.ndarray]:
    """(projection cell, skycell) of the PS1 stack band b is judged in: the band's own row's, else the skycell holding
    the position (`ps1_pos_projcell`, `ps1_pos_skycell`; -1 south of the tessellation)."""
    projcell, skycell = src[f'{b}_ps1_projcell'].values.astype(np.int64), src[f'{b}_ps1_skycell'].values.astype(np.int64)
    no_row = projcell < 0
    return np.where(no_row, src.ps1_pos_projcell.values, projcell), np.where(no_row, src.ps1_pos_skycell.values, skycell)


def in_envelope_range(src: pd.DataFrame, b: str) -> np.ndarray:
    """No side band b measures is brighter than BRIGHT_MAG_MIN, in PSF or Kron: brighter is near saturation, and the
    envelopes start there. A side whose limit stands in is not a measurement."""
    cat = src[f'{b}_cat'].values
    measured = {'ztf': (cat != 2) | src[f'{b}_ztf_use_meas'].values, 'ps1': (cat != 1) | src[f'{b}_ps1_use_forced'].values}
    too_bright = [measured[side] & (src[f'{b}_{side}_{kind}'].values < BRIGHT_MAG_MIN) for side in measured for kind in ('psf', 'kron')]
    return ~np.logical_or.reduce(too_bright)


def assign_catalogs(src: pd.DataFrame, ztf_usable: Dict[str, np.ndarray], ps1_usable: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Steps 2 and 3, given per band the sides that passed every quality filter. Adds `{b}_ztf_status` and
    `{b}_ps1_status` (`detection_status`; 'X' on a side that failed, which compares nothing), `{b}_cat`, `catalog`,
    `catalog_reason`, and `{b}_ztf_use_meas` / `{b}_ps1_use_forced` (a limit side compares its own sub-threshold
    measurement where that is brighter than the limit)."""
    point = src.point_source.values
    status = {}
    for b in BANDS:
        ztf, ps1 = detection_status(src, b, point)
        status[b] = (np.where(ztf_usable[b], ztf, 'X'), np.where(ps1_usable[b], ps1, 'X'))
    kinds = {b: comparison(*status[b]) for b in BANDS}
    n_measured = sum((ztf_detected(src, b, point) | src[f'{b}_ps1_meas'].values).astype(int) for b in BANDS)
    catalog, reason = object_catalog(kinds, n_measured, status)
    n_two_sided = sum((kinds[b] == 0).astype(int) for b in BANDS)

    cols = {'catalog': catalog, 'catalog_reason': reason}
    for b, (ztf, ps1) in status.items():
        cat = kinds[b].copy()
        over_l = ((cat == 1) & (ps1 == 'L')) | ((cat == 2) & (ztf == 'L'))
        cat[(catalog == 0) & (cat > 0) & ~((n_two_sided == 1) & over_l)] = -1     # in_both keeps its two-sided bands, and beside a single one its D/L bands
        cat[catalog < 0] = -1                                                     # not comparable: nothing is compared
        ztf_mag, ps1_mag = band_photometry(src, b, 'ztf', point)[0], band_photometry(src, b, 'ps1', point)[0]
        use_ps1_forced = (cat == 1) & (ps1 == 'L') & np.isfinite(ps1_mag) & (ps1_mag < src[limit_col('ps1', b)].values)
        use_ztf_meas = (cat == 2) & (ztf == 'L') & np.isfinite(ztf_mag) & (ztf_mag < src[limit_col('ztf', b)].values)
        cols.update({f'{b}_ztf_status': ztf, f'{b}_ps1_status': ps1, f'{b}_cat': cat, f'{b}_ztf_use_meas': use_ztf_meas, f'{b}_ps1_use_forced': use_ps1_forced})
    return attach_columns(src, cols)


# ----------------------------------------------------------------------------------------------- population (Gaia)

# The population cut is still the DR3-tuned rule although DR4 is matched; every run warns of it.
GAIA_CUTS_PENDING = ('Gaia DR4 is matched, but the population cut still applies the DR3-tuned rule (5-sigma proper '
                     'motion above the Quaia limit, 5-sigma parallax); DR4-specific cuts are not implemented yet')


def gaia_pm_significance(src: pd.DataFrame) -> np.ndarray:
    """Total proper motion over its error, the two components' errors propagated in quadrature. NaN without a Gaia
    match."""
    pmra, pmdec = src.gaia_pmra.values.astype(float), src.gaia_pmdec.values.astype(float)
    pm = np.hypot(pmra, pmdec)
    with np.errstate(invalid='ignore', divide='ignore'):
        return pm / (np.hypot(pmra * src.gaia_pmra_err.values, pmdec * src.gaia_pmdec_err.values) / pm)


def quaia_pm_limit(g: np.ndarray, g0: float = Cuts.quaia_pm_g0) -> np.ndarray:
    """Proper motion (mas/yr) above which Quaia calls a source a star: 10^(0.4 (G - g0)) (Storey-Fisher et al. 2024,
    sec. III.1; the printed formula, not the looser value quoted in their text)."""
    return 10 ** (0.4 * (np.asarray(g, float) - g0))


def gaia_population_ok(src: pd.DataFrame, cuts: Cuts = Cuts()) -> Tuple[np.ndarray, np.ndarray]:
    """(no proper motion, no parallax); True without a Gaia match. A proper motion counts if significant at
    `gaia_nsigma` and above `quaia_pm_limit` (a variable AGN on an extended host gets a small spurious motion);
    without a Gaia G, or with `quaia_pm_g0` off, the significance alone decides."""
    warnings.warn(GAIA_CUTS_PENDING)
    pm = np.hypot(src.gaia_pmra.values.astype(float), src.gaia_pmdec.values.astype(float))
    g = src['gaia_g'].values.astype(float) if 'gaia_g' in src else np.full(len(src), np.nan)
    pm_limit = quaia_pm_limit(g, cuts.quaia_pm_g0) if cuts.quaia_pm_g0 is not None else np.full(len(src), np.nan)
    above_limit = np.where(np.isfinite(pm_limit), pm > pm_limit, True)
    has_motion = (gaia_pm_significance(src) >= cuts.gaia_nsigma) & above_limit
    has_parallax = src.gaia_parallax_over_error.values >= cuts.gaia_nsigma
    return ~has_motion, ~has_parallax


# ----------------------------------------------------------------------------------------------- PS1 skycells

def ps1_skycell_bad(src: pd.DataFrame, b: Optional[str] = None) -> np.ndarray:
    """Band b's PS1 data (any band if None) come from one of MAST's mis-registered polar skycells: the skycell of the
    band's row, or without a PS1 object any skycell covering the position."""
    has_object = src.ps1_idx.values >= 0
    bad = np.zeros(len(src), bool)
    bad[~has_object] = ps1_skycells.is_bad(src.ra.values[~has_object], src.dec.values[~has_object])
    bad_codes = ps1_skycells.bad_codes()
    for band in ([b] if b else BANDS):
        code = 100 * src[f'{band}_ps1_projcell'].values.astype(np.int64) + src[f'{band}_ps1_skycell'].values.astype(np.int64)
        bad[has_object] |= np.isin(code[has_object], bad_codes)
    return bad


# ----------------------------------------------------------------------------------------------- the checks after the sort

def real_checks(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """Object-wide checks that a `catalog` object is real, as (label, passes). in_ztf: an extended object's basin is
    not huge. in_pstarr: PS1's detection pass found it in enough stacks (`ps1_stack_detections`)."""
    checks = []
    if catalog == 1 and cuts.in_ztf_basin_px_max is not None:              # a faint detection that owns a huge basin sits on light that is not its own
        checks.append((f'ZTF: segmentation basin <= {cuts.in_ztf_basin_px_max:g} px (extended)',
                       src.point_source.values | ~(ztf_basin_px(src) > cuts.in_ztf_basin_px_max)))
    if catalog == 2:                                                       # PS1's own detection pass, where nothing else vouches for the object
        n_detections, n_min, n_min_no_ztf = ps1_stack_detections(src), cuts.ps1_min_stack_detections, cuts.ps1_min_stack_detections_no_ztf
        if n_min is not None:
            checks.append((f'PS1: nStackDetections >= {n_min}', n_detections >= n_min))
        if n_min_no_ztf is not None:
            checks.append((f'PS1: nStackDetections >= {n_min_no_ztf} without a ZTF match', (src.ztf_idx.values >= 0) | (n_detections >= n_min_no_ztf)))
    return checks


def ps1_stack_detections(src: pd.DataFrame) -> np.ndarray:
    """PS1's nStackDetections per object, summed over the distinct PS1 entries its detected bands (`{b}_ps1_status`
    'D') come from."""
    entry = np.stack([np.where(src[f'{b}_ps1_status'].values == 'D', src[f'{b}_ps1_objid'].values, -1) for b in BANDS])
    first_of_entry = np.stack([(entry[k] >= 0) & ~np.any(entry[:k] == entry[k], axis=0) for k in range(len(BANDS))])   # count each entry once
    counts = np.stack([ps1_stack.count(src[f'{b}_ps1_nStackDetections'].values, fill=0) for b in BANDS]).astype(int)   # a missing count adds nothing
    return (counts * first_of_entry).sum(axis=0)


def branch_band_checks(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> List[Tuple[str, Dict[str, np.ndarray]]]:
    """Per-band checks of a `catalog` object, as (label, {band: passes}). in_ztf point sources: a good PSF fit (a poor
    one is a shred of a galaxy). Every catalog: `in_envelope_range`. in_pstarr: ZTF could have resolved the object
    from its brighter neighbours (`Extracting.blend.annotate_blends`)."""
    checks = []
    if catalog == 1 and cuts.in_ztf_chi_max is not None:
        point = src.point_source.values
        checks.append((f'ZTF: DAOPhot chi <= {cuts.in_ztf_chi_max:g} (in_ztf point sources)',
                       {b: ~point | ~(src[f'{b}_ztf_chi'].values > cuts.in_ztf_chi_max) for b in BANDS}))
    checks.append((RANGE_STEP, {b: in_envelope_range(src, b) for b in BANDS}))
    if catalog == 2 and cuts.ztf_resolved:                                 # last: its step is credited only with what the checks above let through
        checks.append((RESOLVED_STEP, {b: ~np.isfinite(src[f'{b}_ztf_blend_arcsec'].values) for b in BANDS}))
    return checks


def measured_sides_snr_ok(src: pd.DataFrame, b: str, snr_min: Optional[float] = None) -> np.ndarray:
    """Band b is compared, and every side it measures (not a limit) has S/N >= `snr_min` (None: no requirement)."""
    cat = src[f'{b}_cat'].values
    if snr_min is None:
        return cat >= 0
    ztf_ok = ~np.isin(cat, (0, 1)) | (band_photometry(src, b, 'ztf')[2] >= snr_min)
    ps1_ok = ~np.isin(cat, (0, 2)) | (band_photometry(src, b, 'ps1')[2] >= snr_min)
    return (cat >= 0) & ztf_ok & ps1_ok


def population_checks(src: pd.DataFrame, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """Object-wide Gaia checks, (label, passes) in order (`gaia_population_ok`); none with `gaia_nsigma` off."""
    if cuts.gaia_nsigma is None:
        return []
    pm_ok, plx_ok = gaia_population_ok(src, cuts)
    return [(f'Gaia: no proper motion at {cuts.gaia_nsigma:g}σ', pm_ok), (f'Gaia: no parallax at {cuts.gaia_nsigma:g}σ', plx_ok)]


FORCED_BRIGHTER_STEP = f'forced ZTF flux not brighter than PS1 by > {SIGMA_BOUNDARY:.0f}σ'


def forced_brighter(src: pd.DataFrame) -> np.ndarray:
    """Objects a forced ZTF flux makes brighter than PS1 by more than SIGMA_BOUNDARY in some band. ZTF's catalog has
    nothing there, so the flux is a neighbour's light, not a brightening."""
    return np.logical_or.reduce([ztf_forced(src, b) & (src[f'{b}_sigma'].values < -SIGMA_BOUNDARY) for b in BANDS])


COMPARABLE = '>= 2 comparable bands of one kind'      # the step that ends the shared stage: what is left is sorted into the catalogs
RANGE_STEP = f'measured no brighter than {BRIGHT_MAG_MIN:g} mag (the envelopes\' bright edge)'
RESOLVED_STEP = 'ZTF: resolvable from every brighter matched neighbour'
SIGMA_STEP = f'|σ| > {SIGMA_BOUNDARY:.0f} in >= 2 bands'
SIGN_STEP = '... >= 2 of them the same sign'


def significant_bands(src: pd.DataFrame, bands: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """The |sigma| rule over the rows of `bands` per band: ({band: |sigma| > SIGMA_BOUNDARY}, objects with >= 2 such
    bands of the same sign)."""
    sigma = {b: np.where(bands[b], src[f'{b}_sigma'].values, np.nan) for b in BANDS}
    n_positive = sum((sigma[b] > SIGMA_BOUNDARY).astype(int) for b in BANDS)
    n_negative = sum((sigma[b] < -SIGMA_BOUNDARY).astype(int) for b in BANDS)
    return {b: np.abs(sigma[b]) > SIGMA_BOUNDARY for b in BANDS}, np.maximum(n_positive, n_negative) >= 2


def interesting_checks(src: pd.DataFrame, bands: Optional[Dict[str, np.ndarray]] = None) -> List[Tuple[str, np.ndarray]]:
    """The |sigma| rule as object-wide checks, (label, passes), over each object's compared bands or the rows of
    `bands` per band."""
    big, same_sign = significant_bands(src, {b: src[f'{b}_cat'].values >= 0 for b in BANDS} if bands is None else bands)
    return [(SIGMA_STEP, sum(big[b].astype(int) for b in BANDS) >= 2), (SIGN_STEP, same_sign)]


# ----------------------------------------------------------------------------------------------- the filters, by group

GROUPS = {                                          # what each step decides, in pipeline order
    'structure': 'what is compared',
    'quality': 'is the data usable?',
    'comparison': 'does the band compare anything?',
    'confident': 'are we confident the object is real?',
    'population': 'is it from a population we want?',
    'interesting': 'is it interesting?',
    'best': 'is it among the best?',
}


class Step(NamedTuple):
    """One step of the filter: a GROUPS key, a label and who passes, as {band: rows} for a per-band check or one array
    of rows for an object-wide one."""
    group: str
    label: str
    passes: Union[np.ndarray, Dict[str, np.ndarray]]


def measured_filters(src: pd.DataFrame) -> List[Step]:
    """A band is in if either survey measured it."""
    point = src.point_source.values
    return [Step('structure', '>= 2 bands: measured by ZTF or PS1', {b: ztf_detected(src, b, point) | src[f'{b}_ps1_meas'].values for b in BANDS})]


def quality_filters(src: pd.DataFrame, survey: str, cuts: Cuts = Cuts()) -> List[Step]:
    """One survey's quality checks ('ztf': `ztf_checks`, 'ps1': `ps1_checks`), each a per-band filter."""
    point = src.point_source.values
    checks = {b: {'ztf': ztf_checks, 'ps1': ps1_checks}[survey](src, b, point, cuts) for b in BANDS}
    return [Step('quality', label, {b: checks[b][i][1] for b in BANDS}) for i, (label, _) in enumerate(checks[BANDS[0]])]


def passes_all(steps: List[Step]) -> Dict[str, np.ndarray]:
    """Per band, the rows that pass every one of `steps`."""
    return {b: np.logical_and.reduce([step.passes[b] for step in steps]) for b in BANDS}


def compared_filters(src: pd.DataFrame) -> List[Step]:
    """Once the objects are sorted (`assign_catalogs`): the band compares something (`{b}_cat` >= 0)."""
    return [Step('comparison', COMPARABLE, {b: src[f'{b}_cat'].values >= 0 for b in BANDS})]


def confident_filters(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> List[Step]:
    """One catalog's checks that its objects are real (`real_checks`, `branch_band_checks`)."""
    sorted_into = Step('comparison', f'sorted into {CATALOG[catalog]}', np.ones(len(src), bool))   # drops nothing: its row is what the catalog starts with
    checks = real_checks(src, catalog, cuts) + branch_band_checks(src, catalog, cuts)
    return [sorted_into] + [Step('confident', label, ok) for label, ok in checks]


def forced_filters(src: pd.DataFrame) -> List[Step]:
    """The forced pass only: a forced ZTF flux is not a brightening (`forced_brighter`). A confident check that needs
    sigma, so it runs after the envelopes."""
    return [Step('confident', FORCED_BRIGHTER_STEP, ~forced_brighter(src))]


def population_filters(src: pd.DataFrame, cuts: Cuts = Cuts()) -> List[Step]:
    """The Gaia checks (`population_checks`)."""
    return [Step('population', label, ok) for label, ok in population_checks(src, cuts)]


def _sigma_rule(src: pd.DataFrame, bands: Dict[str, np.ndarray], group: str, suffix: str = '') -> List[Step]:
    """The |sigma| rule over `bands` (`significant_bands`): a band needs |sigma| > SIGMA_BOUNDARY, then the object two
    such bands of the same sign."""
    big, same_sign = significant_bands(src, bands)
    return [Step(group, SIGMA_STEP + suffix, big), Step(group, SIGN_STEP + suffix, same_sign)]


def interesting_filters(src: pd.DataFrame, bands: Dict[str, np.ndarray]) -> List[Step]:
    """The |sigma| rule over the bands still in (`Tally.bands`)."""
    return _sigma_rule(src, bands, 'interesting')


def best_filters(src: pd.DataFrame, bands: Dict[str, np.ndarray], cuts: Cuts = Cuts()) -> List[Step]:
    """With `snr_keep`: every measured side of a band reaches that S/N, then the |sigma| rule again over the bands of
    `bands` that do."""
    if cuts.snr_keep is None:
        return []
    strong = {b: measured_sides_snr_ok(src, b, cuts.snr_keep) for b in BANDS}
    return ([Step('best', f'measured sides S/N >= {cuts.snr_keep:g}', strong)]
            + _sigma_rule(src, {b: bands[b] & strong[b] for b in BANDS}, 'best', ' at that S/N'))


# ----------------------------------------------------------------------------------------------- diagnostics (not used by the filter)

def ztf_sharpness(src: pd.DataFrame) -> np.ndarray:
    """One DAOPhot sharpness per object: the mean over its ZTF detections, each band weighted by S/N^2 (DAOPhot gives
    no sharpness error). NaN without a ZTF detection."""
    weighted_sum = np.zeros(len(src)); weight_sum = np.zeros(len(src))
    for b in BANDS:
        sharp, snr = src[f'{b}_ztf_sharp'].values, src[f'{b}_ztf_snr'].values
        ok = ztf_detected(src, b) & np.isfinite(sharp) & (snr > 0)
        weighted_sum[ok] += sharp[ok] * snr[ok] ** 2; weight_sum[ok] += snr[ok] ** 2
    return np.divide(weighted_sum, weight_sum, out=np.full(len(src), np.nan), where=weight_sum > 0)
