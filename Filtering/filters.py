"""The filter's rules: `Cuts`, the constants, and every check a band or an object goes through, in pipeline order.
The method is outlined in `Filtering.filter_field`.
"""
import warnings
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from Extracting.field_tables import BANDS
from Extracting import ps1_stack, ps1_skycells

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
NAN_RADIUS_PX = 5               # a ZTF measurement or limit this close to a masked pixel is unusable

# Gaia
GAIA_MATCH_ARCSEC = 1.5         # match radius, the site's (source_db.constants.MATCH_RADIUS_ARCSEC)
GAIA_NSIGMA = 5.0               # a proper motion or parallax this significant marks a Galactic star
QUAIA_PM_G0 = 18.25             # ... if the motion also exceeds 10^(0.4 (G - this)) mas/yr (Storey-Fisher et al. 2024)
GAIA_OBS_EPOCH = 2021.0         # epoch of ZTF positions: Gaia is moved here to match a ZTF object or mask a ZTF image
PS1_EPOCH = 2012.5              # epoch of a PS1 position without a stack epoch of its own
GAIA_CANDIDATES = 4             # Gaia sources tried, at its own epoch, for each PS1-only object

# PS1
BAD_STACK, SUSPECT_STACK = 128, 64   # qualityFlag bits
DEFECT, PEAK_ON_SPIKE, SATSTAR = 2048, 1 << 29, 128   # infoFlag bits
ON_SPIKE, ON_STARCORE, ON_BURNTOOL, SATSTAR_PROFILE = 8, 16, 32, 4096   # infoFlag2 bits
PSF_QF_MIN = 0.85               # minimum psfQfPerfect (Magnier et al. 2020)
PS1_MIN_STACK_DETECTIONS = 2    # in_pstarr: PS1 detected the object in at least this many stacks
PS1_MIN_STACK_DETECTIONS_NO_ZTF = 2   # ... the same without a ZTF match (4 until 2026-12-16)

# bright-star masks (ZTF)
BRIGHT_STAR_G_MAX = 13.5        # Gaia stars brighter than this are masked (ZTF saturates at ~12.5-13.2 mag)
SELF_ARCSEC = 1.0               # a mask star this close to an object is the object itself
SPIKE_PA = (0.0, 30.0, 90.0, 150.0, 180.0, 210.0, 270.0, 330.0)   # diffraction-spike angles from the detector columns (deg, through E)
SPIKE_WIDTH_ARCSEC = 4.0        # full width of a spike strip
SPIKE_L16, SPIKE_GROWTH = 12.5, 1.41   # spike length (arcsec) = SPIKE_L16 * SPIKE_GROWTH ** (16 - G)
BLEED_L16, BLEED_GROWTH = 5.6, 1.9   # the same for the bleed trail
STAR_R16, STAR_R_GROWTH = 850.0 * 1.4 ** -16, 1.5   # mask radius (arcsec) = STAR_R16 * STAR_R_GROWTH ** (16 - G): 3.90 at G = 16

# limits and envelopes
ENVELOPE_MAG_GRID = np.arange(BRIGHT_MAG_MIN, 24, 0.25)   # envelope rows (mean magnitude)
ENVELOPE_HALF_WINDOW = 0.5      # mag: a row's sample is every object within this of its magnitude
LIMIT_COMPLETENESS = 0.75       # a survey's limit is the magnitude at which it recovers this fraction of point sources
REC_LIMIT_COL = f'rec{round(100 * LIMIT_COMPLETENESS)}_limit'   # suffix of the limit columns: {b}_ztf_rec75_limit
ENVELOPE_MONOTONE_FROM = 20.0   # fainter than this, an envelope edge never narrows
ENVELOPE_MIN_PER_ROW = 50       # a row with fewer objects takes the nearest measured row
ERR_FLOOR_MAG = 0.01            # calibration floor per survey, added in quadrature
MAG_SNR = 2.5 / np.log(10)      # S/N of a magnitude with error e is MAG_SNR / e


@dataclass(frozen=True)
class Cuts:
    """The optional cuts of the pipeline. The defaults are the full pipeline; None (or False) turns a cut off."""
    bright_star_mask: bool = True             # a ZTF side inside a bright star's mask circle or spike strips is X
    ztf_chi_max: Optional[float] = 6.0        # a ZTF detection with DAOPhot chi above this is X
    ps1_chisq_max: Optional[float] = 36.0     # a PS1 band with PSF-fit reduced chi^2 above this is X (ztf_chi_max squared)
    chi_point_only: bool = True               # ... both for point sources only
    kron_masked_max: Optional[float] = 0.10   # an extended object's ZTF band whose Kron aperture is more than this fraction masked is X
    ps1_require_primary: bool = True          # a PS1 band needs a primary-skycell row and, if detected, a primary-stack measurement
    sharp_max: Optional[float] = 0.5          # a ZTF detection at S/N >= SNR_MIN with DAOPhot |sharp| above this is X
    sharp_point_only: bool = True             # ... point sources only
    in_ztf_chi_max: Optional[float] = 2.5     # an in_ztf point source's ZTF band with chi above this is dropped
    ps1_sky_max: Optional[float] = 1e-7       # a PS1 band with residual sky above this (Jy/arcsec^2) is X
    ps1_min_nframes: Optional[int] = 4        # a PS1 band from a stack of fewer input frames is X
    in_ztf_basin_px_max: Optional[float] = 150 # an extended in_ztf object with a larger ZTF segmentation basin (px) in some band is dropped
    ztf_resolved: bool = True                 # an in_pstarr band ZTF would have merged into a brighter neighbour is dropped (`annotate_blends`)
    snr_keep: Optional[float] = None          # optional last step: every measured side of a candidate's band at this S/N (off: the site filters on S/N)
    envelope_clip_mad: Optional[float] = 5.0  # the envelope sample is clipped at this many MAD-sigma of its rolling median
    ztf_forced: bool = True                   # forced ZTF photometry of the in_pstarr candidates, then re-judged (`rejudge_forced`)

    def replace(self, **changes) -> 'Cuts':
        return replace(self, **changes)


NO_CUTS = Cuts(bright_star_mask=False, ztf_chi_max=None, ps1_chisq_max=None, kron_masked_max=None, ps1_require_primary=False, sharp_max=None, sharp_point_only=False, in_ztf_chi_max=None, ps1_sky_max=None, ps1_min_nframes=None, ztf_resolved=False,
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

def _attach(src: pd.DataFrame, cols: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Add many columns in one concat (column-by-column inserts fragment a frame of millions of rows)."""
    old = [c for c in cols if c in src.columns]
    if old:
        src = src.drop(columns=old)
    return pd.concat([src, pd.DataFrame(cols, index=src.index, copy=False)], axis=1, copy=False)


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
    """Magnitude at which a ZTF reference image detects a fraction `completeness` of point sources at S/N >= `snr_min`:
    m5 + 2.5 log10(5 / snr_min) - 2.5 log10(1 + z_p eta / snr_min), with `m5` the catalog's 5-sigma depth, z_p =
    Phi^-1(completeness) and eta = `gpctsig` / `medpunc` (real over modelled pixel noise). NaN where not reached.
    Derived in Notebooks/recovery_completeness.ipynb."""
    m5, gpctsig, medpunc = (np.asarray(v, float) for v in (m5, gpctsig, medpunc))
    with np.errstate(divide='ignore', invalid='ignore'):
        eta = gpctsig / medpunc
        m_t = m5 + 2.5 * np.log10(5.0 / snr_min)
        return m_t - 2.5 * np.log10(1 + norm.ppf(completeness) * eta / snr_min)


# ----------------------------------------------------------------------------------------------- morphology

def _psf_kron_excess(src: pd.DataFrame, b: str, side: str) -> Tuple[np.ndarray, np.ndarray]:
    """(PSF - Kron - cut, its variance) of band b on one side; NaN excess where the side lacks either magnitude, at most
    0 (a point-source measurement) where its PSF magnitude is fainter than PSF_KRON_MAG_MAX."""
    psf = src[f'{b}_{side}_psf'].values
    excess = psf - src[f'{b}_{side}_kron'].values - PSF_KRON_CUT
    excess = np.where(psf > PSF_KRON_MAG_MAX, np.minimum(excess, 0.0), excess)
    var = src[f'{b}_{side}_psf_err'].values ** 2 + src[f'{b}_{side}_kron_err'].values ** 2
    return np.where(var > 0, excess, np.nan), var


def survey_extendedness(src: pd.DataFrame, b: str, side: str) -> np.ndarray:
    """(PSF - Kron - cut) / sigma of band b on one side alone; -inf where the side lacks either magnitude."""
    excess, var = _psf_kron_excess(src, b, side)
    return np.where(np.isfinite(excess), excess / np.sqrt(np.where(var > 0, var, 1.0)), -np.inf)


def extendedness(src: pd.DataFrame, b: str) -> np.ndarray:
    """Inverse-variance combination over the two catalogs of (PSF - Kron - cut) / sigma; a side without a Kron drops out.
    -inf where neither side has one."""
    num = np.zeros(len(src)); den = np.zeros(len(src))
    for side in ('ps1', 'ztf'):
        excess, var = _psf_kron_excess(src, b, side)
        ok = np.isfinite(excess)
        num[ok] += excess[ok] / var[ok]; den[ok] += 1.0 / var[ok]
    return np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1.0)), -np.inf)


def _over_in_two_bands(S: np.ndarray, nsigma: float) -> np.ndarray:
    """Per object, the statistic `S` (bands x objects; -inf unmeasured) exceeds `nsigma` in >= 2 measured bands, or in
    the one band if only one is measured; False with none measured."""
    n_over, n_meas = (S > nsigma).sum(axis=0), np.isfinite(S).sum(axis=0)
    return (n_meas > 0) & (n_over >= np.minimum(2, n_meas))


def morphology(src: pd.DataFrame) -> np.ndarray:
    """'point' or 'extended' per object, from `point_source`."""
    return np.where(src.point_source.values, MORPHOLOGIES[0], MORPHOLOGIES[1])


def ztf_own_peak(src: pd.DataFrame) -> np.ndarray:
    """The ZTF object is its own peak (`ztf_own_peak`, from the builder): it matches PS1, or psphot's culling kept it
    (`field_tables.kept_objects`). False for a peak on a brighter object's light; True where there is no ZTF object."""
    return src.ztf_own_peak.values.astype(bool) if 'ztf_own_peak' in src else np.ones(len(src), bool)


def ztf_basin_px(src: pd.DataFrame) -> np.ndarray:
    """The largest of the object's ZTF segmentation basins over its bands, in pixels (`{b}_ztf_basin_px`, the basin
    its detection owns in `kron.segment`); NaN where it owns none."""
    a = np.column_stack([src[f'{b}_ztf_basin_px'].values.astype(float) if f'{b}_ztf_basin_px' in src else np.full(len(src), np.nan) for b in BANDS])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmax(a, axis=1)


def point_source(src: pd.DataFrame) -> np.ndarray:
    """One morphology per object: extended if `extendedness` > PSF_KRON_NSIGMA in >= 2 measured bands (the one band if
    only one is measured) and each survey that measures both magnitudes agrees (`survey_extendedness` >
    PSF_KRON_VOTE_NSIGMA, same band rule). Otherwise a point source."""
    extended = _over_in_two_bands(np.array([extendedness(src, b) for b in BANDS]), PSF_KRON_NSIGMA)
    for side in ('ps1', 'ztf'):
        S = np.array([survey_extendedness(src, b, side) for b in BANDS])
        extended &= ~np.isfinite(S).any(axis=0) | _over_in_two_bands(S, PSF_KRON_VOTE_NSIGMA)
    return ~extended


def band_photometry(src: pd.DataFrame, b: str, side: str, point: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(magnitude, error, S/N, measured) of band b on `side` ('ztf' or 'ps1') in the photometry the morphology sets: PSF
    for a point source, Kron for an extended object. Everything after the morphology reads photometry through here.
    PSF S/N is the catalog's (forced fluxes included, so it can be <= 0); Kron S/N is MAG_SNR / error."""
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
    """The ZTF side of band b is a forced fit at the PS1 position (`apply_forced`), whatever the flux's sign: PS1's
    `{b}_ps1_meas` for a forced flux. False before the fits are run."""
    return src[f'{b}_ztf_forced'].values.astype(bool) if f'{b}_ztf_forced' in src else np.zeros(len(src), bool)


def ztf_detected(src: pd.DataFrame, b: str, point: Optional[np.ndarray] = None) -> np.ndarray:
    """ZTF measured the object in band b: a catalog magnitude, a forced fit (`ztf_forced`), or, for an extended object,
    a Kron the builder measured at its position (`{b}_ztf_kron_seeded`)."""
    det = np.isfinite(src[f'{b}_ztf_psf'].values) | ztf_forced(src, b)
    if f'{b}_ztf_kron_seeded' not in src:
        return det
    if point is None:
        point = src.point_source.values if 'point_source' in src else np.ones(len(src), bool)
    return det | (src[f'{b}_ztf_kron_seeded'].values.astype(bool) & ~np.asarray(point, bool))


def bright_star_masked(src: pd.DataFrame) -> np.ndarray:
    """Inside a Gaia G < BRIGHT_STAR_G_MAX star's mask: its circle (`bright_star_d_over_R` < 1) or one of its spike
    strips (`in_star_spike`), as measured on ZTF's images (`annotate_bright_stars`)."""
    return (src.bright_star_d_over_R.values < 1) | src.in_star_spike.values


def ztf_checks(src: pd.DataFrame, b: str, point: np.ndarray, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """ZTF's side of band b as (label, passes), in order: its own peak (`ztf_own_peak`); outside bright-star masks; the
    image covers the position; DAOPhot flags 0; chi <= `ztf_chi_max`; |sharp| <= `sharp_max` at S/N >= SNR_MIN; clear
    of masked pixels by NAN_RADIUS_PX; for an extended object, a Kron magnitude where PSF S/N >= SNR_MIN and a Kron
    aperture at most `kron_masked_max` masked. A non-detection is judged at the PS1 position."""
    det = ztf_detected(src, b, point)
    clear = src[f'{b}_ztf_nan_dist'].values > NAN_RADIUS_PX                           # the detection's image, or the limit's
    chi_any = ~point if cuts.chi_point_only else np.zeros(len(src), bool)               # objects exempt from the chi check
    mask = [('ZTF: outside bright-star masks', ~bright_star_masked(src))] if cuts.bright_star_mask else []
    return [('ZTF: its own peak (kept by the culling, or matched to PS1)', ztf_own_peak(src))] + mask + [('ZTF image covers the position', det | src[f'{b}_ztf_covered'].values),
            ('ZTF: DAOPhot flags = 0', ~det | (src[f'{b}_ztf_flags'].values == 0)),
            *([(f'ZTF: DAOPhot chi <= {cuts.ztf_chi_max:g}' + (' (point sources)' if cuts.chi_point_only else ''),
                ~det | chi_any | ~(src[f'{b}_ztf_chi'].values > cuts.ztf_chi_max))]
              if cuts.ztf_chi_max is not None else []),
            *([(f'ZTF: |sharp| <= {cuts.sharp_max:g} at S/N >= {SNR_MIN:g}' + (' (point sources)' if cuts.sharp_point_only else ''),
                ~det | (~point & cuts.sharp_point_only) | ~(src[f'{b}_ztf_snr'].values >= SNR_MIN) | ~(np.abs(src[f'{b}_ztf_sharp'].values) > cuts.sharp_max))]
              if cuts.sharp_max is not None else []),
            (f'ZTF: > {NAN_RADIUS_PX} px from a masked pixel', clear),
            (f'extended: ZTF Kron measured for a detection at S/N >= {SNR_MIN:g}', ~det | band_photometry(src, b, 'ztf', point)[3] | ~(src[f'{b}_ztf_snr'].values >= SNR_MIN)),
            *([(f'extended: ZTF Kron aperture <= {100 * cuts.kron_masked_max:g}% masked',
                ~det | point | ~(src[f'{b}_ztf_kron_masked'].values > cuts.kron_masked_max))]
              if cuts.kron_masked_max is not None else [])]


def ps1_checks(src: pd.DataFrame, b: str, point: np.ndarray, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """PS1's side of band b as (label, passes), in order. Coverage: not a bad polar skycell; the DR2 catalog and (without
    a PS1 object) the band's stack cover the position; unless PS1 detected the band, its stack reaches
    LIMIT_COMPLETENESS. With a PS1 object: residual sky <= `ps1_sky_max`; nFrames >= `ps1_min_nframes`; none of
    PS1_BAND_FLAGS; for a detected band, none of PS1_ENTRY_FLAGS; measured in the band (a Kron for a detected extended
    object); psfQfPerfect > PSF_QF_MIN; psfChiSq <= `ps1_chisq_max`; with `ps1_require_primary`, a primary-skycell row
    and, for a detected band, STACK_PRIMARY on its own measurement."""
    none = src.ps1_idx.values < 0
    _, _, snr, measured = band_photometry(src, b, 'ps1', point)
    detected = ~none & (snr >= SNR_MIN)
    sky_max, min_nframes = cuts.ps1_sky_max, cuts.ps1_min_nframes
    sky = ([(f'PS1: residual sky <= {sky_max:g}', none | ~(src[f'{b}_ps1_sky'].values > sky_max))]
           if sky_max is not None else [])
    frames = ([(f'PS1: stack nFrames >= {min_nframes}', none | (ps1_stack.count(src[f'{b}_ps1_nFrames'].values) >= min_nframes))]
              if min_nframes is not None else [])
    stack = [('PS1: not in a flagged polar skycell', ~ps1_skycell_bad(src, b)),
             ('PS1: catalog covers the position', ~src.ps1_catalog_missing.values),
             ("PS1: objects within 1' in the band", (~none) | src[f'{b}_ps1_covered'].values),
             (f'PS1: stack reaches {100 * LIMIT_COMPLETENESS:g}% at the position', detected | np.isfinite(ps1_limit(src, b)))]
    return (stack + sky + frames + [(label, none | ~ps1_stack.flag_set(src[f'{b}_ps1_{col}'].values, bit)) for label, col, bit in PS1_BAND_FLAGS]
            + [(label, ~detected | ~ps1_stack.flag_set(src[f'{b}_ps1_qualityFlag'].values, bit)) for label, bit in PS1_ENTRY_FLAGS]
            + [('PS1: measured in the band', none | src[f'{b}_ps1_meas'].values),
               (f'extended: PS1 Kron measured for a detection at S/N >= {SNR_MIN:g}', none | measured | ~(src[f'{b}_ps1_snr'].values >= SNR_MIN)),
               (f'PS1: psfQfPerfect > {PSF_QF_MIN}', none | (src[f'{b}_ps1_psfQfPerfect'].values > PSF_QF_MIN))]
            + ([(f'PS1: psfChiSq <= {cuts.ps1_chisq_max:g}' + (' (point sources)' if cuts.chi_point_only else ''),
                 none | (~point if cuts.chi_point_only else False) | ~(src[f'{b}_ps1_psfChiSq'].values > cuts.ps1_chisq_max))]
               if cuts.ps1_chisq_max is not None else [])
            + ([('PS1: a row from the primary skycell', none | (src[f'{b}_ps1_idx'].values < 0) | (src[f'{b}_ps1_n_primary_rows'].values > 0)),
                ('PS1: the detection from the primary stack', ~detected | ps1_stack.flag_set(src[f'{b}_ps1_infoFlag3'].values, ps1_stack.STACK_PRIMARY))]
               if cuts.ps1_require_primary else []))


def _passes(checks: List[Tuple[str, np.ndarray]]) -> np.ndarray:
    return np.logical_and.reduce([ok for _, ok in checks])


def usable_sides(src: pd.DataFrame, b: str, point: np.ndarray, cuts: Cuts = Cuts()) -> Tuple[np.ndarray, np.ndarray]:
    """Step 1, quality: (ZTF usable, PS1 usable) for band b per object, each side passing all of its checks
    (`ztf_checks`, `ps1_checks`). A side that fails is X in `band_status`: nothing on it, measurement or limit, is
    compared. A bad skycell makes the PS1 side unusable even without a PS1 object."""
    return _passes(ztf_checks(src, b, point, cuts)), _passes(ps1_checks(src, b, point, cuts))


def detection_status(src: pd.DataFrame, b: str, point: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(ZTF, PS1) status of band b per object, in the morphology's photometry: 'D' measured at S/N >= SNR_MIN, 'L'
    measured below it (forced fluxes included), 'U' nothing measured, so the survey's limit stands in."""
    z_snr, p_snr = band_photometry(src, b, 'ztf', point)[2], band_photometry(src, b, 'ps1', point)[2]
    z = np.where(~ztf_detected(src, b, point), 'U', np.where(z_snr >= SNR_MIN, 'D', 'L'))
    p = np.where(src.ps1_idx.values < 0, 'U', np.where(p_snr >= SNR_MIN, 'D', 'L'))
    return z, p


def band_status(src: pd.DataFrame, b: str, point: np.ndarray, cuts: Cuts = Cuts()) -> Tuple[np.ndarray, np.ndarray]:
    """(ZTF, PS1) status of band b per object: the detection status (`detection_status`) on the usable sides
    (`usable_sides`), 'X' on the others."""
    z_ok, p_ok = usable_sides(src, b, point, cuts)
    z, p = detection_status(src, b, point)
    return np.where(z_ok, z, 'X'), np.where(p_ok, p, 'X')


# (ZTF status, PS1 status) -> the band's comparison; every other pair compares nothing (-1)
COMPARISON = {('D', 'D'): 0,                       # ZTF against PS1
              ('D', 'L'): 1, ('D', 'U'): 1,        # ZTF against the PS1 limit
              ('L', 'D'): 2, ('U', 'D'): 2}        # PS1 against the ZTF limit


def comparison(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = np.full(len(z), -1, np.int8)
    for (zs, ps), c in COMPARISON.items():
        out[(z == zs) & (p == ps)] = c
    return out


def object_catalog(cats: Dict[str, np.ndarray], n_measured: np.ndarray,
                   status: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(catalog, reason) from each band's comparison kind (`comparison`). 0 in_both: >= 2 two-sided bands, or one plus a
    D/L or L/D band (D/U bands never count). 1 in_ztf / 2 in_pstarr: >= 2 one-sided bands of that kind and no
    two-sided band. Else -1, with the reason (REASONS)."""
    n_two = sum((cats[b] == 0).astype(int) for b in BANDS)
    n_z, n_p = sum((cats[b] == 1).astype(int) for b in BANDS), sum((cats[b] == 2).astype(int) for b in BANDS)
    if status is not None:                                                # one-sided bands whose undetected side is a measurement
        n_zl = sum(((cats[b] == 1) & (status[b][1] == 'L')).astype(int) for b in BANDS)
        n_pl = sum(((cats[b] == 2) & (status[b][0] == 'L')).astype(int) for b in BANDS)
    else:
        n_zl = n_pl = np.zeros(len(n_two), int)
    both_mixed = (n_two == 1) & (((n_zl >= 1) & (n_p == 0)) | ((n_pl >= 1) & (n_z == 0)))
    catalog = np.select([n_two >= 2, both_mixed, (n_two == 0) & (n_z >= 2) & (n_p == 0), (n_two == 0) & (n_p >= 2) & (n_z == 0)], [0, 0, 1, 2], -1).astype(np.int8)
    reason = np.select([catalog >= 0, n_measured < 2, n_two == 1, (n_z > 0) & (n_p > 0), n_z + n_p == 1],
                       ['', REASONS[0], REASONS[3], REASONS[4], REASONS[2]], REASONS[1])
    return catalog, reason


def completeness_limits(src: pd.DataFrame, cuts: Cuts = Cuts()) -> pd.DataFrame:
    """Adds `{b}_ztf_rec75_limit` and `{b}_ps1_rec75_limit` (`limit_col`): each survey's LIMIT_COMPLETENESS recovery
    magnitude at each object. ZTF's from its image's depth columns (`ztf_recovery_mag`); PS1's from the injection test
    of the band's deep stack (`ps1_limit`), NaN where there is none. `cuts` is unused."""
    cols = {}
    for b in BANDS:
        cols[limit_col('ps1', b)] = ps1_limit(src, b).astype(np.float32)
        cols[limit_col('ztf', b)] = ztf_recovery_mag(src[f'{b}_ztf_mag_5sigma'].values, src[f'{b}_ztf_gpctsig'].values, src[f'{b}_ztf_medpunc'].values).astype(np.float32)
    return _attach(src, cols)


def ps1_limit(src: pd.DataFrame, b: str) -> np.ndarray:
    """PS1's LIMIT_COMPLETENESS recovery magnitude in band b at each object: `{b}_ps1_rec75_limit` once
    `completeness_limits` has run, else read off the stack now (`ps1_stack.stack_recovery_mag`)."""
    if limit_col('ps1', b) in src:
        return src[limit_col('ps1', b)].values
    return ps1_stack.stack_recovery_mag(b, *ps1_stack_cell(src, b), LIMIT_COMPLETENESS)


def ps1_stack_cell(src: pd.DataFrame, b: str) -> Tuple[np.ndarray, np.ndarray]:
    """(projection cell, skycell) of the PS1 deep stack band b is judged in: the band row's (`{b}_ps1_projcell`,
    `{b}_ps1_skycell`) where the object has one, else the skycell whose core holds the position
    (`ps1_skycells.skycell_of`; -1 south of the tessellation)."""
    proj, cell = src[f'{b}_ps1_projcell'].values.astype(np.int64).copy(), src[f'{b}_ps1_skycell'].values.astype(np.int64).copy()
    need = proj < 0
    if need.any():
        proj[need], cell[need] = ps1_skycells.skycell_of(src.ra.values[need], src.dec.values[need])
    return proj, cell


def compared_magnitudes(src: pd.DataFrame, b: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(ZTF magnitude, error, PS1 magnitude, error) that band b compares, in the morphology's photometry. A limit side
    uses the survey's own sub-threshold measurement where brighter than the limit (`{b}_ztf_use_meas`,
    `{b}_ps1_use_forced`), else the limit with zero error."""
    cat = src[f'{b}_cat'].values
    z, z_err, _, _ = band_photometry(src, b, 'ztf'); p, p_err, _, _ = band_photometry(src, b, 'ps1')
    z_lim, p_lim = src[limit_col('ztf', b)].values, src[limit_col('ps1', b)].values
    z_meas, forced = src[f'{b}_ztf_use_meas'].values, src[f'{b}_ps1_use_forced'].values
    z_out = np.where(cat == 2, np.where(z_meas, z, z_lim), z)
    z_err_out = np.where(cat == 2, np.where(z_meas, z_err, 0.0), z_err)
    p_out = np.where(cat == 1, np.where(forced, p, p_lim), p)
    p_err_out = np.where(cat == 1, np.where(forced, p_err, 0.0), p_err)
    return z_out, z_err_out, p_out, p_err_out


def in_envelope_range(src: pd.DataFrame, b: str) -> np.ndarray:
    """Band b has no measurement brighter than BRIGHT_MAG_MIN, where the envelopes start: brighter, either survey is
    near saturation and there is no envelope to judge the band by. Both the PSF and the Kron magnitude of each side
    the band measures are tested; a side whose limit stands in is not a measurement and never too bright."""
    cat = src[f'{b}_cat'].values
    measured = {'ztf': (cat != 2) | src[f'{b}_ztf_use_meas'].values, 'ps1': (cat != 1) | src[f'{b}_ps1_use_forced'].values}
    bright = [measured[side] & (src[f'{b}_{side}_{kind}'].values < BRIGHT_MAG_MIN) for side in measured for kind in ('psf', 'kron')]
    return ~np.logical_or.reduce(bright)


def assign_catalogs(src: pd.DataFrame, cuts: Cuts = Cuts(), point: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Steps 2 and 3. Adds `point_source`, `{b}_extendedness`, `{b}_ztf_status`, `{b}_ps1_status`, `{b}_cat`, `catalog`,
    `catalog_reason` and `{b}_ztf_use_meas` / `{b}_ps1_use_forced`. An in_both object keeps its two-sided bands (and,
    with only one, its D/L bands); every band of a not-comparable object is dropped (-1). With `point`, the
    morphology is taken as given (`rejudge_forced`)."""
    src = completeness_limits(src, cuts)
    decided = point is not None
    point = np.asarray(point, bool) if decided else point_source(src)
    status = {b: band_status(src, b, point, cuts) for b in BANDS}
    raw = {b: comparison(z, p) for b, (z, p) in status.items()}
    n_measured = sum((ztf_detected(src, b, point) | src[f'{b}_ps1_meas'].values).astype(int) for b in BANDS)
    catalog, reason = object_catalog(raw, n_measured, status)
    n_two = sum((raw[b] == 0).astype(int) for b in BANDS)
    cols = {'catalog': catalog, 'catalog_reason': reason, 'point_source': point}
    for b, (z, p) in status.items():
        cat = raw[b].copy()
        keep_l = (n_two == 1) & (((cat == 1) & (p == 'L')) | ((cat == 2) & (z == 'L')))     # an in_both with one two-sided band keeps its D/L bands
        cat[(catalog == 0) & (cat > 0) & ~keep_l] = -1        # in_both: two-sided bands, plus D/L bands beside a single two-sided one
        cat[catalog < 0] = -1                                 # not comparable: nothing is compared
        (z_mag, *_), (p_mag, *_) = band_photometry(src, b, 'ztf', point), band_photometry(src, b, 'ps1', point)
        forced = (cat == 1) & (p == 'L') & np.isfinite(p_mag) & (p_mag < src[limit_col('ps1', b)].values)
        z_meas = (cat == 2) & (z == 'L') & np.isfinite(z_mag) & (z_mag < src[limit_col('ztf', b)].values)
        cols.update({
            f'{b}_ztf_status': z, f'{b}_ps1_status': p, f'{b}_cat': cat,
            f'{b}_extendedness': src[f'{b}_extendedness'].values if decided and f'{b}_extendedness' in src else extendedness(src, b),
            f'{b}_ztf_use_meas': z_meas, f'{b}_ps1_use_forced': forced,
        })
    return _attach(src, cols)


# ----------------------------------------------------------------------------------------------- population (Gaia)

# The population cut is still the DR3-tuned rule although DR4 is matched; every run warns of it.
GAIA_CUTS_PENDING = ('Gaia DR4 is matched, but the population cut still applies the DR3-tuned rule (5-sigma proper '
                     'motion above the Quaia limit, 5-sigma parallax); DR4-specific cuts are not implemented yet')


def gaia_pm_significance(src: pd.DataFrame) -> np.ndarray:
    """Total proper motion over its error, the errors of the two components propagated in quadrature:
    sigma_pm = sqrt((pmra sigma_pmra)^2 + (pmdec sigma_pmdec)^2) / pm. NaN without a Gaia match."""
    pmra, pmdec = src.gaia_pmra.values.astype(float), src.gaia_pmdec.values.astype(float)
    err = np.hypot(pmra * src.gaia_pmra_err.values, pmdec * src.gaia_pmdec_err.values) / np.hypot(pmra, pmdec)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.hypot(pmra, pmdec) / err


def quaia_pm_limit(g: np.ndarray) -> np.ndarray:
    """Proper motion (mas/yr) above which Quaia calls a source a star: 10^(0.4 (G - QUAIA_PM_G0)), 1 mas/yr at G = 18.25
    (Storey-Fisher et al. 2024, sec. III.1; the printed formula, not the looser value quoted in their text)."""
    return 10 ** (0.4 * (np.asarray(g, float) - QUAIA_PM_G0))


def gaia_population_ok(src: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """(no proper motion, no parallax); True without a Gaia match. A proper motion counts if significant at GAIA_NSIGMA
    and above `quaia_pm_limit` (a variable AGN on an extended host gets a small spurious motion); without a Gaia G the
    significance alone decides. A parallax counts at GAIA_NSIGMA."""
    warnings.warn(GAIA_CUTS_PENDING)
    pm = np.hypot(src.gaia_pmra.values.astype(float), src.gaia_pmdec.values.astype(float))
    g = src['gaia_g'].values.astype(float) if 'gaia_g' in src else np.full(len(src), np.nan)
    lim = quaia_pm_limit(g)
    large = np.where(np.isfinite(lim), pm > lim, True)
    return ~((gaia_pm_significance(src) >= GAIA_NSIGMA) & large), ~(src.gaia_parallax_over_error.values >= GAIA_NSIGMA)


# ----------------------------------------------------------------------------------------------- PS1 skycells

def ps1_skycell_bad(src: pd.DataFrame, b: Optional[str] = None) -> np.ndarray:
    """Band b's PS1 data (any band if None) come from one of MAST's mis-registered polar skycells. With a PS1 object,
    judged per band by the skycell its row came from; without one, bad if any skycell covering the position is."""
    has = src.ps1_idx.values >= 0
    out = np.zeros(len(src), bool)
    out[~has] = ps1_skycells.is_bad(src.ra.values[~has], src.dec.values[~has])
    codes = ps1_skycells.bad_codes()
    for band in ([b] if b else BANDS):
        code = 100 * src[f'{band}_ps1_projcell'].values.astype(np.int64) + src[f'{band}_ps1_skycell'].values.astype(np.int64)
        out[has] |= np.isin(code[has], codes)
    return out


# ----------------------------------------------------------------------------------------------- catalog checks and the sigma rule

GROUPS = {                                          # what each waterfall step decides, in pipeline order
    'structure': 'what is compared',
    'quality': 'is the data usable?',
    'comparison': 'does the band compare anything?',
    'confident': 'are we confident the object is real?',
    'population': 'is it from a population we want?',
    'interesting': 'is it interesting?',
    'best': 'is it among the best?',
}


@dataclass
class Waterfall:
    """One branch's record: the per-band keep-masks after each step (what `annotate_outcomes` reads), counted as objects
    still in and bands still in. The tables and flowcharts are `quality_table`, `catalog_table` and their flowcharts."""
    catalog: str
    steps: List[str] = field(default_factory=list)
    groups: List[str] = field(default_factory=list)                       # step -> its GROUPS key
    packed: List[Dict[str, np.ndarray]] = field(default_factory=list)     # step -> {band: rows still in, bit-packed}
    counts: List[Dict[str, int]] = field(default_factory=list)
    n_rows: int = 0

    def add(self, label: str, band_masks: Dict[str, np.ndarray], group: str = 'structure'):
        assert group in GROUPS, group
        self.n_rows = len(next(iter(band_masks.values())))
        self.steps.append(label)
        self.groups.append(group)
        self.packed.append({b: np.packbits(np.asarray(m, bool)) for b, m in band_masks.items()})
        m = {b: np.asarray(band_masks[b], bool) for b in BANDS}
        self.counts.append({'objects': int(np.count_nonzero(np.logical_or.reduce(list(m.values())))),
                            **{b: int(np.count_nonzero(m[b])) for b in BANDS}})

    def mask(self, i: int) -> Dict[str, np.ndarray]:
        """The per-band keep-masks after step i (an index into `steps`)."""
        return {b: np.unpackbits(p, count=self.n_rows).astype(bool) for b, p in self.packed[i].items()}

    @property
    def masks(self) -> List[Dict[str, np.ndarray]]:
        return [self.mask(i) for i in range(len(self.steps))]

    @property
    def stats(self) -> pd.DataFrame:
        """Objects left after each step, and the bands left in each."""
        return pd.DataFrame([{'group': g, 'step': s, **c} for g, s, c in zip(self.groups, self.steps, self.counts)],
                            columns=['group', 'step', 'objects', *BANDS])

    def dropped_by(self, label: str) -> Dict[str, np.ndarray]:
        i = self.steps.index(label)
        before, after = self.mask(i - 1), self.mask(i)
        return {b: before[b] & ~after[b] for b in BANDS}


def ztf_sharpness(src: pd.DataFrame) -> np.ndarray:
    """One DAOPhot sharpness per object, for diagnostics (the filter tests each band, `ztf_checks`): the inverse-variance
    mean over its ZTF detections, weighting each band by S/N^2 (DAOPhot gives no sharpness error; it scales as 1/S/N).
    NaN without a ZTF detection."""
    num = np.zeros(len(src)); den = np.zeros(len(src))
    for b in BANDS:
        sharp, snr = src[f'{b}_ztf_sharp'].values, src[f'{b}_ztf_snr'].values
        ok = ztf_detected(src, b) & np.isfinite(sharp) & (snr > 0)
        num[ok] += sharp[ok] * snr[ok] ** 2; den[ok] += snr[ok] ** 2
    return np.divide(num, den, out=np.full(len(src), np.nan), where=den > 0)


def real_checks(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """Object-wide checks that a `catalog` object is real, as (label, passes). in_ztf: an extended object's ZTF basin at
    most `in_ztf_basin_px_max`. in_pstarr: PS1's detection pass found it in >= PS1_MIN_STACK_DETECTIONS stacks
    (`ps1_stack_detections`), >= PS1_MIN_STACK_DETECTIONS_NO_ZTF without a ZTF match."""
    checks = []
    if catalog == 1 and cuts.in_ztf_basin_px_max is not None:              # a faint detection that owns a huge basin sits on light that is not its own
        checks.append((f'ZTF: segmentation basin <= {cuts.in_ztf_basin_px_max:g} px (extended)',
                       src.point_source.values | ~(ztf_basin_px(src) > cuts.in_ztf_basin_px_max)))
    if catalog == 2:                                                       # PS1's own detection pass, where nothing else vouches for the object
        n = ps1_stack_detections(src)
        checks.append((f'PS1: nStackDetections >= {PS1_MIN_STACK_DETECTIONS}', n >= PS1_MIN_STACK_DETECTIONS))
        checks.append((f'PS1: nStackDetections >= {PS1_MIN_STACK_DETECTIONS_NO_ZTF} without a ZTF match',
                       (src.ztf_idx.values >= 0) | (n >= PS1_MIN_STACK_DETECTIONS_NO_ZTF)))
    return checks


def ps1_stack_detections(src: pd.DataFrame) -> np.ndarray:
    """PS1's nStackDetections per object, summed over the distinct PS1 entries its detected bands (`{b}_ps1_status` 'D')
    come from. Entries that lend only forced or unusable bands add nothing."""
    ids = np.stack([np.where(src[f'{b}_ps1_status'].values == 'D', src[f'{b}_ps1_objid'].values, -1) for b in BANDS])
    first = np.stack([(ids[k] >= 0) & ~np.any(ids[:k] == ids[k], axis=0) for k in range(len(BANDS))])   # the first detected band of each distinct entry
    n = np.stack([ps1_stack.count(src[f'{b}_ps1_nStackDetections'].values, fill=0) for b in BANDS]).astype(int)   # a missing count adds nothing
    return (n * first).sum(axis=0)


def branch_band_checks(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> List[Tuple[str, Dict[str, np.ndarray]]]:
    """Per-band checks once an object has its catalog, as (label, {band: passes}); a failing band is dropped. in_ztf
    point sources: DAOPhot chi <= `in_ztf_chi_max` (above it, a shred of a galaxy). Every catalog: inside the
    envelopes' range (`in_envelope_range`). in_pstarr with `ztf_resolved`: no brighter neighbour ZTF would have
    merged it into (`annotate_blends`)."""
    checks = []
    if catalog == 1 and cuts.in_ztf_chi_max is not None:
        point = src.point_source.values
        checks.append((f'ZTF: DAOPhot chi <= {cuts.in_ztf_chi_max:g} (in_ztf point sources)',
                       {b: ~point | ~(src[f'{b}_ztf_chi'].values > cuts.in_ztf_chi_max) for b in BANDS}))
    checks.append((RANGE_STEP, {b: in_envelope_range(src, b) for b in BANDS}))
    if catalog == 2 and cuts.ztf_resolved:                                 # last: the waterfall credits it only with what the checks above let through
        checks.append((RESOLVED_STEP, {b: ~np.isfinite(src[f'{b}_ztf_blend_arcsec'].values) if f'{b}_ztf_blend_arcsec' in src
                                       else np.ones(len(src), bool) for b in BANDS}))
    return checks


def measured_sides_snr_ok(src: pd.DataFrame, b: str, snr_min: Optional[float] = None) -> np.ndarray:
    """Band b is compared (`{b}_cat` >= 0) and every side measured in that comparison, not a limit, has S/N >=
    `snr_min` (None: no S/N requirement beyond the comparison)."""
    cat = src[f'{b}_cat'].values
    if snr_min is None:
        return cat >= 0
    ztf_ok = ~np.isin(cat, (0, 1)) | (band_photometry(src, b, 'ztf')[2] >= snr_min)
    ps1_ok = ~np.isin(cat, (0, 2)) | (band_photometry(src, b, 'ps1')[2] >= snr_min)
    return (cat >= 0) & ztf_ok & ps1_ok


COMPARABLE = '>= 2 comparable bands of one kind'      # the step that ends the shared stage and starts the catalogs


def quality_steps(src: pd.DataFrame, point: np.ndarray, cuts: Cuts = Cuts()) -> List[Tuple[str, str, Dict[str, np.ndarray]]]:
    """The per-band steps every object goes through, as (group, label, {band: passes}): measured by either survey, both
    sides' quality checks, then whether the band is compared (`{b}_cat` >= 0)."""
    def per_band(group, checks_of):             # band -> [(label, passes)], the same labels in every band
        checks = {b: checks_of(b) for b in BANDS}
        return [(group, label, {b: checks[b][i][1] for b in BANDS}) for i, (label, _) in enumerate(checks[BANDS[0]])]
    start = per_band('structure', lambda b: [('measured by ZTF or PS1', ztf_detected(src, b, point) | src[f'{b}_ps1_meas'].values)])
    quality = per_band('quality', lambda b: ztf_checks(src, b, point, cuts) + ps1_checks(src, b, point, cuts))
    comparable = per_band('comparison', lambda b: [(COMPARABLE, src[f'{b}_cat'].values >= 0)])
    return start + quality + comparable


def quality_waterfall(src: pd.DataFrame, cuts: Cuts = Cuts()) -> Waterfall:
    """The shared stage as a waterfall over every object: measured, the quality steps, then comparable (the objects
    the catalogs start from). A per-band cut removes the band for every later step, and an object leaves as soon as
    fewer than two bands remain."""
    wf = Waterfall('all')
    m = {b: np.ones(len(src), bool) for b in BANDS}
    for i, (group, label, passes) in enumerate(quality_steps(src, src.point_source.values, cuts)):
        for b in BANDS:
            m[b] &= passes[b]
        alive = sum(m[b].astype(int) for b in BANDS) >= 2
        for b in BANDS:
            m[b] &= alive
        wf.add(f'>= 2 bands: {label}' if i == 0 else label, m, group)
    for b in BANDS:
        assert np.array_equal(m[b], (src.catalog.values >= 0) & (src[f'{b}_cat'].values >= 0)), f'{b}: the shared stage does not end at the comparable bands'
    return wf


def cut_bands(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts(), population: bool = True) -> Tuple[Waterfall, Dict[str, np.ndarray]]:
    """One catalog's chain up to the |sigma| cut, each check a waterfall step: `real_checks`, `branch_band_checks`, then
    (with `population`) `population_checks`. Returns (waterfall, {band: rows still in})."""
    name = CATALOG.get(catalog, NOT_COMPARABLE)
    wf = Waterfall(name)
    rows = src['catalog'].values == catalog
    m = {b: rows & (src[f'{b}_cat'].values >= 0) for b in BANDS}
    wf.add(COMPARABLE, m)
    for label, ok in [(label, {b: ok for b in BANDS}) for label, ok in real_checks(src, catalog, cuts)] + branch_band_checks(src, catalog, cuts):
        for b in BANDS:
            m[b] &= ok[b]
        alive = sum(m[b].astype(int) for b in BANDS) >= 2
        for b in BANDS:
            m[b] &= alive
        wf.add(label, m, 'confident')
    keep = alive.copy()
    for label, ok in (population_checks(src) if population else []):
        keep &= ok
        wf.add(label, {b: keep & m[b] for b in BANDS}, 'population')
    return wf, {b: keep & m[b] for b in BANDS}


def population_checks(src: pd.DataFrame) -> List[Tuple[str, np.ndarray]]:
    """Object-wide Gaia checks, (label, passes) in order (`gaia_population_ok`)."""
    pm_ok, plx_ok = gaia_population_ok(src)
    return [(f'Gaia: no proper motion at {GAIA_NSIGMA:.0f}σ', pm_ok), (f'Gaia: no parallax at {GAIA_NSIGMA:.0f}σ', plx_ok)]


RANGE_STEP = f'measured no brighter than {BRIGHT_MAG_MIN:g} mag (the envelopes\' bright edge)'
RESOLVED_STEP = 'ZTF: resolvable from every brighter matched neighbour'
SIGMA_STEP = f'|σ| > {SIGMA_BOUNDARY:.0f} in >= 2 bands'
SIGN_STEP = '... >= 2 of them the same sign'


def interesting_checks(src: pd.DataFrame, bands: Optional[Dict[str, np.ndarray]] = None) -> List[Tuple[str, np.ndarray]]:
    """The |sigma| checks over each object's compared bands (`{b}_cat` >= 0, or the rows of `bands` per band),
    (label, passes) in order; what `judge_bands` applies to the bands that reach it."""
    bands = {b: src[f'{b}_cat'].values >= 0 for b in BANDS} if bands is None else bands
    sig = {b: np.where(bands[b], src[f'{b}_sigma'].values, np.nan) for b in BANDS}
    n_big = sum((np.abs(sig[b]) > SIGMA_BOUNDARY).astype(int) for b in BANDS)
    pos = sum((sig[b] > SIGMA_BOUNDARY).astype(int) for b in BANDS)
    neg = sum((sig[b] < -SIGMA_BOUNDARY).astype(int) for b in BANDS)
    return [(SIGMA_STEP, n_big >= 2), (SIGN_STEP, np.maximum(pos, neg) >= 2)]


def judge_bands(src: pd.DataFrame, wf: Waterfall, reach: Dict[str, np.ndarray], cuts: Cuts = Cuts()) -> pd.DataFrame:
    """The |sigma| steps on the bands that reach them (`cut_bands`), then the `snr_keep` step on what passed, added to
    `wf`. Returns the candidates."""
    def sigma_steps(bands, keep, group, suffix=''):
        sig = {b: np.where(bands[b], src[f'{b}_sigma'].values, np.nan) for b in BANDS}
        big = {b: np.abs(sig[b]) > SIGMA_BOUNDARY for b in BANDS}
        keep = keep & (sum(big[b].astype(int) for b in BANDS) >= 2)
        wf.add(SIGMA_STEP + suffix, {b: keep & big[b] for b in BANDS}, group)
        pos = sum((sig[b] > SIGMA_BOUNDARY).astype(int) for b in BANDS)
        neg = sum((sig[b] < -SIGMA_BOUNDARY).astype(int) for b in BANDS)
        keep = keep & (np.maximum(pos, neg) >= 2)
        wf.add(SIGN_STEP + suffix, {b: keep & big[b] for b in BANDS}, group)
        return keep, big
    keep, big = sigma_steps(reach, np.logical_or.reduce(list(reach.values())), 'interesting')
    if cuts.snr_keep is not None:               # the best of the candidates: every measured side at this S/N
        strong = {b: keep & big[b] & measured_sides_snr_ok(src, b, cuts.snr_keep) for b in BANDS}
        wf.add(f'measured sides S/N >= {cuts.snr_keep:g}', strong, 'best')
        keep, big = sigma_steps(strong, keep, 'best', ' at that S/N')
    cand = src[keep].copy()
    cand['catalog'] = wf.catalog
    cand['n_big_dmag_bands'] = sum(big[b][keep].astype(int) for b in BANDS)
    return cand


def run_branch(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> Tuple[pd.DataFrame, Waterfall]:
    """One catalog's whole chain on a table that already has `{b}_sigma`. Returns (candidates, waterfall)."""
    wf, reach = cut_bands(src, catalog, cuts)
    return judge_bands(src, wf, reach, cuts), wf


# ----------------------------------------------------------------------------------------------- outcomes

KEPT = 'kept'


def annotate_outcomes(src: pd.DataFrame, waterfalls: Dict[str, 'Waterfall'], candidates: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The record of what happened to every object: `{b}_dropped_by`, the first step that dropped the band (KEPT if
    none: the shared stage's steps, then its catalog branch's), and `outcome`: 'candidate', 'not comparable: <reason>'
    for objects that never entered a branch, else 'dropped: <step>' at which fewer than two bands remained."""
    n = len(src)
    first = {b: np.full(n, -1, np.int32) for b in BANDS}             # step index of the first drop, per band (-1: kept)
    labels = []                                                        # index -> label, shared steps then branch steps
    def walk(wf: 'Waterfall', rows: np.ndarray, offset: int):
        alive = {b: rows & (first[b] < 0) for b in BANDS}              # a band dropped earlier stays dropped
        died_at = np.full(n, -1, np.int32)
        for i in range(len(wf.steps)):
            m = wf.mask(i)
            for b in BANDS:
                newly = alive[b] & ~m[b]
                first[b][newly] = offset + i
                alive[b] &= m[b]
            n_alive = sum(alive[b].astype(int) for b in BANDS)
            died_at[(died_at < 0) & rows & (n_alive < 2)] = offset + i
        return died_at
    labels += waterfalls['all'].steps
    walk(waterfalls['all'], np.ones(n, bool), 0)                       # per-band drops only: objects leave the shared stage as 'not comparable'
    died_branch = np.full(n, -1, np.int32)
    for name, wf in waterfalls.items():
        if name == 'all':
            continue
        rows = src.catalog.values == {v: k for k, v in CATALOG.items()}[wf.catalog]
        offset = len(labels); labels += wf.steps
        d = walk(wf, rows, offset)
        died_branch[rows] = d[rows]
    is_cand = np.zeros(n, bool)
    for cand in candidates.values():
        is_cand[src.index.get_indexer(cand.index)] = True
    label_of = lambda idx: np.where(idx < 0, KEPT, np.array(labels + [KEPT], dtype=object)[np.where(idx < 0, len(labels), idx)])
    reason = np.char.add('not comparable: ', src.catalog_reason.astype(str).values.astype(str))
    dropped = np.char.add('dropped: ', label_of(died_branch).astype(str))
    outcome = np.where(is_cand, 'candidate', np.where(src.catalog.values < 0, reason, dropped))
    cols = {f'{b}_dropped_by': pd.Categorical(label_of(first[b])) for b in BANDS}
    cols['outcome'] = pd.Categorical(outcome)
    return _attach(src, cols)
