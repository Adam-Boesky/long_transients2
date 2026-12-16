"""Filter one field for long-duration transients: ZTF deep-reference objects against the PS1 DR2 stack catalog.

Runs on the field tables from `Extracting.field_tables` (ZTF objects merged across g, r, i with our Kron photometry,
matched to the deduplicated PS1 catalog at 1"). Every object is a row (a ZTF object with its PS1 match, if any, or an
unmatched PS1 object), and every band of it is judged in the same order, each step tagged with its purpose (GROUPS;
`Waterfall.groups`; tables `quality_table`, `sort_table`, `catalog_table`; flowcharts `quality_flowchart`,
`catalog_flowchart`):

  1. quality (`usable_sides`): each survey's side of the band passes its quality checks or is X, unusable for a
     measurement or a limit. ZTF (`ztf_checks`): the object its own peak (`ztf_own_peak`: matched to PS1 or kept by the
     builder's culling, not a peak on a brighter object's light, which psphot drops), outside every Gaia G < BRIGHT_STAR_G_MAX (13.5) star's mask (the circle `bright_star_radius`
     and eight diffraction-spike strips `spike_length`, measured on ZTF's images), the image covers the
     position, DAOPhot flags = 0, for point sources DAOPhot chi <= `ztf_chi_max` and, where detected at S/N >= SNR_MIN, |sharp| <= `sharp_max`,
     NAN_RADIUS_PX clear of masked pixels (at the detection, or at the PS1 position for a non-detection) and, for
     extended objects, a ZTF Kron magnitude where the PSF S/N is at least SNR_MIN and a Kron aperture at most
     `kron_masked_max` masked (other basins, bad pixels). PS1 (`ps1_checks`): not one of MAST's mis-registered polar
     skycells (`ps1_skycells`; with or without a PS1 object); without a PS1 object, the DR2 catalog covering the
     position (MAST's missing-data boxes, its Dec -30 cut) and some PS1 object measured in the band within
     1' (its stack reaches the position; `field_tables.ps1_neighbourhood`); with one, per band: at least `ps1_min_nframes` stack input
     frames (PS1 runs its mixture-model outlier rejection only with more than 6 inputs, Waters et al. 2020), residual
     sky at most `ps1_sky_max`, none of the DEFECT / PEAK_ON_SPIKE / ON_SPIKE / ON_STARCORE / ON_BURNTOOL / SATSTAR /
     SATSTAR_PROFILE flags (PS1_BAND_FLAGS), a measurement in the band (forced photometry counts), for an extended
     object detected at PSF S/N >= SNR_MIN a Kron magnitude (`band_photometry`, the photometry it is judged by; a
     fainter one without a Kron is sub-threshold and its limit stands in), psfQfPerfect >
     PSF_QF_MIN, for point sources PSF-fit reduced chi^2 (psfChiSq) <= `ps1_chisq_max`, where PS1 detected the object
     in the band its entry neither BAD_STACK nor SUSPECT_STACK (PS1_ENTRY_FLAGS) and, with `ps1_require_primary`, a stack row
     from the primary skycell of the band's PS1 entry and, for a detection, the band measured on the primary stack
     (infoFlag3 STACK_PRIMARY);
  2. detection (`detection_status`): on a usable side, D a measurement at S/N >= SNR_MIN, L one below it (a ZTF
     detection under SNR_MIN, a PS1 measurement, forced fluxes <= 0 included), U nothing measured (no ZTF detection, no
     PS1 object): the survey's limit stands in. The measurement, its S/N and everything after it are the photometry
     the object's morphology commits it to (`band_photometry`, `point_source`: PSF for a point source, Kron for an
     extended object; the other kind is never read again);
  3. comparison and sorting: `COMPARISON` maps the (ZTF, PS1) pair to what the band compares, `{b}_cat`: 0 ZTF
     against PS1 (D, D); 1 ZTF against the PS1 limit (D with L or U; a forced PS1 measurement brighter than the limit
     is used instead); 2 PS1 against the ZTF limit (L or U with D); -1 nothing (an X, or neither side D). The object's
     catalog (`object_catalog`) is the kind its bands carry: at least two two-sided bands -> `in_both` (its one-sided
     bands are dropped), or one two-sided band with at least one D/L band (the undetected side still a measurement:
     the forced flux stands in where brighter than the limit, else the limit; a D/U band says
     the survey has no object there, which can be a catalog miss, and is dropped) -> `in_both`; else at least two
     one-sided bands all of one kind and no two-sided band -> `in_ztf` / `in_pstarr`; anything else is not comparable
     (-1, `catalog_reason`) and leaves here. Each survey's limit is the magnitude at which it recovers
     a fraction LIMIT_COMPLETENESS of point sources (`completeness_limits`). ZTF's follows from its image
     (`ztf_recovery_mag`: the catalog's 5-sigma depth and the ratio of the real to the modelled pixel noise, from the
     builder's depth columns). PS1's is read off its own injection-recovery test of the deep stack the band is judged
     in (`ps1_stack.stack_recovery_mag`: the band row's skycell, else the skycell holding the position); it is NaN
     where no stack exists in the band or its recovery never reaches LIMIT_COMPLETENESS (survey edge, crowding), and
     such a band is uncovered by PS1 (`ps1_checks`): without a PS1 detection in it nothing is compared;
  4. confident (`real_checks`, object-wide): for in_pstarr, PS1's own detection
     pass found the object in >= PS1_MIN_STACK_DETECTIONS stacks, >= PS1_MIN_STACK_DETECTIONS_NO_ZTF where the object
     has no ZTF match, counted over the PS1 entries its detected bands come from (`ps1_stack_detections`); for an extended in_ztf object, optionally a ZTF segmentation basin of at most `in_ztf_basin_px_max` pixels
     in every band (`ztf_basin_px`: a faint detection owning more is on light that is not its own, a streak, a trail
     or scattered light);
     then per band (`branch_band_checks`): for an in_ztf point source, where ZTF alone vouches for the object, a
     DAOPhot chi within `in_ztf_chi_max` (ZTF's point-source locus; a ZTF-only object outside it is a DAOPhot shred of
     a galaxy's light, which ALLSTAR subtracts only as a PSF at the galaxy's centre), for every catalog the band
     inside the envelopes' range (`in_envelope_range`), and last, for in_pstarr with `ztf_resolved`, ZTF able to
     show the object as its own peak (`annotate_blends`): no object matched in both surveys and at least as bright
     close enough that, at the image's FWHM (the larger of the header's and its ePSF's width along the pair), the
     pair's summed profile has no dip (`resolvable_dmag`; a PS1-only object there is a piece of the neighbour's
     light or merged into it);
  5. population: no Gaia proper motion or parallax at 5 sigma;
  6. calibrate, once, from what survives 4 in every catalog (the Gaia checks of 5 do not apply to the envelope sample:
     they remove nearly every bright point source, which the envelopes need): the limits above and, per band, one KDE envelope
     per morphology (MORPHOLOGIES: point sources' PSF dmag, extended objects' Kron dmag; `kde_envelopes` from each
     population's two-sided bands, optionally clipped of outliers first, `clip_envelope_sample`: beyond
     `envelope_clip_mad` MAD-sigma of the rolling median of dmag, measured on the envelope's own windows). One envelope for both
     would be as narrow as the point sources that dominate it while a Kron dmag scatters several times more at the
     faint end, so ordinary faint galaxies would reach 3 sigma and the clipping would throw their own tail out of the
     sample. A row of the envelope with fewer than ENVELOPE_MIN_PER_ROW objects is not measured and takes the nearest
     measured row; fainter than ENVELOPE_MONOTONE_FROM each +-1, 2, 3 sigma edge of a row is the most extreme value of
     that edge in it or any brighter row (`widen_faint_rows`);
  7. interesting: sigma of every compared band against the envelope of the object's morphology (`annotate_sigma`; a limit band is clipped to the
     direction its limit supports), |sigma| > SIGMA_BOUNDARY in at least two bands, at least two of them of the same
     sign; optionally (`snr_keep`, off by default) each measured side of a kept band at that S/N, the rule re-checked.
     Off, every candidate carries its per-band S/N and the website applies the threshold.

A dropped band stays dropped, and an object leaves as soon as fewer than two bands remain. Every object's record of
what happened to it is `{b}_dropped_by` and `outcome` (`annotate_outcomes`; `explain` reads them back by position).

Morphology is one decision per object: per band, the excess of PSF - Kron over PSF_KRON_CUT in units of each catalog's
error, combined by inverse variance over the two catalogs; extended when that exceeds PSF_KRON_NSIGMA in >= 2 measured
bands and, on its own, each survey that measures both magnitudes in some band also finds the object extended (above
PSF_KRON_VOTE_NSIGMA in >= 2 of its measured bands): one survey's excess cannot outvote the other's point source. A
catalog's band fainter than PSF_KRON_MAG_MAX in PSF counts as a point-source measurement (excess capped at 0).
dmag = ZTF - PS1 uses PSF magnitudes for point sources and Kron magnitudes for extended ones. Why not PSF for galaxies:
a PSF fit recovers only the part of a galaxy that looks like the PSF, C_psf/C_tot = 1 / (1 + (alpha_g /
alpha_psf)^2 / 2) for Gaussian galaxy and PSF widths (Slater, Ivezic & Lupton 2020, AJ, arXiv:1912.08210, sec. III.3
eq. 35), so the same galaxy is brighter in ZTF's ~2" PSF than in PS1's ~1.1" one; Kron apertures scale with the object,
not the seeing.

The optional cuts are a `Cuts` (defaults: the full pipeline; `NO_CUTS`: none of them), passed through `filter_field`,
`filter_prepared`, `assign_catalogs`, `cut_bands` and `run_branch`. Everything is a function of a pandas frame; the
only state is the `Waterfall` record each catalog returns, from which the outcomes are derived.
"""
import os
import warnings
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple, Iterable, Union

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u
from scipy.spatial import cKDTree
from scipy.stats import norm
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from Extracting.field_tables import BANDS, field_dir
from Extracting.utils import chord, chord_to_arcsec, get_data_path, sky_xyz
from source_db.constants import SIGMA_CAP
from Extracting import ps1_stack, ps1_skycells

CATALOG = {0: 'in_both', 1: 'in_ztf', 2: 'in_pstarr'}
NOT_COMPARABLE = 'not comparable'   # objects with no catalog (-1): fewer than two comparable bands, or of mixed kinds
REASONS = ('fewer than two measured bands', 'no comparable band', 'one comparable band', 'one two-sided band', 'mixed one-sided kinds')
SNR_MIN = 5.0                   # sorts each side into detected (D) or not (L): sets catalogs and comparisons
SIGMA_BOUNDARY = 3.0
PSF_KRON_CUT = 0.05             # literature point/extended cut on PSF - Kron (Chambers et al. 2016)
PSF_KRON_NSIGMA = 5.0           # extended if the combined excess over the cut exceeds this many sigma (PS1's Kron errors
                                # leave out correlated noise, ~2-3x too small in faint stacks)
PSF_KRON_VOTE_NSIGMA = 3.0      # ... and each survey measuring both magnitudes finds its own excess above this
                                # error-scaled precedents: PS1 IPP wiki StarGalaxySeparation (Schlafly & Magnier), (Kron - PSF - offset) / sigma;
                                # Koposov et al. 2015, ApJ 805, 130 (DES), |spread_model| < 0.003 + spreaderr_model
PSF_KRON_MAG_MAX = 21.0         # fainter in a catalog's band PSF, that band can only look point-like: the PSF - Kron cut
                                # is unreliable faintward of i ~ 21 (Chambers et al. 2016 sec. 6.3; Tachibana & Miller 2018)
MORPHOLOGIES = ('point', 'extended')   # the populations with their own dmag envelopes (`morphology`)
BRIGHT_MAG_MIN = 15.0           # the envelopes' bright edge: a band with a measurement brighter than this is not compared (`in_envelope_range`). ZTF saturates at 12.5-13.2 mag per exposure, PS1's stacks near 13-14
NAN_RADIUS_PX = 5               # a ZTF measurement or limit this close to a masked ZTF pixel is untrustworthy
GAIA_MATCH_ARCSEC = 1.5          # the site's association radius (source_db.constants.MATCH_RADIUS_ARCSEC); 5" let a moving star's
                                # neighbours be called stars, and on field 860 nothing is matched between 1 and 2"
GAIA_NSIGMA = 5.0               # proper motion or parallax at this significance: a Galactic star
QUAIA_PM_G0 = 18.25             # proper motion must also exceed 10^(0.4 (G - QUAIA_PM_G0)) mas/yr: Quaia's star cut,
                                # Storey-Fisher et al. 2024, ApJ 964, 69, section 3.1 (arXiv:2306.17749)
GAIA_OBS_EPOCH = 2021.0          # epoch of the ZTF positions: Gaia sources are moved here to meet a ZTF object or to mask a ZTF image
PS1_EPOCH = 2012.5               # epoch of a PS1 position without a stack epoch of its own (the 3pi survey ran 2010-2014)
GAIA_CANDIDATES = 4              # Gaia sources tried, at its own epoch, for each PS1-only object
BAD_STACK, SUSPECT_STACK = 128, 64                        # qualityFlag
DEFECT, PEAK_ON_SPIKE, SATSTAR = 2048, 1 << 29, 128        # infoFlag
ON_SPIKE, ON_STARCORE, ON_BURNTOOL, SATSTAR_PROFILE = 8, 16, 32, 4096   # infoFlag2
PSF_QF_MIN = 0.85               # PS1 psfQfPerfect: PSF-weighted unmasked fraction (Magnier et al. 2020 'generous' threshold)
PS1_MIN_STACK_DETECTIONS = 2    # where PS1's side is a measurement (in_both, in_pstarr): PS1 detected the object in at least this many stacks
PS1_MIN_STACK_DETECTIONS_NO_ZTF = 2   # ... for an in_pstarr object with no ZTF match, where PS1 alone vouches for it. Was 4 (real sources: one per band);
                                      # 2 since 2026-12-16 as a trial for the pilot rerun, which makes this the same bar as the one above
BRIGHT_STAR_G_MAX = 13.5        # Gaia stars brighter than this get a mask circle and spike strips (ZTF saturates at ~12.5-13.2 mag per exposure, ZSDS section 11)
SELF_ARCSEC = 1.0               # a mask star this close to an object is the object itself
SPIKE_PA = (0.0, 30.0, 90.0, 150.0, 180.0, 210.0, 270.0, 330.0)   # ZTF diffraction spikes: angles (deg, through E) of the eight arms from the detector columns (`ztf_columns`)
SPIKE_WIDTH_ARCSEC = 4.0        # full width of a spike strip (12" before 2026-11-28: ZTF spikes are ~2-3" wide)
SPIKE_L16, SPIKE_GROWTH = 12.5, 1.41   # arm length = SPIKE_L16 * SPIKE_GROWTH ** (16 - G) (`spike_length`): ~95% of the arms measured on field 860 end inside it
BLEED_L16, BLEED_GROWTH = 5.6, 1.9     # the same for the bleed trail, the column arm on the readout side (`ztf_columns`): ~90% of the measured trails
STAR_R16, STAR_R_GROWTH = 850.0 * 1.4 ** -16, 1.5   # mask circle R = STAR_R16 * STAR_R_GROWTH ** (16 - G): 3.85" at G = 16 (`bright_star_radius`)
ENVELOPE_MAG_GRID = np.arange(BRIGHT_MAG_MIN, 24, 0.25)   # the envelope rows (mean magnitude); each row's window is +-ENVELOPE_HALF_WINDOW
ENVELOPE_HALF_WINDOW = 0.5      # mag: a row's sample is every object within this of its magnitude (a top-hat window)
LIMIT_COMPLETENESS = 0.75       # a survey's limit is the magnitude at which it recovers this fraction of point sources (75%: on field 860 PS1 sources there are still visible in binned stamps and ZTF sees 78% of them)
REC_LIMIT_COL = f'rec{round(100 * LIMIT_COMPLETENESS)}_limit'   # the limit columns' suffix, `limit_col`: {b}_ztf_rec75_limit
ENVELOPE_MONOTONE_FROM = 20.0   # fainter than this, no envelope edge comes in from where a brighter row had it
ENVELOPE_MIN_PER_ROW = 50       # an envelope row with fewer objects is not measured: it takes the nearest measured row
ERR_FLOOR_MAG = 0.01            # calibration floor per survey (PS1 ubercal, zubercal: ~1%), added in quadrature
MAG_SNR = 2.5 / np.log(10)      # S/N of a magnitude with error e is MAG_SNR / e (Kron magnitudes carry no flux S/N of their own)
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))   # of a Gaussian
RESOLVE_SEARCH_FWHM = 2.5       # ZTF neighbours are searched this many FWHM around an object ZTF did not detect: farther out the pair shows a
                                # dip (`resolvable_dmag`) unless the neighbour is > 13.9 mag brighter (Notebooks/resolvability_cut)


@dataclass(frozen=True)
class Cuts:
    """The optional cuts of the pipeline. The defaults are the full pipeline; None (or False) turns a cut off."""
    bright_star_mask: bool = True             # a ZTF side inside a Gaia G < BRIGHT_STAR_G_MAX star's mask circle or spike strips is X
    ztf_chi_max: Optional[float] = 6.0        # a ZTF detection whose DAOPhot chi exceeds this is X (ZTF recommends chi > 4 as bad for single epochs)
    ps1_chisq_max: Optional[float] = 36.0     # a PS1 band whose PSF-fit reduced chi^2 exceeds this is X (ztf_chi_max squared: DAOPhot chi ~ sqrt(chi^2_nu))
    chi_point_only: bool = True               # ... both for point sources only: a PSF fit to an extended object fails by nature
    kron_masked_max: Optional[float] = 0.10   # an extended object's ZTF band whose Kron aperture is more than this masked is X (SExtractor FLAGS bit 1 uses 10%)
    ps1_require_primary: bool = True          # a PS1 object with no stack row in its primary skycell is X, and so is a PS1 detection whose band was not measured on the primary stack
    sharp_max: Optional[float] = 0.5          # a ZTF detection at S/N >= SNR_MIN whose DAOPhot |sharp| exceeds this is X (ZSDS: -0.5 <~ sharp <~ 0.5 for a point source)
    sharp_point_only: bool = True             # ... point sources only: extended objects are broad by nature
    in_ztf_chi_max: Optional[float] = 2.5     # an in_ztf point source's ZTF band whose DAOPhot chi exceeds this is dropped: ZTF alone vouches for it, so its fit must be a point source's (ZSDS: chi <~ 1.5)
    ps1_sky_max: Optional[float] = 1e-7       # a PS1 band with residual sky above this (Jy/arcsec^2) is untrustworthy
    ps1_min_nframes: Optional[int] = 4        # a PS1 band from a stack of fewer input frames is untrustworthy
    in_ztf_basin_px_max: Optional[float] = 150   # drop extended in_ztf objects whose ZTF segmentation basin is larger than this (pixels) in some band: field 860's 99th percentile is 150-190 px, its ZTF-only streaks and scattered-light peaks own 145-2,000
    ztf_resolved: bool = True                 # an in_pstarr band ZTF could not have shown as its own peak beside a brighter object matched in both surveys is dropped (`annotate_blends`; replaced the flat `isolation_arcsec` on 2026-12-10)
    snr_keep: Optional[float] = None          # optional last step: a candidate's band needs this S/N on every side it measures (off: the site filters on S/N)
    envelope_clip_mad: Optional[float] = 5.0  # envelope sample clipped at this many MAD-sigma of its rolling median (the envelope's own windows)
    ztf_forced: bool = True                   # `filter_field`: forced ZTF PSF photometry of the in_pstarr candidates, then re-sorted and re-judged (`rejudge_forced`)

    def replace(self, **changes) -> 'Cuts':
        return replace(self, **changes)


NO_CUTS = Cuts(bright_star_mask=False, ztf_chi_max=None, ps1_chisq_max=None, kron_masked_max=None, ps1_require_primary=False, sharp_max=None, sharp_point_only=False, in_ztf_chi_max=None, ps1_sky_max=None, ps1_min_nframes=None, ztf_resolved=False,
               in_ztf_basin_px_max=None, snr_keep=None, envelope_clip_mad=None, ztf_forced=False)


# ----------------------------------------------------------------------------------------------- loading

def load_merged(field_id: int, data_dir: Optional[str] = None) -> pd.DataFrame:
    """The field's merged table (`field_tables.merge_tables`), with the ERR_FLOOR_MAG calibration floor added to every
    error and S/N, and `{b}_ps1_meas` (a finite flux with a positive error, forced included) and `{b}_ps1_snr`."""
    src = pd.read_parquet(os.path.join(field_dir(field_id, data_dir), 'merged.parquet'))
    cols = {}
    for b in BANDS:
        cols[f'{b}_ztf_psf_err'] = floor_err(src[f'{b}_ztf_psf_err'].values)
        cols[f'{b}_ztf_kron_err'] = floor_err(src[f'{b}_ztf_kron_err'].values)
        cols[f'{b}_ztf_snr'] = floor_snr(src[f'{b}_ztf_snr'].values)
        cols[f'{b}_ps1_psf_err'] = floor_err(src[f'{b}_ps1_psf_err'].values)
        cols[f'{b}_ps1_kron_err'] = floor_err(src[f'{b}_ps1_kron_err'].values)
        flux = src[f'{b}_ps1_flux'].values
        err = floor_flux_err(flux, src[f'{b}_ps1_flux_err'].values)
        cols[f'{b}_ps1_flux_err'] = err
        meas = np.isfinite(flux) & (err > 0)
        cols[f'{b}_ps1_meas'] = meas
        cols[f'{b}_ps1_snr'] = np.where(meas, flux / np.where(err > 0, err, 1.0), np.nan)
    return _attach(src, cols)


# PS1 per-band flags that make a band's PS1 measurement untrustworthy, in flowchart order: (label, column, bit)
PS1_BAND_FLAGS = [
    ('PS1: not DEFECT', 'infoFlag', DEFECT),
    ('PS1: not PEAK_ON_SPIKE', 'infoFlag', PEAK_ON_SPIKE),
    ('PS1: not ON_SPIKE', 'infoFlag2', ON_SPIKE),
    ('PS1: not ON_STARCORE', 'infoFlag2', ON_STARCORE),
    ('PS1: not ON_BURNTOOL', 'infoFlag2', ON_BURNTOOL),
    ('PS1: not SATSTAR', 'infoFlag', SATSTAR),
    ('PS1: not SATSTAR_PROFILE', 'infoFlag2', SATSTAR_PROFILE),
]
# qualityFlag bits of the PS1 entry a band comes from that make the band's PS1 detection unusable: (label, bit)
PS1_ENTRY_FLAGS = [('PS1: not BAD_STACK', BAD_STACK),           # <= 1 good or suspect stack measurement
                   ('PS1: not SUSPECT_STACK', SUSPECT_STACK)]   # <= 1 good one
# ----------------------------------------------------------------------------------------------- object table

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
    """The magnitude at which a ZTF reference image detects a fraction `completeness` of point sources at S/N >= `snr_min`,
    from the builder's depth columns: `m5`, the catalog's 5-sigma depth (median magnitude at 4.5 <= S/N <= 5.5), and
    eta = `gpctsig` / `medpunc`, the image's real pixel scatter over the pipeline's modelled uncertainty (the catalog's
    S/N overstates the true S/N by eta, since coadding correlates the noise the model leaves independent). A source of
    true flux f at the threshold flux f_t has catalog S/N normal about snr_min * f / f_t with width eta, so
    P(S/N >= snr_min) = Phi[(snr_min / eta)(f / f_t - 1)] and the completeness-p magnitude is
    m_t - 2.5 log10(1 + z_p eta / snr_min), z_p = Phi^-1(p), with m_t = m5 + 2.5 log10(5 / snr_min). NaN where the
    columns are, or where the requested completeness is not reached at any flux. Notebooks/recovery_completeness.ipynb
    derives and checks this."""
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
    """One morphology per object: extended when `extendedness` exceeds PSF_KRON_NSIGMA in >= 2 of the measured bands
    (in the one band if only one is measured) and each survey agrees on its own: `survey_extendedness` above
    PSF_KRON_VOTE_NSIGMA in >= 2 of the bands where it measures both magnitudes (in the one band if it measures one). A
    survey that measures neither in any band has no say. Else a point source."""
    extended = _over_in_two_bands(np.array([extendedness(src, b) for b in BANDS]), PSF_KRON_NSIGMA)
    for side in ('ps1', 'ztf'):
        S = np.array([survey_extendedness(src, b, side) for b in BANDS])
        extended &= ~np.isfinite(S).any(axis=0) | _over_in_two_bands(S, PSF_KRON_VOTE_NSIGMA)
    return ~extended


def band_photometry(src: pd.DataFrame, b: str, side: str, point: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(magnitude, error, S/N, measured) of band b on one side ('ztf' or 'ps1') in the photometry the object's
    morphology commits it to: PSF for a point source, Kron for an extended object (`point`, else the `point_source`
    column). Everything after the morphology reads photometry through here and never the other kind. The S/N is the
    catalog's own for PSF (DAOPhot's `snr`; PS1's flux over its error, forced fluxes included, so it can be <= 0) and
    MAG_SNR / error for Kron. `measured`: the side has that photometry (a point source on the PS1 side: any flux
    measurement, a forced flux <= 0 included, so it still counts as sub-threshold). An extended object without a Kron
    has no measurement on that side: where its PSF S/N is under SNR_MIN that is a sub-threshold source and the limit
    stands in (`detection_status` L); where the PSF says a significant source is there, the side is unusable
    (`ztf_checks`, `ps1_checks`: it cannot be judged, and is not a non-detection either)."""
    point = src.point_source.values if point is None else np.asarray(point, bool)
    psf, psf_err = src[f'{b}_{side}_psf'].values, src[f'{b}_{side}_psf_err'].values
    kron, kron_err = src[f'{b}_{side}_kron'].values, src[f'{b}_{side}_kron_err'].values
    psf_measured = src[f'{b}_ps1_meas'].values if side == 'ps1' else np.isfinite(psf)
    kron_measured = np.isfinite(kron) & (kron_err > 0)
    mag, err = np.where(point, psf, kron), np.where(point, psf_err, kron_err)
    snr = np.where(point, src[f'{b}_{side}_snr'].values, MAG_SNR / np.where(kron_err > 0, kron_err, np.nan))
    measured = np.where(point, psf_measured, kron_measured)
    return mag, err, np.where(measured, snr, np.nan), measured


# ----------------------------------------------------------------------------------------------- trust, detection, catalogs

def ztf_detected(src: pd.DataFrame, b: str, point: Optional[np.ndarray] = None) -> np.ndarray:
    """ZTF measured the object in band b: its DAOPhot catalog has it (a ZTF magnitude there), or, for an extended
    object (`point`, else the `point_source` column), the builder measured a Kron at its position (`{b}_ztf_kron_seeded`:
    a PS1-matched object ZTF detected in another band). A point source is judged on PSF, which a seeded Kron is not."""
    det = np.isfinite(src[f'{b}_ztf_psf'].values)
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
    """ZTF's side of band b, (label, passes) in order. A detection is judged where it was measured; a non-detection
    stands for the reference image's limit at the PS1 position, so it needs the image and valid pixels there (without
    a PS1 object it has nothing to be compared with, and only coverage is checked). First the object its own peak
    (`ztf_own_peak`): one on a brighter object's light is no object, and nothing of it is compared. With
    `cuts.bright_star_mask`, then the position outside every bright star's mask: ZTF's data there (detections, limits) belong to the star's
    halo or spikes. PS1 judges its own side near stars with its spike and star-core flags (`ps1_checks`). With `cuts.ztf_chi_max`, a detection's DAOPhot chi
    (PSF-fit residual RMS over the expected) at most that, for point sources only with `cuts.chi_point_only`: above it
    the PSF fit failed (blends, bleed columns). With `cuts.sharp_max`, a detection at S/N >= SNR_MIN no broader or
    narrower than the PSF by more than that (|sharp|, the observed FWHM^2 minus the PSF's: > 0 extended, < 0 a
    cosmic ray or hard edge; below SNR_MIN it is noise), for point sources only with `cuts.sharp_point_only`. Last, an extended object detected at PSF S/N >= SNR_MIN has a Kron
    magnitude (`band_photometry`), the magnitude it is judged by (a fainter one without a Kron is a sub-threshold
    source and its limit stands in), and, with `cuts.kron_masked_max`, a Kron aperture at most that fraction masked
    (other objects' basins, bad pixels): beyond it the Kron flux is mostly a guess."""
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
    """PS1's side of band b, (label, passes) in order; without a PS1 object only the four coverage checks apply
    (skycell, catalog, objects nearby, stack depth) and the PS1 limit stands in. First the band's row not from one of MAST's mis-registered polar skycells (`annotate_skycells`;
    PS1 invalidated every magnitude there, and the detections and fluxes come from the same bad stacks, so a
    measurement from one is unusable and a missing PS1 object in one says nothing), and the position not in one of
    DR2's missing-catalog regions when there is no PS1 object (`annotate_skycells`), and, again without a PS1 object,
    the band's stack reaching the position (`{b}_ps1_covered`: a PS1 object measured in the band within
    1', `field_tables.ps1_neighbourhood`; otherwise its limit cannot stand in), and, unless PS1 detected the object
    in the band, the band's deep stack recovering LIMIT_COMPLETENESS of injected sources at some magnitude
    (`ps1_limit` finite: no stack in the band, or one that never reaches it, a partly exposed cell on the survey edge
    or a crowded one in the Galactic plane, gives nothing a limit could stand in for). With `cuts.ps1_sky_max`, then a
    residual sky at most that (a band without a sky value passes); with
    `cuts.ps1_min_nframes`, then a stack of at least that many input frames (nFrames 0, no stack input, and PS1's MISSING, no measurement, fail);
    PS1's integer flags and counts are read through `ps1_stack.flag_set` / `ps1_stack.count`, so a MISSING value sets no flag;
    then, with `cuts.ps1_chisq_max`, a PSF-fit reduced
    chi^2 at most that (a band without one passes; point sources only with `cuts.chi_point_only`); where PS1
    detected the object in the band (S/N >= SNR_MIN), the PS1 entry the band comes from (`{b}_ps1_qualityFlag`)
    neither BAD_STACK nor SUSPECT_STACK (PS1_ENTRY_FLAGS: at most one good stack measurement), so a band taken from an
    entry PS1 barely measured is not a detection; a sub-threshold or missing PS1 side is not judged by it, as there the
    flag only says the object is faint in PS1 (judging every band, on field 860 it made PS1 unusable for ~230k
    ZTF-detected objects, the faint-in-PS1 brightenings among them); last, with
    `cuts.ps1_require_primary`, the band's PS1 entry having a stack row in its primary skycell (`{b}_ps1_n_primary_rows`, rows with
    infoFlag3 STACK_PRIMARY): PS1 notes an object can be missed in its primary skycell and appear only in a
    neighbour's overlap; standard primary-only selections drop these, and at 18-21 mag in field 860 they are mostly
    stack artifacts (no single-epoch detections, implausible colours, nothing in ZTF). With it too, where PS1 detected
    the object in the band, that band's own measurement carries STACK_PRIMARY (`{b}_ps1_infoFlag3`): an entry can have
    a primary row while the band's detection comes from another stack image of the same sky (in the 24 follow-up
    fields always the same skycell, PS1's primary image recording nothing there), and at PSF 18-21 85-91% of such
    detections are never seen in a single exposure (0.2-0.6% of PS1's bands field-wide, 14% of the in_pstarr
    candidates' before this check). PS1 calls the flag geometric and states nothing about reliability, so this is an
    empirical check."""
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
    """Step 2, detection: (ZTF, PS1) status of band b per object, what each survey has there in the photometry the
    morphology commits it to (`band_photometry`): 'D' a measurement at S/N >= SNR_MIN, 'L' a measurement below it (a
    ZTF detection under SNR_MIN, a PS1 measurement, forced fluxes included), 'U' nothing measured (no ZTF detection,
    or no PS1 object): the survey's limit stands in."""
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
    """(catalog, reason) from the kind of comparison each band carries (`comparison`): 0 in_both with at least two
    two-sided bands (its one-sided bands are dropped), or with one two-sided band and at least one band whose
    undetected side is still a measurement (`status` (ZTF, PS1) per band: D/L or L/D, the survey measured the
    position; a D/U or U/D band says the survey has no object there, which can be a catalog miss, and never counts);
    1 in_ztf / 2 in_pstarr with at least two one-sided bands all of that kind and no two-sided band; else -1 (not
    comparable) with the reason (REASONS): fewer than two measured bands, no comparable band, one comparable band,
    one two-sided band, or one-sided bands of mixed kinds."""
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
    """`{b}_ztf_rec75_limit` and `{b}_ps1_rec75_limit` (`limit_col`; the 75 follows LIMIT_COMPLETENESS): each survey's
    magnitude of LIMIT_COMPLETENESS recovery in the band, at each object. ZTF's is `ztf_recovery_mag` of the image
    the band is judged in (`{b}_ztf_mag_5sigma`, `{b}_ztf_gpctsig`,
    `{b}_ztf_medpunc`: the detection's own image, else the covering one). PS1's is `ps1_stack.stack_recovery_mag` of
    the deep stack the band is judged in (`ps1_stack_cell`), PS1's own injection test of that stack, NaN where there
    is no such stack or it never reaches LIMIT_COMPLETENESS (`ps1_limit`; PS1 does not cover the band there,
    `ps1_checks`). `cuts` is unused here."""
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
    """(ZTF magnitude, its error, PS1 magnitude, its error) that band b compares, from the stored magnitudes and the
    band's flags: the morphology's photometry (`band_photometry`: PSF for a point source, Kron for an extended
    object); on a limit side the survey's own sub-threshold measurement where it is brighter than the limit
    (`{b}_ztf_use_meas`, `{b}_ps1_use_forced`), else the limit with zero error."""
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


def assign_catalogs(src: pd.DataFrame, cuts: Cuts = Cuts()) -> pd.DataFrame:
    """`catalog` per object; per band `{b}_ztf_status`, `{b}_ps1_status`, `{b}_cat` (the comparison), `point_source`
    (one morphology per object), `{b}_extendedness` and `{b}_ztf_use_meas` / `{b}_ps1_use_forced` (a limit side uses
    its own sub-threshold measurement); the magnitudes a band compares follow from these and the morphology
    (`compared_magnitudes`, `band_photometry`); `catalog` and `catalog_reason` from `object_catalog`. An in_both object keeps only its
    two-sided bands (`{b}_cat` 0); its one-sided bands are dropped (-1), as is every band of an object that is not
    comparable. On the undetected side of a one-sided band, either survey uses its own sub-threshold measurement
    where it has one brighter than its limit (`{b}_ps1_use_forced`, `{b}_ztf_use_meas` True; PS1's forced
    photometry, a ZTF detection under SNR_MIN), else the limit (`{b}_ps1_rec75_limit`, `{b}_ztf_rec75_limit`): the
    brighter of the two, so the comparison is never more significant than the limit allows. An in_both object with a single
    two-sided band keeps its D/L bands, compared the same way (its D/U bands, where PS1 has no object, are dropped).

    Extended objects (`point_source`) are judged on Kron photometry throughout, point sources on PSF; a side without
    the morphology's photometry is unmeasured there. `run_branch` drops objects left with fewer than two compared bands."""
    src = completeness_limits(src, cuts)
    point = point_source(src)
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
            f'{b}_extendedness': extendedness(src, b),
            f'{b}_ztf_use_meas': z_meas, f'{b}_ps1_use_forced': forced,
        })
    return _attach(src, cols)

def envelope_tables(src: pd.DataFrame, use: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Table]:
    """The two-sided bands per band in the old column schema, magnitudes already chosen by morphology; with `use`
    ({band: rows}), only those rows (the pipeline passes the bands that reach the |sigma| step)."""
    tabs = {}
    for b in BANDS:
        z, z_err, p, p_err = compared_magnitudes(src, b)
        rows = (src[f'{b}_cat'].values == 0) & np.isfinite(z) & np.isfinite(p) & (use[b] if use is not None else True)
        tabs[b] = Table({f'ZTF_{b}PSFMag': z[rows], f'ZTF_{b}PSFMagErr': z_err[rows], f'PSTARR_{b}PSFMag': p[rows], f'PSTARR_{b}PSFMagErr': p_err[rows]})
    return tabs


def rolling_median_mad(mag: np.ndarray, d: np.ndarray, mag_grid: np.ndarray = ENVELOPE_MAG_GRID,
                       half_window: float = ENVELOPE_HALF_WINDOW, min_per_row: int = ENVELOPE_MIN_PER_ROW) -> Tuple[np.ndarray, np.ndarray]:
    """(median, MAD-sigma) of `d` at each grid magnitude over the objects within `half_window` of it: the envelope's own
    rows and windows. A row with fewer than `min_per_row` objects takes the nearest measured row (`fill_unmeasured_rows`);
    NaN everywhere when no row is measured."""
    order = np.argsort(mag); mag_s, d_s = mag[order], d[order]
    lo, hi = np.searchsorted(mag_s, mag_grid - half_window), np.searchsorted(mag_s, mag_grid + half_window, side='right')
    rows = np.full((len(mag_grid), 2), np.nan)
    for i, (a, c) in enumerate(zip(lo, hi)):
        if c - a >= min_per_row:
            med = np.median(d_s[a:c]); rows[i] = med, 1.4826 * np.median(np.abs(d_s[a:c] - med))
    rows = fill_unmeasured_rows(rows)
    return rows[:, 0], rows[:, 1]


def clip_envelope_sample(src: pd.DataFrame, use: Dict[str, np.ndarray], k_mad: float = 5.0) -> Dict[str, np.ndarray]:
    """`use` ({band: rows}) restricted to its two-sided bands, less those whose dmag lies more than k_mad MAD-sigma
    from the median dmag at their magnitude, repeated until none do. The median and MAD-sigma are measured on the
    envelope's own rows and windows (`rolling_median_mad`) and interpolated linearly in magnitude to each object, as
    `Envelope_KDE.sigma` interpolates the envelope, so the threshold runs smoothly with magnitude. For a Gaussian,
    5 MAD-sigma removes ~6e-7 of the distribution, so the clip removes the stack-artefact, fragment and mismatch
    outliers (10-60 MAD-sigma out) that otherwise set the envelope's +-3 sigma edges, not the population's tails."""
    out = {}
    for b in BANDS:
        z, _, p, _ = compared_magnitudes(src, b)
        keep = use[b] & (src[f'{b}_cat'].values == 0) & np.isfinite(z) & np.isfinite(p)
        mag, d = (z + p) / 2, z - p
        while True:
            idx = np.flatnonzero(keep)
            med, mad = rolling_median_mad(mag[idx], d[idx])
            if np.isnan(med).all():                              # too few objects for any row: nothing to clip against
                break
            bad = np.abs(d[idx] - np.interp(mag[idx], ENVELOPE_MAG_GRID, med)) > k_mad * np.interp(mag[idx], ENVELOPE_MAG_GRID, mad)
            if not bad.any():
                break
            keep[idx[bad]] = False
        out[b] = keep
    return out


def _row_edges(row: np.ndarray, dmag_grid: np.ndarray, levels: Tuple[float, ...]) -> Tuple[np.ndarray, np.ndarray, float]:
    """(lower edges at -level sigma, upper edges at +level sigma, median) of one envelope row; NaNs for an empty row."""
    if not np.isfinite(row).all() or row.sum() <= 0:
        return np.full(len(levels), np.nan), np.full(len(levels), np.nan), np.nan
    cdf = np.cumsum(row) / row.sum()
    q = lambda p: np.interp(p, cdf, dmag_grid)
    return np.array([q(norm.cdf(-n)) for n in levels]), np.array([q(norm.cdf(n)) for n in levels]), q(0.5)


def _move_edges(row: np.ndarray, dmag_grid: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """The row with its quantiles at the knots `old` moved to `new` (piecewise linear between knots, shifted beyond
    the outermost), returned as per-grid-step probabilities whose running sum is the new CDF."""
    cdf = np.cumsum(row) / row.sum()
    pad = dmag_grid[-1] - dmag_grid[0]
    back = np.interp(dmag_grid, np.r_[new[0] - pad, new, new[-1] + pad], np.r_[old[0] - pad, old, old[-1] + pad])
    return np.diff(np.interp(back, dmag_grid, cdf, left=0.0, right=1.0), prepend=0.0)


def fill_unmeasured_rows(kde_ys: np.ndarray) -> np.ndarray:
    """Every unmeasured row (all NaN) replaced by the nearest measured one: the previous measured row, or the first
    measured row for the unmeasured rows before it. Unchanged when no row is measured."""
    out = kde_ys.copy()
    measured = np.flatnonzero(~np.isnan(out).all(axis=1))
    if not len(measured):
        return out
    for i in range(len(out)):
        if i not in measured:
            out[i] = out[measured[measured < i].max() if (measured < i).any() else measured[0]]
    return out


def widen_faint_rows(kde_ys: np.ndarray, mag_grid: np.ndarray, dmag_grid: np.ndarray,
                     from_mag: float = ENVELOPE_MONOTONE_FROM, levels: Tuple[float, ...] = (3.0, 2.0, 1.0)) -> np.ndarray:
    """Fainter than `from_mag`, every +-1, 2, 3 sigma edge of a row is moved out to the most extreme value that edge
    takes in this or any brighter row (the upper edges to the running maximum, the lower to the running minimum); the
    median is left where it is. The scatter cannot shrink with magnitude; where it does, the faint windows hold too
    few objects to sample the tails. Unmeasured rows are filled first (`fill_unmeasured_rows`)."""
    out = fill_unmeasured_rows(kde_ys)
    lowest, highest = np.full(len(levels), np.inf), np.full(len(levels), -np.inf)
    for i in range(len(mag_grid)):
        lo, hi, med = _row_edges(out[i], dmag_grid, levels)
        if not np.isfinite(med):
            continue
        lowest, highest = np.minimum(lowest, lo), np.maximum(highest, hi)
        if mag_grid[i] > from_mag and ((lo > lowest).any() or (hi < highest).any()):
            out[i] = _move_edges(out[i], dmag_grid, np.r_[lo, med, hi[::-1]], np.r_[lowest, med, highest[::-1]])
    return out


class Envelope_KDE:
    """Rolling KDE envelope over the (mag, Δmag) plane for one band: `get_percentile` for plotting, `sigma` for judging."""

    def __init__(self, mag_grid: np.ndarray, dmag_grid: np.ndarray, kde_ys: np.ndarray):
        self.mag_grid = mag_grid
        self.dmag_grid = dmag_grid
        self.kde_ys = kde_ys  # shape (N_mag, N_dmag)

    def get_percentile(
        self,
        mag_grid: np.ndarray,
        percentile: Union[float, Iterable[float]],
    ) -> np.ndarray:
        """Return the Δmag value at *percentile* for each entry of *mag_grid*.

        Returns a 1-D array if *percentile* is scalar, otherwise a 2-D array
        of shape (len(percentiles), len(mag_grid)).
        """
        scalar = isinstance(percentile, (int, float, np.floating))
        percentiles = [percentile] if scalar else list(percentile)

        cdf = np.cumsum(self.kde_ys, axis=1) / np.sum(self.kde_ys, axis=1, keepdims=True)

        results = np.array([
            [np.interp(p, cdf[i], self.dmag_grid) for i in range(len(self.mag_grid))]
            for p in percentiles
        ])
        results = np.array([
            np.interp(mag_grid, self.mag_grid, results[i])
            for i in range(len(percentiles))
        ])

        return results[0] if scalar else results

    def sigma(self, mag: np.ndarray, dmag: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Signed sigma of each (mag, Δmag): Φ^-1 of the Δmag CDF at mag, bilinear on the grid; NaN where undefined.

        Returns (sigma, capped). Negative = brighter in ZTF than PS1. |sigma| beyond what the grid resolves is
        reported as ±SIGMA_CAP with capped=True.
        """
        mag, dmag = np.asarray(mag, float), np.asarray(dmag, float)
        ys = np.nan_to_num(self.kde_ys, nan=0.0)
        tot = ys.sum(axis=1, keepdims=True)
        cdf = np.divide(np.cumsum(ys, axis=1), tot, out=np.full_like(ys, np.nan), where=tot > 0)
        mg, dg = self.mag_grid, self.dmag_grid
        fi = np.clip((mag - mg[0]) / (mg[1] - mg[0]), 0, len(mg) - 1 - 1e-9)
        fj = np.clip((dmag - dg[0]) / (dg[1] - dg[0]), 0, len(dg) - 1 - 1e-9)
        bad = ~np.isfinite(mag) | ~np.isfinite(dmag)
        fi, fj = np.nan_to_num(fi), np.nan_to_num(fj)
        i0, j0 = fi.astype(int), fj.astype(int)
        w, u = fi - i0, fj - j0
        c = ((1 - w) * ((1 - u) * cdf[i0, j0] + u * cdf[i0, j0 + 1]) +
             w * ((1 - u) * cdf[i0 + 1, j0] + u * cdf[i0 + 1, j0 + 1]))
        p_cap = norm.cdf(-SIGMA_CAP)
        low = (c < p_cap) | (dmag < dg[0])
        high = (c > 1 - p_cap) | (dmag > dg[-1])
        capped = (low | high) & ~bad & np.isfinite(c)
        z = norm.ppf(np.clip(c, p_cap, 1 - p_cap))
        # Off the Δmag grid the CDF above is the grid edge's, not the cap; report the cap.
        z[capped & low] = -SIGMA_CAP
        z[capped & high] = SIGMA_CAP
        z[bad | ~np.isfinite(c)] = np.nan
        return z, capped


def kde_envelopes(tabs: Dict[str, Table], mag_grid: np.ndarray = ENVELOPE_MAG_GRID,
                  dmag_grid: np.ndarray = np.linspace(-5, 5, 500), half_bin_width: float = ENVELOPE_HALF_WINDOW,
                  min_dmagerr: float = 0.01, n_sigma: float = 10.0, chunk: int = 200_000,
                  monotone_from: Optional[float] = ENVELOPE_MONOTONE_FROM, min_per_row: int = ENVELOPE_MIN_PER_ROW) -> Dict[str, Envelope_KDE]:
    """Rolling KDE envelopes (a window of +-half_bin_width around each grid
    magnitude, a Gaussian per source with bandwidth = combined error, floored at min_dmagerr), computed fast: each
    source's Gaussian is evaluated once, only within +-n_sigma (beyond 10 sigma the weight is ~1e-23), and accumulated into sub-bins of the grid step; a
    window is the sum of the sub-bins it covers. Rows are normalised later (Envelope_KDE builds the CDF per row).
    A row whose window holds fewer than `min_per_row` objects is unmeasured (NaN) and, with `monotone_from` set, takes
    the nearest measured row; fainter than `monotone_from` (None: off), rows are widened by `widen_faint_rows`. The grid starts at
    BRIGHT_MAG_MIN: no brighter band reaches the envelopes (`in_envelope_range`)."""
    step = mag_grid[1] - mag_grid[0]
    per_window = int(round(2 * half_bin_width / step))                    # sub-bins per window (4 for 0.5 / 0.25)
    edge0 = mag_grid[0] - half_bin_width
    n_sub = len(mag_grid) + per_window - 1
    dg = dmag_grid[1] - dmag_grid[0]
    envelopes = {}
    for band, tab in tabs.items():
        zm, ze = np.asarray(tab[f'ZTF_{band}PSFMag'], float), np.asarray(tab[f'ZTF_{band}PSFMagErr'], float)
        pm, pe = np.asarray(tab[f'PSTARR_{band}PSFMag'], float), np.asarray(tab[f'PSTARR_{band}PSFMagErr'], float)
        mag, d = (zm + pm) / 2, zm - pm
        sig = np.maximum(np.sqrt(pe ** 2 + ze ** 2), min_dmagerr)
        ok = np.isfinite(mag) & np.isfinite(d) & np.isfinite(sig) & (sig < 100.0)
        sub = np.floor((mag - edge0) / step).astype(int)
        ok &= (sub >= 0) & (sub < n_sub)
        mag, d, sig, sub = mag[ok], d[ok], sig[ok], sub[ok]
        acc = np.zeros(n_sub * len(dmag_grid))
        for c0 in range(0, len(d), chunk):
            dd, ss, bb = d[c0:c0 + chunk], sig[c0:c0 + chunk], sub[c0:c0 + chunk]
            lo = np.clip(np.ceil((dd - n_sigma * ss - dmag_grid[0]) / dg).astype(int), 0, len(dmag_grid))
            hi = np.clip(np.floor((dd + n_sigma * ss - dmag_grid[0]) / dg).astype(int) + 1, 0, len(dmag_grid))
            n = np.maximum(hi - lo, 0)
            src_i = np.repeat(np.arange(len(dd)), n)
            gi = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + lo[src_i]
            z = (dmag_grid[gi] - dd[src_i]) / ss[src_i]
            w = np.exp(-0.5 * z * z) / ss[src_i]
            acc += np.bincount(bb[src_i] * len(dmag_grid) + gi, weights=w, minlength=acc.size)
        acc = acc.reshape(n_sub, len(dmag_grid))
        counts = np.bincount(sub, minlength=n_sub)
        kde_ys = np.array([acc[i:i + per_window].sum(axis=0) for i in range(len(mag_grid))])
        n_win = np.array([counts[i:i + per_window].sum() for i in range(len(mag_grid))])
        kde_ys[n_win < min_per_row] = np.nan
        if monotone_from is not None:
            kde_ys = widen_faint_rows(kde_ys, mag_grid, dmag_grid, monotone_from)
        envelopes[band] = Envelope_KDE(mag_grid, dmag_grid, kde_ys)
    return envelopes


def annotate_sigma(src: pd.DataFrame, envelopes: Dict[str, Dict[str, Envelope_KDE]]) -> pd.DataFrame:
    """`{b}_dmag` and `{b}_sigma` (ZTF brighter = negative; ±SIGMA_CAP beyond what the grid resolves) for every row
    with a usable band, each object against the envelope of its morphology (`envelopes[morphology][band]`). A limit
    bounds one direction only: against the PS1 limit (PS1 at least that faint) a band can only have brightened, so
    sigma is clipped at 0 from above, and against the ZTF limit only faded, clipped from below; a sub-threshold
    measurement standing in for a limit is a measurement and stays two-sided."""
    cols = {}
    morph = morphology(src)
    for b in BANDS:
        z, _, p, _ = compared_magnitudes(src, b)
        dmag = z - p
        sigma = np.full(len(src), np.nan)
        for m in MORPHOLOGIES:
            rows = morph == m
            sigma[rows] = envelopes[m][b].sigma(((z + p) / 2)[rows], dmag[rows])[0]
        cat = src[f'{b}_cat'].values
        against_ps1_limit = (cat == 1) & ~src[f'{b}_ps1_use_forced'].values
        against_ztf_limit = (cat == 2) & ~src[f'{b}_ztf_use_meas'].values
        sigma = np.where(against_ps1_limit, np.fmin(sigma, 0.0), np.where(against_ztf_limit, np.fmax(sigma, 0.0), sigma))
        sigma[cat < 0] = np.nan
        cols.update({f'{b}_dmag': dmag, f'{b}_sigma': sigma})
    return _attach(src, cols)


# ----------------------------------------------------------------------------------------------- Gaia

GAIA_PAD_DEG = 0.4              # the field table reaches this far past the images: a G = 4 star's mask (3 R) is ~0.35 deg
# The Gaia population cut below (`gaia_population_ok`) is still the rule tuned on DR3. DR4 is what the filter now
# matches; its own cuts (proper-motion significance with pmra_pmdec_corr; Carnerero et al. 2026, arXiv:2612.02681)
# are not designed yet, so every run says so.
GAIA_CUTS_PENDING = ('Gaia DR4 is matched, but the population cut still applies the DR3-tuned rule (5-sigma proper '
                     'motion above the Quaia limit, 5-sigma parallax); DR4-specific cuts are not implemented yet')


# (Gaia DR4 column, output column, dtype): carried onto each matched object beside the columns the cuts read.
GAIA_EXTRA = [('source_id', 'gaia_source_id', 'Int64'), ('parallax', 'gaia_parallax', 'float32'),
              ('parallax_error', 'gaia_parallax_err', 'float32'), ('pmra_pmdec_corr', 'gaia_pmra_pmdec_corr', 'float32'),
              ('ruwe', 'gaia_ruwe', 'float32'), ('astrometric_excess_noise', 'gaia_astrometric_excess_noise', 'float32'),
              ('astrometric_params', 'gaia_astrometric_params', 'Int32'),
              ('visibility_periods_used', 'gaia_visibility_periods_used', 'Int32'),
              ('unreliable_astrometry', 'gaia_unreliable_astrometry', 'boolean'),
              ('unreliable_g_photometry', 'gaia_unreliable_g_photometry', 'boolean'), ('blended', 'gaia_blended', 'Int32'),
              ('phot_bp_mean_mag', 'gaia_bp', 'float32'), ('phot_rp_mean_mag', 'gaia_rp', 'float32'),
              ('classprob_dsc_combmod_quasar', 'gaia_classprob_quasar', 'float32'),
              ('classprob_dsc_combmod_galaxy', 'gaia_classprob_galaxy', 'float32'),
              ('classprob_dsc_combmod_star', 'gaia_classprob_star', 'float32')]


def gaia_path(field_id: int, data_dir: Optional[str] = None) -> str:
    """The field's Gaia DR4 table: `gaia_cache/<field>_gaia_dr4.parquet`."""
    return os.path.join(data_dir or get_data_path(), 'gaia_cache', f'{int(field_id):06d}_gaia_dr4.parquet')


def gaia_field(field_id: int, data_dir: Optional[str] = None, box: Optional[Tuple[float, float, float, float]] = None) -> pd.DataFrame:
    """The field's Gaia DR4 table (`gaia_path`), the one Gaia table the filter reads: the astrometry match
    (`annotate_gaia`) and the bright-star mask (`bright_stars`) both come from it. Without one it is cut from the
    DR4 mirror (`Downloading.gaia.read_box`) over `box` = (ra0, ra1, dec0, dec1) and kept; the mirror lives on Cannon,
    so elsewhere copy the table over (`tools/prefetch_gaia.py` cuts every field's)."""
    path = gaia_path(field_id, data_dir)
    if not os.path.exists(path):
        from Downloading import gaia as mirror
        mirror_dir = os.path.join(data_dir or get_data_path(), 'gaia_dr4')
        if box is None or not os.path.isdir(mirror_dir):
            raise FileNotFoundError(f'no Gaia DR4 table for field {field_id}: {path} (cut it where the mirror is with '
                                    f'tools/prefetch_gaia.py, then copy it here)')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tab = mirror.read_box(*box, out=mirror_dir)
        tab.to_parquet(path + '.part'); os.replace(path + '.part', path)
    return pd.read_parquet(path)


def gaia_positions(gaia: pd.DataFrame, epoch) -> Tuple[np.ndarray, np.ndarray]:
    """(ra, dec) of the Gaia sources at `epoch` (Julian year: one for all, or one per source), moved from `ref_epoch` by
    their proper motions; a source without one, or a table without astrometry, stays where it is."""
    if not {'pmra', 'pmdec', 'ref_epoch'} <= set(gaia.columns):
        return gaia.ra.values, gaia.dec.values
    dt = epoch - gaia.ref_epoch.values.astype(float)
    return (gaia.ra.values + np.nan_to_num(gaia.pmra.values.astype(float) * dt) / 3.6e6 / np.cos(np.radians(gaia.dec.values)),
            gaia.dec.values + np.nan_to_num(gaia.pmdec.values.astype(float) * dt) / 3.6e6)


def position_epoch(src: pd.DataFrame) -> np.ndarray:
    """The epoch (Julian year) of each object's position: GAIA_OBS_EPOCH for a ZTF object; for a PS1-only object its
    stack epoch (`ps1_epoch`, from the builder), PS1_EPOCH where it has none."""
    ps1 = src.ps1_epoch.values.astype(float) if 'ps1_epoch' in src else np.full(len(src), np.nan)
    return np.where(src.ztf_idx.values >= 0, GAIA_OBS_EPOCH, np.where(np.isfinite(ps1), ps1, PS1_EPOCH))


def annotate_gaia(src: pd.DataFrame, gaia: pd.DataFrame, max_arcsec: float = GAIA_MATCH_ARCSEC) -> pd.DataFrame:
    """Nearest Gaia DR4 source within `max_arcsec`, with Gaia moved to the epoch of each object's position
    (`position_epoch`): a ZTF object sits where the star was around 2021, a PS1-only object where it was around 2012,
    and a star at 200 mas/yr is 1.8" from one to the other (on field 860, 49 PS1-only stars reached the candidates
    this way while Gaia was moved to 2021 for every object). Columns `gaia_sep_arcsec`, `gaia_g` (its G magnitude),
    `gaia_pm`, `gaia_pmra`, `gaia_pmdec`, `gaia_pmra_err`, `gaia_pmdec_err` (mas/yr) and `gaia_parallax_over_error`,
    which the population cut reads (`gaia_pm_significance`), and the rest of the match's row as GAIA_EXTRA names it:
    `gaia_source_id` (the DR4 source_id, which the enrichment joins Gaia's DR4 tables on), parallax, pmra_pmdec_corr,
    RUWE, BP/RP, DSC class probabilities and quality flags. Missing without a match or without that quantity."""
    xyz, epoch = sky_xyz(src.ra.values, src.dec.values), position_epoch(src)
    idx, sep = np.zeros(len(src), int), np.full(len(src), np.inf)
    ztf, ps1 = np.flatnonzero(src.ztf_idx.values >= 0), np.flatnonzero(src.ztf_idx.values < 0)
    if len(gaia) and len(ztf):                                             # the ZTF objects share one epoch
        d, idx[ztf] = cKDTree(sky_xyz(*gaia_positions(gaia, GAIA_OBS_EPOCH))).query(xyz[ztf]); sep[ztf] = chord_to_arcsec(d)
    if len(gaia) and len(ps1):                                             # PS1-only: the nearest few at PS1_EPOCH, each then placed at the object's own epoch
        k = min(GAIA_CANDIDATES, len(gaia))
        cand = cKDTree(sky_xyz(*gaia_positions(gaia, PS1_EPOCH))).query(xyz[ps1], k=k)[1].reshape(len(ps1), k)
        ra, dec = gaia_positions(gaia.iloc[cand.ravel()], np.repeat(epoch[ps1], k))
        d = chord_to_arcsec(np.linalg.norm(sky_xyz(ra, dec) - np.repeat(xyz[ps1], k, axis=0), axis=1)).reshape(len(ps1), k)
        best = d.argmin(axis=1)
        idx[ps1], sep[ps1] = cand[np.arange(len(ps1)), best], d[np.arange(len(ps1)), best]
    ok = sep <= max_arcsec
    def take(col: str, dtype='float32'):
        """The matched Gaia row's `col` per object; missing without a match, or if the table lacks the column. Integers
        and flags stay exact (nullable dtypes): a source_id through float32 would be another source's."""
        if not len(gaia) or col not in gaia:
            return np.full(len(src), np.nan, np.float32) if dtype == 'float32' else pd.array([pd.NA] * len(src), dtype=dtype)
        if dtype == 'float32':
            return np.where(ok, gaia[col].values[idx].astype(float), np.nan).astype(np.float32)
        out = pd.array(gaia[col].values[idx], dtype=dtype)
        out[~ok] = pd.NA
        return out
    return _attach(src, {'gaia_sep_arcsec': np.where(ok, sep, np.nan).astype(np.float32),
                         'gaia_g': take('phot_g_mean_mag'),
                         'gaia_pm': take('pm'), 'gaia_pmra': take('pmra'), 'gaia_pmdec': take('pmdec'),
                         'gaia_pmra_err': take('pmra_error'), 'gaia_pmdec_err': take('pmdec_error'),
                         'gaia_parallax_over_error': take('parallax_over_error'),
                         **{out: take(col, dtype) for col, out, dtype in GAIA_EXTRA}})


def gaia_pm_significance(src: pd.DataFrame) -> np.ndarray:
    """Total proper motion over its error, the errors of the two components propagated in quadrature:
    sigma_pm = sqrt((pmra sigma_pmra)^2 + (pmdec sigma_pmdec)^2) / pm. NaN without a Gaia match."""
    pmra, pmdec = src.gaia_pmra.values.astype(float), src.gaia_pmdec.values.astype(float)
    err = np.hypot(pmra * src.gaia_pmra_err.values, pmdec * src.gaia_pmdec_err.values) / np.hypot(pmra, pmdec)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.hypot(pmra, pmdec) / err


def quaia_pm_limit(g: np.ndarray) -> np.ndarray:
    """The proper motion (mas/yr) above which Quaia (Storey-Fisher et al. 2024, ApJ 964, 69) rejects a source as a star:
    10^(0.4 (G - QUAIA_PM_G0)) as printed in their section III.1: 1 mas/yr at G = 18.25, 2.5 at 19.25, growing with
    Gaia's astrometric errors for fainter sources. (Their text says the cut "corresponds to mu <~ 2.5 mas/yr" at
    G = 18.25, which the printed formula reaches only at 19.25; the formula, the stricter reading, is used here.)"""
    return 10 ** (0.4 * (np.asarray(g, float) - QUAIA_PM_G0))


def gaia_population_ok(src: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """(no proper motion, no parallax); True without a Gaia match. A proper motion counts only if it is significant at
    GAIA_NSIGMA AND larger than Quaia's G-dependent limit (`quaia_pm_limit`): a variable AGN on an extended host gets a
    small spurious Gaia motion from its moving light centre (variability-induced motion), significant because Gaia's
    errors are ~0.1-0.3 mas/yr at G 18-19 (e.g. AT2017dm, 1.3 mas/yr at 5.3 sigma), while real stars at these
    magnitudes move by several mas/yr or more. Without a Gaia G the significance alone decides. A parallax counts at
    GAIA_NSIGMA."""
    warnings.warn(GAIA_CUTS_PENDING)
    pm = np.hypot(src.gaia_pmra.values.astype(float), src.gaia_pmdec.values.astype(float))
    g = src['gaia_g'].values.astype(float) if 'gaia_g' in src else np.full(len(src), np.nan)
    lim = quaia_pm_limit(g)
    large = np.where(np.isfinite(lim), pm > lim, True)
    return ~((gaia_pm_significance(src) >= GAIA_NSIGMA) & large), ~(src.gaia_parallax_over_error.values >= GAIA_NSIGMA)


# ----------------------------------------------------------------------------------------------- bright stars

def bright_star_radius(g: np.ndarray) -> np.ndarray:
    """Mask radius in arcsec around a star of Gaia G magnitude `g`: STAR_R16 x STAR_R_GROWTH^(16 - G), 3.85" at G = 16,
    8.7" at G = 14, 44" at G = 10, 222" at G = 6. R at G >= 14 is about half the Legacy Surveys DR9 MEDIUM radius
    (legacypipe `mask_radius_for_mag`, which removed clean sources next to unsaturated G ~ 15 stars on ZTF's coadds);
    the growth (1.5 per magnitude, 1.4 before 2026-11-30) makes the circles of G <~ 10 stars cover the
    haloes of ZTF's deep coadds; the spikes and bleed trails have their own lengths (`spike_length`)."""
    return STAR_R16 * STAR_R_GROWTH ** (16.0 - np.asarray(g, float))


def bright_stars(field_id: int, data_dir: Optional[str] = None, box: Optional[Tuple[float, float, float, float]] = None,
                 gaia: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Gaia stars with G < BRIGHT_STAR_G_MAX over the field (`ra`, `dec`, `phot_g_mean_mag`), from the field's Gaia
    DR4 table (`gaia_field`, or `gaia` if given), moved to GAIA_OBS_EPOCH by their proper motions (`gaia_positions`), where
    the ZTF images saw them: a fast star's spike strips (SPIKE_WIDTH_ARCSEC wide) would
    otherwise miss its bleed column (field 860: a G 7.3 star at 419 mas/yr is 2" off)."""
    gaia = gaia_field(field_id, data_dir, box) if gaia is None else gaia
    stars = gaia[gaia.phot_g_mean_mag < BRIGHT_STAR_G_MAX].reset_index(drop=True)
    ra, dec = gaia_positions(stars, GAIA_OBS_EPOCH)
    return pd.DataFrame({'ra': ra, 'dec': dec, 'phot_g_mean_mag': stars.phot_g_mean_mag.values})


def annotate_skycells(src: pd.DataFrame) -> pd.DataFrame:
    """`ps1_catalog_missing`: no PS1 object at a position
    where DR2 has no catalog at all (`ps1_skycells.catalog_missing`: MAST's missing-data boxes, or south of its
    declination cut), so the absence says nothing."""
    has = src.ps1_idx.values >= 0
    return _attach(src, {'ps1_catalog_missing': ~has & ps1_skycells.catalog_missing(src.ra.values, src.dec.values)})


def ps1_skycell_bad(src: pd.DataFrame, b: Optional[str] = None) -> np.ndarray:
    """PS1's data for band b (any band if None) come from one of MAST's mis-registered polar skycells
    (`ps1_skycells.bad_cells`), where nothing PS1 measured is usable. With a PS1 object, each band is judged by the
    skycell its own row came from (`{b}_ps1_projcell`, `{b}_ps1_skycell`; an object in a skycell overlap can draw its
    bands from different skycells, and a measurement from a good one stays good). Without a PS1 object, every band is
    bad if any skycell covering the position is (`ps1_skycells.is_bad`): PS1 may have seen nothing there because its
    stack is bad."""
    has = src.ps1_idx.values >= 0
    out = np.zeros(len(src), bool)
    out[~has] = ps1_skycells.is_bad(src.ra.values[~has], src.dec.values[~has])
    codes = ps1_skycells.bad_codes()
    for band in ([b] if b else BANDS):
        code = 100 * src[f'{band}_ps1_projcell'].values.astype(np.int64) + src[f'{band}_ps1_skycell'].values.astype(np.int64)
        out[has] |= np.isin(code[has], codes)
    return out


def spike_length(mag: np.ndarray, bleed: bool = False) -> np.ndarray:
    """Length in arcsec of a bright star's diffraction-spike strips, or of its bleed trail: L16 x growth^(16 - G).
    Measured on field 860's r reference images as where an arm drops below the Kron segmentation threshold, with L16
    raised to cover ~95% of stars (~90% for the trail); Notebooks/star_mask_860, section 4."""
    L16, growth = (BLEED_L16, BLEED_GROWTH) if bleed else (SPIKE_L16, SPIKE_GROWTH)
    return L16 * growth ** (16.0 - np.asarray(mag, float))


def ztf_columns(field_id: int, ra: np.ndarray, dec: np.ndarray, data_dir: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(column_pa, bleed_arm) at each position, from the field's reference quadrant the position lies deepest inside
    (the nearest one for a position off every quadrant). `column_pa`: position angle (deg, N through E) of the ZTF
    detector columns (+y), from the quadrant's WCS. `bleed_arm`: the SPIKE_PA arm a saturated star's bleed trail runs
    along, 0 (+y) on quadrants 1-2 and 180 (-y) on 3-4, i.e. towards the middle of the CCD (every star checked on 7
    fields; Notebooks/star_mask_860). Zeros and NaN, with a warning, when the field has no reference images."""
    import glob
    from astropy.coordinates import position_angle
    from astropy.io import fits
    from astropy.wcs import WCS
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    files = {}
    for path in sorted(glob.glob(os.path.join(data_dir or get_data_path(), 'ztf_data', f'field{int(field_id):06d}', '*_refimg.fits'))):
        files.setdefault(tuple(os.path.basename(path).split('_')[3:5]), path)        # one band per (ccd, quadrant)
    if not files or not len(ra):
        if not files:
            warnings.warn(f'field {field_id}: no ZTF reference images, spike strips left at sky position angles')
        return np.zeros(len(ra)), np.full(len(ra), np.nan)
    wcs = [WCS(fits.getheader(p)) for p in files.values()]
    bleed = np.array([0.0 if quadrant in ('q1', 'q2') else 180.0 for _, quadrant in files])
    depth = np.empty((len(wcs), len(ra)))
    for k, w in enumerate(wcs):
        x, y = w.world_to_pixel_values(ra, dec); ny, nx = w.array_shape
        depth[k] = np.minimum.reduce([x, y, nx - 1 - x, ny - 1 - y])
    which = np.argmax(depth, axis=0)
    out = np.zeros(len(ra))
    for k in np.unique(which):
        i = which == k
        x, y = wcs[k].world_to_pixel_values(ra[i], dec[i])
        ra1, dec1 = wcs[k].pixel_to_world_values(x, y + 50)
        out[i] = np.degrees(np.asarray(position_angle(np.radians(ra[i]), np.radians(dec[i]), np.radians(ra1), np.radians(dec1)), float))
    return (out + 180) % 360 - 180, bleed[which]


def resolvable_dmag(sep_arcsec: np.ndarray, fwhm_arcsec: np.ndarray) -> np.ndarray:
    """The largest magnitude difference at which two point sources this far apart still show two peaks under a Gaussian
    PSF of this FWHM: -2.5 log10 of the critical light ratio x^2 exp((x^-2 - x^2) / 2), x = (rho + sqrt(rho^2 - 4)) / 2,
    rho the separation in PSF sigma (Penoyre 2025, RASTI 5, eq. 28; arXiv:2512.05047). 0 for rho <= 2, where no pair
    does. No dip is no separate DAOPhot detection (`find` takes peaks and ALLSTAR adds none); a dip does not promise
    one, so this is a lower bound on what ZTF merges."""
    rho = np.atleast_1d(np.asarray(sep_arcsec, float) * FWHM_PER_SIGMA / np.asarray(fwhm_arcsec, float))
    out = np.zeros_like(rho); ok = rho > 2
    x = (rho[ok] + np.sqrt(rho[ok] ** 2 - 4)) / 2
    out[ok] = -2.5 * np.log10(x ** 2 * np.exp((x ** -2 - x ** 2) / 2))
    return np.where(np.isfinite(rho), out, np.nan)


def ztf_fwhm(field_id: int, data_dir: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Per band, the FWHM (arcsec) of the field's reference images as a [ccd, quadrant] table (NaN where there is none):
    the header's MEDFWHM (pixels; `Extracting.images.load_refimg` reads the same) times the image's pixel scale. Empty
    tables, with a warning, when the field has no reference images."""
    import glob
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales
    out = {b: np.full((17, 5), np.nan) for b in BANDS}
    paths = sorted(glob.glob(os.path.join(data_dir or get_data_path(), 'ztf_data', f'field{int(field_id):06d}', '*_refimg.fits')))
    if not paths:
        warnings.warn(f'field {field_id}: no ZTF reference images, no FWHM for the resolvability check (`annotate_blends`)')
    for path in paths:
        band, ccd, qid = os.path.basename(path).split('_')[2:5]             # ztf_<field>_z<b>_c<cc>_q<q>_refimg.fits
        h = fits.getheader(path)
        px = float(h['MEDFWHM']) if 'MEDFWHM' in h else float(h['SEEING'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            scale = float(np.mean(proj_plane_pixel_scales(WCS(h)))) * 3600.0
        if band[1] in out:
            out[band[1]][int(ccd[1:]), int(qid[1:])] = px * scale
    return out


def annotate_blends(src: pd.DataFrame, fwhm: Dict[str, np.ndarray],
                    epsf: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None) -> pd.DataFrame:
    """Per band, for every PS1 object ZTF's catalog does not have in it: `{b}_ztf_fwhm` (arcsec; of the band's reference
    image at the object, `ztf_fwhm`) and, where ZTF could not have shown it as its own peak, the nearest neighbour that
    hides it: `{b}_ztf_blend_arcsec` (their separation), `{b}_ztf_blend_dmag` (how much brighter the neighbour is) and
    `{b}_ztf_blend_fwhm` (the FWHM the pair was judged with); all NaN where nothing hides it. A neighbour is an object
    matched in both surveys with a ZTF detection in the band, at its ZTF position and ZTF PSF magnitude (what ZTF
    recorded: a merged detection sits towards the hidden object and holds its flux). It hides the object, at its PS1
    position and PS1 PSF magnitude, if it is at least as bright and brighter by more than `resolvable_dmag` at their
    separation. A fainter neighbour hides nothing: the merged peak would be on the object, which would then be matched.

    The FWHM of a pair is the header's, or with `epsf` (`Extracting.psf.field_epsf_widths`) the larger of that and the
    image's ePSF half-maximum width along the line joining the pair (its sky direction turned into the pixel frame with
    the image's matrix, the width interpolated between the measured angles); a pair on an image with no saved ePSF
    raises. Neighbours are searched RESOLVE_SEARCH_FWHM times the widest FWHM out."""
    from Extracting.psf import EPSF_ANGLES
    n = len(src); cols = {}
    matched = (src.ztf_idx.values >= 0) & (src.ps1_idx.values >= 0)
    for b in BANDS:
        zmag, pmag = src[f'{b}_ztf_psf'].values, src[f'{b}_ps1_psf'].values
        ccd, qid = (np.nan_to_num(src[f'{b}_{c}'].values.astype(float), nan=-1).astype(int) for c in ('ccd', 'qid'))
        on = (ccd >= 1) & (ccd <= 16) & (qid >= 1) & (qid <= 4)
        fw = np.where(on, fwhm[b][np.where(on, ccd, 0), np.where(on, qid, 0)], np.nan)
        tgt = np.flatnonzero((src.ps1_idx.values >= 0) & np.isfinite(pmag) & ~np.isfinite(zmag) & np.isfinite(fw))
        nbr = np.flatnonzero(matched & np.isfinite(zmag))
        sep_out, dm_out, fw_out = (np.full(n, np.nan, np.float32) for _ in range(3))
        if len(tgt) and len(nbr):
            widest = fw[tgt].max() if epsf is None else max(fw[tgt].max(), np.nanmax(epsf[b][0], initial=0.0))
            pairs = cKDTree(sky_xyz(src.ps1_ra.values[tgt], src.ps1_dec.values[tgt])).sparse_distance_matrix(
                cKDTree(sky_xyz(src.ra.values[nbr], src.dec.values[nbr])), chord(RESOLVE_SEARCH_FWHM * widest), output_type='coo_matrix')
            i, j, sep = tgt[pairs.row], nbr[pairs.col], chord_to_arcsec(pairs.data)
            dm = pmag[i] - zmag[j]
            fw_pair = fw[i]
            if epsf is not None and len(i):
                widths, cd = epsf[b][0][ccd[i], qid[i]], epsf[b][1][ccd[i], qid[i]]
                if not np.isfinite(widths).all():
                    bad = sorted(set(zip(ccd[i][~np.isfinite(widths).all(1)], qid[i][~np.isfinite(widths).all(1)])))
                    raise RuntimeError(f'{b}: no saved ePSF for the images (ccd, quadrant) {bad}')
                dx = (src.ra.values[j] - src.ps1_ra.values[i] + 180) % 360 - 180               # the pair's sky offset (deg) ...
                east, north = dx * np.cos(np.radians(src.ps1_dec.values[i])), src.dec.values[j] - src.ps1_dec.values[i]
                det = cd[:, 0, 0] * cd[:, 1, 1] - cd[:, 0, 1] * cd[:, 1, 0]                     # ... and its direction in pixels (cd^-1)
                angle = np.degrees(np.arctan2((cd[:, 0, 0] * north - cd[:, 1, 0] * east) / det, (cd[:, 1, 1] * east - cd[:, 0, 1] * north) / det)) % 180
                step = EPSF_ANGLES[1] - EPSF_ANGLES[0]; k = np.floor(angle / step).astype(int) % len(EPSF_ANGLES); t = angle / step - np.floor(angle / step)
                rows = np.arange(len(i))
                along = (1 - t) * widths[rows, k] + t * widths[rows, (k + 1) % len(EPSF_ANGLES)]   # period 180 deg
                fw_pair = np.maximum(fw_pair, along)
            hides = np.flatnonzero((dm >= 0) & (dm > resolvable_dmag(sep, fw_pair)))
            hides = hides[np.argsort(-sep[hides])]                         # the nearest written last: it is the one recorded
            sep_out[i[hides]], dm_out[i[hides]], fw_out[i[hides]] = sep[hides], dm[hides], fw_pair[hides]
        cols[f'{b}_ztf_fwhm'] = np.where(np.isfinite(zmag), np.nan, fw).astype(np.float32)
        cols[f'{b}_ztf_blend_arcsec'], cols[f'{b}_ztf_blend_dmag'], cols[f'{b}_ztf_blend_fwhm'] = sep_out, dm_out, fw_out
    return _attach(src, cols)


def annotate_bright_stars(src: pd.DataFrame, stars: pd.DataFrame, out_to: float = 3.0) -> pd.DataFrame:
    """`bright_star_d_over_R`: distance to the nearest bright star in units of that star's mask radius
    (`bright_star_radius`); inf beyond `out_to` radii of every star. `in_star_spike`: inside one of a star's eight
    diffraction-spike strips, each from the star outwards along a SPIKE_PA angle, SPIKE_WIDTH_ARCSEC wide and
    `spike_length` long; `bright_star_masked` combines them. The spikes and saturation bleed trails are fixed to the
    detector, so SPIKE_PA is measured from the star's `column_pa` (`ztf_columns`; 0, i.e. north, without one), which
    turns by ~dRA sin(dec) across a field from the convergence of meridians (+-17 deg over field 860). The column arm
    at the star's `bleed_arm` carries the bleed trail and gets its longer length; without a `bleed_arm` both column
    arms do. A star within SELF_ARCSEC of the object is the object itself and does not count."""
    from astropy.coordinates import angular_separation, position_angle
    tree = cKDTree(sky_xyz(src.ra.values, src.dec.values))
    G = stars.phot_g_mean_mag.values
    R = bright_star_radius(G); L = spike_length(G); L_bleed = spike_length(G, bleed=True)
    cpa = stars.column_pa.values if 'column_pa' in stars else np.zeros(len(stars))
    bleed_arm = stars.bleed_arm.values if 'bleed_arm' in stars else np.full(len(stars), np.nan)
    best = np.full(len(src), np.inf); spike = np.zeros(len(src), bool)
    reach = chord(np.maximum.reduce([1.1 * out_to * R, 1.05 * L, 1.05 * L_bleed]))
    ra_r, dec_r = np.radians(src.ra.values), np.radians(src.dec.values)
    for (ra0, dec0), r, l, lb, c, arm, hits in zip(stars[['ra', 'dec']].values, R, L, L_bleed, cpa, bleed_arm,
                                                   tree.query_ball_point(sky_xyz(stars.ra.values, stars.dec.values), reach)):
        if not hits:
            continue
        hits = np.asarray(hits)
        lon0, lat0 = np.radians(ra0), np.radians(dec0)                               # exact separation and position angle
        sep = np.degrees(angular_separation(lon0, lat0, ra_r[hits], dec_r[hits])) * 3600
        pa_obj = np.asarray(position_angle(lon0, lat0, ra_r[hits], dec_r[hits]), float)
        dx, dy = sep * np.sin(pa_obj), sep * np.cos(pa_obj)                          # east, north (arcsec)
        own = sep < SELF_ARCSEC
        d = np.where(own, np.inf, sep / r)
        np.minimum.at(best, hits, np.where(d <= out_to, d, np.inf))
        for pa in SPIKE_PA:
            th = np.radians(pa + c)
            along = dx * np.sin(th) + dy * np.cos(th); across = dx * np.cos(th) - dy * np.sin(th)
            trail = pa % 180 == 0 and arm != (pa + 180) % 360                        # a column arm not known to be the side opposite the trail
            spike[hits[~own & (along >= 0) & (along <= (lb if trail else l)) & (np.abs(across) <= SPIKE_WIDTH_ARCSEC / 2)]] = True
    return _attach(src, {'bright_star_d_over_R': best, 'in_star_spike': spike})


# ----------------------------------------------------------------------------------------------- branches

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
    """Object-wide tests that a `catalog` object is real, (label, passes) in order. For in_pstarr, PS1's own detection
    pass must have found it in at least PS1_MIN_STACK_DETECTIONS stacks (our S/N can call a forced measurement D where
    that pass found nothing: a blend or an underestimated error), and in at least PS1_MIN_STACK_DETECTIONS_NO_ZTF where
    it has no ZTF match, so that PS1 alone vouches for it: those with fewer are PS1 shreds of a neighbour, entries on
    empty sky and artefacts, while a steady source is found in nearly every band's stack (one detection per band); an
    in_both object has a ZTF detection vouching for it, and on field 860 the check removed only real faint objects
    there. The count is over the PS1 entries the object's detected bands come from (`ps1_stack_detections`). PS1's
    BAD_STACK / SUSPECT_STACK flags are judged per band, on the entry each detected band comes from (`ps1_checks`)."""
    checks = []
    if catalog == 1 and cuts.in_ztf_basin_px_max is not None:              # a faint detection that owns a huge basin sits on light that is not its own
        checks.append((f'ZTF: segmentation basin <= {cuts.in_ztf_basin_px_max:g} px (extended)',
                       src.point_source.values | ~(ztf_basin_px(src) > cuts.in_ztf_basin_px_max)))
    if catalog == 2:                                                       # PS1's own detection pass, where nothing else vouches for the object
        checks.append((f'PS1: nStackDetections >= {PS1_MIN_STACK_DETECTIONS}', ps1_stack_detections(src) >= PS1_MIN_STACK_DETECTIONS))
        checks.append((f'PS1: nStackDetections >= {PS1_MIN_STACK_DETECTIONS_NO_ZTF} without a ZTF match',
                       (src.ztf_idx.values >= 0) | (ps1_stack_detections(src) >= PS1_MIN_STACK_DETECTIONS_NO_ZTF)))
    return checks


def ps1_stack_detections(src: pd.DataFrame) -> np.ndarray:
    """PS1's nStackDetections per object, summed over the distinct PS1 entries (`{b}_ps1_objid`) that a band with a
    usable PS1 detection (`{b}_ps1_status` 'D') comes from. Where the bands come from one entry this is that entry's
    count; entries that only lend forced or unusable bands add nothing, so two one-detection entries 1-2" apart, each
    detected in a different band, do not add up to an object PS1 detected twice."""
    ids = np.stack([np.where(src[f'{b}_ps1_status'].values == 'D', src[f'{b}_ps1_objid'].values, -1) for b in BANDS])
    first = np.stack([(ids[k] >= 0) & ~np.any(ids[:k] == ids[k], axis=0) for k in range(len(BANDS))])   # the first detected band of each distinct entry
    n = np.stack([ps1_stack.count(src[f'{b}_ps1_nStackDetections'].values, fill=0) for b in BANDS]).astype(int)   # a missing count adds nothing
    return (n * first).sum(axis=0)


def branch_band_checks(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> List[Tuple[str, Dict[str, np.ndarray]]]:
    """The per-band checks made once an object has its catalog, (label, {band: passes}) in order; a band that fails is
    dropped. For in_ztf point sources, where ZTF alone vouches for the object, the ZTF detection's DAOPhot chi at most
    `cuts.in_ztf_chi_max`: nearly every ZTF-only detection above it is a DAOPhot shred of a galaxy (ALLSTAR subtracts
    a neighbour only as a PSF at its centre, so the remaining light is fit as more objects, with large residuals);
    on field 860's in_both point sources the 99th percentile of chi is 2.2-2.7 at S/N 5-20. For every catalog, the
    band inside the envelopes' range (`in_envelope_range`). Last, for in_pstarr with `cuts.ztf_resolved`, no brighter
    neighbour ZTF would have merged the object into (`annotate_blends`); a table without its columns passes."""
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
    """The shared per-band steps every object goes through, (group, label, {band: passes}) in order: what each band
    starts from (measured by either survey), the quality checks of both sides (step 1), then whether the band is
    compared (`{b}_cat` >= 0: a comparison kind from the detection statuses, step 2 and 3, of the object's catalog's
    kind, step 4). Detection itself drops nothing, so it is not a step here."""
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
    """One catalog's chain from its comparable objects up to the |sigma| cut, every cut its own waterfall step:
    the confident checks (`real_checks`, object-wide), the per-band checks (`branch_band_checks`), then (with
    `population`) the population checks. Returns (waterfall, {band: rows still in}),
    the bands that reach the |sigma| step. An object leaves as soon as fewer than two bands remain."""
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


def interesting_checks(src: pd.DataFrame) -> List[Tuple[str, np.ndarray]]:
    """The |sigma| checks over each object's compared bands (`{b}_cat` >= 0), (label, passes) in order; what
    `judge_bands` applies to the bands that reach it."""
    sig = {b: np.where(src[f'{b}_cat'].values >= 0, src[f'{b}_sigma'].values, np.nan) for b in BANDS}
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

# ----------------------------------------------------------------------------------------------- summaries

SURVEY_CHECKS = {'ztf': lambda src, b, cuts: ztf_checks(src, b, src.point_source.values, cuts),
                 'ps1': lambda src, b, cuts: ps1_checks(src, b, src.point_source.values, cuts)}
SURVEY_NAME = {'ztf': 'ZTF', 'ps1': 'PS1'}


def check_table(checks: List[Tuple[str, np.ndarray]], start: np.ndarray) -> pd.DataFrame:
    """Per check over the `start` rows, in order: `after` (passing it and every earlier check), `total fail` (failing
    it), `unique` (failing it and no other check), each with its % of the start."""
    n = max(int(start.sum()), 1)
    fails = [start & ~np.asarray(ok, bool) for _, ok in checks]
    n_fail = sum(f.astype(np.int8) for f in fails) if checks else None
    rows, alive = [], start.copy()
    for (label, ok), f in zip(checks, fails):
        alive &= ok
        tot, uniq = int(f.sum()), int((f & (n_fail == 1)).sum())
        rows.append({'check': label, 'after': int(alive.sum()), 'total fail': tot, 'total fail %': 100 * tot / n,
                     'unique': uniq, 'unique %': 100 * uniq / n})
    return pd.DataFrame(rows, columns=['check', 'after', 'total fail', 'total fail %', 'unique', 'unique %']).set_index('check')


def quality_table(src: pd.DataFrame, survey: str, cuts: Cuts = Cuts()) -> pd.DataFrame:
    """`check_table` of one survey's quality checks (`ztf_checks` or `ps1_checks`) per band over every object, each band
    on its own; indexed by (band, check)."""
    start = np.ones(len(src), bool)
    return pd.concat({b: check_table(SURVEY_CHECKS[survey](src, b, cuts), start) for b in BANDS}, names=['band', 'check'])


def catalog_checks(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """A catalog's object-wide checks after the sort, in order: `real_checks`, `population_checks`, then
    `interesting_checks` once `{b}_sigma` is annotated."""
    sigma = interesting_checks(src) if all(f'{b}_sigma' in src for b in BANDS) else []
    return real_checks(src, catalog, cuts) + population_checks(src) + sigma


def catalog_table(src: pd.DataFrame, cuts: Cuts = Cuts()) -> pd.DataFrame:
    """`check_table` of `catalog_checks` per catalog over the objects sorted into it; indexed by (catalog, check). The
    optional `snr_keep` step is not included."""
    return pd.concat({name: check_table(catalog_checks(src, k, cuts), src.catalog.values == k) for k, name in CATALOG.items()},
                     names=['catalog', 'check'])


def sort_table(src: pd.DataFrame) -> pd.DataFrame:
    """Objects by the bands with a comparison of any kind (`comparison` of the band's statuses, before an in_both object
    drops its one-sided bands) against the catalog they are sorted into."""
    combo = np.full(len(src), '', dtype=object)
    for b in BANDS:
        c = comparison(src[f'{b}_ztf_status'].values.astype(str), src[f'{b}_ps1_status'].values.astype(str))
        combo = combo + np.where(c >= 0, b, '')
    combo = np.where(combo == '', 'none', combo)
    cat = pd.Series(src.catalog.values).map({**CATALOG, -1: NOT_COMPARABLE})
    t = pd.crosstab(pd.Series(combo, name='compared bands'), cat.rename('catalog'))
    order = ['gri', 'gr', 'gi', 'ri', 'g', 'r', 'i', 'none']
    t = t.reindex(index=[o for o in order if o in t.index], columns=[*CATALOG.values(), NOT_COMPARABLE], fill_value=0)
    t['total'] = t.sum(axis=1)
    return pd.concat([t, t.sum().rename('total').to_frame().T])


def significant_bands_table(candidates: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Candidates by their compared bands with |sigma| > SIGMA_BOUNDARY, per catalog."""
    cols = {}
    for name, cand in candidates.items():
        combo = np.full(len(cand), '', dtype=object)
        for b in BANDS:
            big = (cand[f'{b}_cat'].values >= 0) & (np.abs(cand[f'{b}_sigma'].values) > SIGMA_BOUNDARY)
            combo = combo + np.where(big, b, '')
        cols[name] = pd.Series(combo, dtype=object).value_counts()
    t = pd.DataFrame(cols).fillna(0).astype(int)
    first = [o for o in ('gri', 'gr', 'gi', 'ri') if o in t.index]
    return t.reindex(first + [o for o in t.index if o not in first])


def _fraction(v: float) -> str:
    return f'{v:.3f}' if v >= 0.001 or v == 0 else f'{v:.1e}'


def _rows_text(rows: List[Tuple[str, Optional[int], Optional[float]]]) -> str:
    """Box text: a header, then one line per (name, pass, fraction of the start); None prints a dash."""
    w = max(len(r[0]) for r in rows)
    head = f"{'':<{w}}  {'Pass':>11}  {'Fraction':>8}"
    lines = [f"{name:<{w}}  {('—' if n is None else f'{n:,}'):>11}  {('—' if f is None else _fraction(f)):>8}" for name, n, f in rows]
    return '\n'.join([head] + lines)


def _flowchart(start: str, steps: List[Tuple[str, str]], end: Optional[Tuple[str, str]] = None):
    """A vertical chain of boxes: `start`, then each (arrow label, box text), then the optional `end` the same way;
    monospace box text so the columns line up."""
    import schemdraw
    from schemdraw import flow
    from schemdraw.elements import Line
    font, fontsize = 'monospace', 14                           # schemdraw's default size; a monospace glyph is ~0.6 em
    size = lambda t, pad: (max(len(l) for l in t.split('\n')) * 0.6 * fontsize / 72 / 0.5 + 2 * pad, 0.45 * (t.count('\n') + 1) + 0.4)
    chain = steps + ([end] if end else [])
    label_w = max((_box_width_for_text(l, padding=0.0) for l, _ in chain), default=0.0)
    with schemdraw.Drawing(show=False) as d:
        w, h = size(start, 1.5)
        prev = d.add(flow.Start(w=w, h=h).label(start, font=font))
        for label, text in chain:
            d += flow.Arrow().down(d.unit / 2).at(prev.S).label(label)
            w, h = size(text, 1.0)
            prev = d.add(flow.Box(w=w, h=h).anchor('N').label(text, font=font))
        d += Line().at((-label_w - 4.0, 0)).to((-label_w - 3.99, 0)).color('none')   # room for the arrow labels
    return d


def quality_flowchart(src: pd.DataFrame, survey: str, cuts: Cuts = Cuts(), table: Optional[pd.DataFrame] = None):
    """One survey's quality checks as a flowchart: every object, then each check with g, r, i on their own (Pass:
    passing it and every earlier check; Fraction: of every object), then the usable sides (Total) split into Detected
    (D, S/N >= SNR_MIN) and Undetected (L or U)."""
    table = quality_table(src, survey, cuts) if table is None else table
    n = len(src)
    checks = list(table.loc[BANDS[0]].index)
    steps = [(c, _rows_text([(b, int(table.loc[(b, c), 'after']), table.loc[(b, c), 'after'] / n) for b in BANDS])) for c in checks]
    w = 10
    det = [f"{'':<2}  " + '  '.join(f'{h:>{w}}' for h in ('Total', 'Detected', 'Undetected'))]
    for b in BANDS:
        st = pd.Series(src[f'{b}_{survey}_status'].values.astype(str)).value_counts()
        counts = (n - st.get('X', 0), st.get('D', 0), st.get('L', 0) + st.get('U', 0))
        det.append(f'{b:<2}  ' + '  '.join(f'{int(c):>{w},}' for c in counts))
    return _flowchart(f'{SURVEY_NAME[survey]} quality\nobjects {n:,}', steps, (f'SNR >= {SNR_MIN:g}', '\n'.join(det)))


def catalog_flowchart(src: pd.DataFrame, cuts: Cuts = Cuts(), table: Optional[pd.DataFrame] = None):
    """The catalogs' object-wide checks after the sort as one flowchart: the objects sorted into each catalog, then
    each check with in_both, in_ztf, in_pstarr (Pass: passing it and every earlier check; Fraction: of the
    objects sorted into the catalog; a dash where the catalog has no such check)."""
    table = catalog_table(src, cuts) if table is None else table
    names = list(CATALOG.values())
    start = {name: int((src.catalog.values == k).sum()) for k, name in CATALOG.items()}
    order: List[str] = []                                   # every catalog's checks, in chain order
    for name in names:
        own = list(table.loc[name].index)
        for i, c in enumerate(own):
            if c not in order:
                prev = [x for x in own[:i] if x in order]
                order.insert(order.index(prev[-1]) + 1 if prev else 0, c)
    def row(name, c):
        if c not in table.loc[name].index:
            return (name, None, None)
        after = int(table.loc[(name, c), 'after'])
        return (name, after, after / max(start[name], 1))
    steps = [(c, _rows_text([row(name, c) for name in names])) for c in order]
    return _flowchart('sorted into catalogs\n' + _rows_text([(name, start[name], 1.0) for name in names]), steps)


# ----------------------------------------------------------------------------------------------- driver

def field_box(src: pd.DataFrame, pad_deg: float = 0.4) -> Tuple[float, float, float, float]:
    """(ra0, ra1, dec0, dec1) around the objects, padded for the brightest stars' masks (3 R ~ 0.35 deg at G = 4); a
    field across RA = 0 gives ra0 < 0."""
    ra, dec = src.ra.values, src.dec.values
    if ra.max() - ra.min() > 180:                           # across RA = 0: shift the western half below zero
        ra = np.where(ra > 180, ra - 360, ra)
    return float(ra.min() - pad_deg), float(ra.max() + pad_deg), float(dec.min() - pad_deg), float(dec.max() + pad_deg)


def prepare_field(field_id: int, data_dir: Optional[str] = None, n_jobs: Optional[int] = None) -> pd.DataFrame:
    """The parts that do not depend on the photometry choices: the merged table (`load_merged`) with its Gaia match,
    whether DR2's catalog is missing at its position, its distance to the nearest bright star and whether it is in one
    of that star's spike strips (oriented along the detector columns, `ztf_columns`), and the brighter neighbour ZTF
    would have merged it into, if any (`annotate_blends`). `nearest_other_arcsec` comes with the merged table.

    The blends need each reference image's ePSF, so this also builds and saves them (`Extracting.psf.build_epsfs`, in
    `n_jobs` processes; cached) from the PSF stars the default cuts select (`psf_stars`, on the in_both chain up to its
    confident checks). The forced photometry (`rejudge_forced`) reads the same files."""
    from Extracting.psf import build_epsfs, field_epsf_widths
    data_dir = data_dir or get_data_path()
    base = load_merged(field_id, data_dir)
    gaia = gaia_field(field_id, data_dir, box=field_box(base, pad_deg=GAIA_PAD_DEG))
    stars = bright_stars(field_id, data_dir, gaia=gaia)
    stars['column_pa'], stars['bleed_arm'] = ztf_columns(field_id, stars.ra.values, stars.dec.values, data_dir)
    base = annotate_bright_stars(annotate_skycells(annotate_gaia(base, gaia)), stars)
    sorted_ = assign_catalogs(base)
    build_epsfs(field_id, sorted_, psf_stars(sorted_, cut_bands(sorted_, 0)[0]), data_dir, n_jobs)
    return annotate_blends(base, ztf_fwhm(field_id, data_dir), field_epsf_widths(field_id, data_dir))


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


def filter_prepared(base: pd.DataFrame, cuts: Cuts = Cuts(), verbose: bool = True):
    """Catalogs, the shared quality stage, the three branches up to the |sigma| cut, the envelopes from the two-sided
    bands that reach it (one per morphology and band, `envelopes[morphology][band]`), then sigma, the |sigma| cut and
    the `snr_keep` step, on a `prepare_field` table (left unmodified). Returns (src, envelopes, candidates,
    waterfalls); `waterfalls` also holds 'all', the shared stage (`quality_waterfall`).

    The envelope sample is the population that passes the confident checks, before the Gaia checks (they remove nearly
    every point source brighter than ~19 mag, leaving the bright envelope rows empty), clipped by
    `clip_envelope_sample` when `cuts.envelope_clip_mad` is set."""
    src = assign_catalogs(base, cuts)
    waterfalls = {'all': quality_waterfall(src, cuts)}
    cut = {c: cut_bands(src, c, cuts) for c in CATALOG}
    pre_gaia = [cut_bands(src, c, cuts, population=False)[1] for c in CATALOG]
    reach_any = {b: np.logical_or.reduce([reach[b] for reach in pre_gaia]) for b in BANDS}
    envelopes = {}
    morph = morphology(src)
    for m in MORPHOLOGIES:                                                 # each population's own sample, clipped on its own
        use = {b: reach_any[b] & (morph == m) for b in BANDS}
        if cuts.envelope_clip_mad is not None:
            use = clip_envelope_sample(src, use, cuts.envelope_clip_mad)
        envelopes[m] = kde_envelopes(envelope_tables(src, use))
    src = annotate_sigma(src, envelopes)
    candidates = {}
    for c, (wf, reach) in cut.items():
        if verbose: print(f'Filtering {wf.catalog}')
        candidates[wf.catalog] = judge_bands(src, wf, reach, cuts)
        waterfalls[wf.catalog] = wf
    src = annotate_outcomes(src, waterfalls, candidates)
    for name, cand in candidates.items():                  # the record rides with the candidates (what the site gets)
        for c in [f'{b}_dropped_by' for b in BANDS] + ['outcome']:
            cand[c] = src[c].values[src.index.get_indexer(cand.index)]
    return src, envelopes, candidates, waterfalls


# ----------------------------------------------------------------------------------------------- forced ZTF photometry

PSF_STAR_SNR = (30.0, 500.0)      # catalog S/N plateaus near 45 brighter than ~18.5 mag (DAOPhot error ~ chi), so 30 keeps every bright star
PSF_STAR_CHI, PSF_STAR_SHARP = 1.2, 0.1
PSF_STAR_ISOLATION = 8.0          # arcsec; in_both has no isolation cut of its own
PSF_STAR_NAN_DIST = 13.0          # px from a masked pixel: a clean 25 px stamp


def psf_stars(src: pd.DataFrame, wf_in_both: 'Waterfall') -> Dict[str, np.ndarray]:
    """Per band, the PSF stars each image's ePSF is built from (`Extracting.psf.build_epsfs`): in_both point sources whose
    band is still two-sided after the confident checks (so ZTF flags 0, chi <= ztf_chi_max, clear of masked pixels and
    bright-star masks, clean PS1 band flags and stack; taken before the Gaia steps, which remove stars), and in that
    band well measured, inside the tight point-source locus, isolated, and clear of masked pixels by a stamp."""
    reach = wf_in_both.mask(wf_in_both.groups.index('population') - 1)            # the last confident step
    point = src.point_source.values & (src.catalog.values == 0)
    lo, hi = PSF_STAR_SNR
    return {b: reach[b] & point & (src[f'{b}_ztf_snr'].values >= lo) & (src[f'{b}_ztf_snr'].values <= hi)
               & (src[f'{b}_ztf_chi'].values <= PSF_STAR_CHI) & (np.abs(src[f'{b}_ztf_sharp'].values) <= PSF_STAR_SHARP)
               & (src.nearest_other_arcsec.values > PSF_STAR_ISOLATION) & (src[f'{b}_ztf_nan_dist'].values > PSF_STAR_NAN_DIST)
            for b in BANDS}


def forced_targets(src: pd.DataFrame, rows: np.ndarray) -> Dict[str, np.ndarray]:
    """Per band, the `rows` (boolean) where forced ZTF photometry can test the limit: PS1 compared against the ZTF
    limit with nothing measured by ZTF. A point source is then judged on the forced magnitude. An extended object is
    judged in Kron, which a PSF fit is not: its forced detection at S/N >= SNR_MIN only shows ZTF has a source there,
    so the band's limit does not apply and the band is dropped (`ztf_checks`: a detection without a Kron)."""
    return {b: rows & (src[f'{b}_cat'].values == 2) & ~ztf_detected(src, b) for b in BANDS}


def apply_forced(src: pd.DataFrame, phot: pd.DataFrame) -> pd.DataFrame:
    """Fill the ZTF side of each (row, band) `Extracting.psf.forced_ztf` measured with its forced flux, as a ZTF
    measurement the rest of the pipeline reads like any other (`ztf_detected`: a finite `{b}_ztf_psf`; D at S/N >=
    SNR_MIN, else L): `{b}_ztf_psf`, `_psf_err`, `_snr`, flags 0, chi and sharp NaN (no DAOPhot fit), `{b}_ztf_forced`
    True. A flux <= 0 (no magnitude) leaves the band as it was: the limit stands."""
    src = src.copy()
    for b in BANDS:
        src[f'{b}_ztf_forced'] = False
        p = phot[(phot.band == b) & np.isfinite(phot.mag)]
        i = src.index.get_indexer(p.index)
        for col, v in ((f'{b}_ztf_psf', p.mag.values), (f'{b}_ztf_psf_err', p.mag_err.values), (f'{b}_ztf_snr', p.snr.values),
                       (f'{b}_ztf_flags', 0), (f'{b}_ztf_chi', np.nan), (f'{b}_ztf_sharp', np.nan), (f'{b}_ztf_forced', True)):
            src.iloc[i, src.columns.get_loc(col)] = v
    return src


FORCED_COLS = ('flux', 'flux_err', 'snr', 'nearest_arcsec', 'corr')     # of `forced_ztf`, stored as `{b}_ztf_forced_<name>`; the magnitude goes in `{b}_ztf_psf` (`apply_forced`)


def rejudge_forced(field_id: int, src: pd.DataFrame, candidates: Dict[str, pd.DataFrame], waterfalls: Dict[str, 'Waterfall'],
                   envelopes, cuts: Cuts = Cuts(), data_dir: Optional[str] = None, n_jobs: Optional[int] = None):
    """Forced ZTF photometry of the in_pstarr candidates (`Extracting.psf.forced_ztf`, at the PS1 position jointly with
    every ZTF detection within 20"), then each re-sorted (`assign_catalogs`) and re-judged (`cut_bands`, `judge_bands`)
    with the field's envelopes as they are; the forced bands never enter an envelope. ZTF's catalog misses a companion
    a few arcsec from a brighter object (DAOPhot folds it into the neighbour), so PS1's detection was being compared
    with a ZTF limit that did not apply. A point source's forced magnitude is compared like a catalog one; an extended
    object's only tells whether ZTF has a source there (`forced_targets`). Returns (src, candidates, phot): `src` with
    every fit's result (`{b}_ztf_forced_<FORCED_COLS>`, NaN where not fit), `{b}_ztf_forced` (the fit fills the ZTF
    side) and, for the re-judged rows, their new `catalog`, statuses and `outcome` (prefixed 'forced ZTF: '); the
    candidate tables, which carry the same columns, with the in_pstarr rows replaced by whatever survives, in the
    catalog it now sorts into."""
    from Extracting.psf import forced_ztf
    rows = np.zeros(len(src), bool); rows[src.index.get_indexer(candidates['in_pstarr'].index)] = True
    targets = forced_targets(src, rows)
    phot = forced_ztf(field_id, src, targets, data_dir, n_jobs)
    cols = {}
    for b in BANDS:
        p = phot[phot.band == b].reindex(src.index)
        for c in FORCED_COLS:
            cols[f'{b}_ztf_forced_{c}'] = p[c].values
    src = _attach(src, cols)
    sub = apply_forced(src[rows], phot)
    sub = annotate_sigma(assign_catalogs(sub, cuts), envelopes)
    wfs = {'all': quality_waterfall(sub, cuts)}
    new = {}
    for c in CATALOG:
        wf, reach = cut_bands(sub, c, cuts)
        new[wf.catalog] = judge_bands(sub, wf, reach, cuts); wfs[wf.catalog] = wf
    sub = annotate_outcomes(sub, wfs, new)
    sub['outcome'] = pd.Categorical('forced ZTF: ' + sub.outcome.astype(str))
    keep = [c for c in sub.columns if c in src.columns]
    src = src.copy()
    for c in keep:                                                         # categoricals: widen before writing the new labels in
        if isinstance(src[c].dtype, pd.CategoricalDtype):
            src[c] = src[c].astype(object)
        src.loc[sub.index, c] = sub[c].values
    for b in BANDS:
        src[f'{b}_ztf_forced'] = False
        src.loc[sub.index, f'{b}_ztf_forced'] = sub[f'{b}_ztf_forced'].values
    for c in [f'{b}_dropped_by' for b in BANDS] + ['outcome']:
        src[c] = pd.Categorical(src[c])
    out = {name: cand for name, cand in candidates.items()}
    out['in_pstarr'] = candidates['in_pstarr'].iloc[:0]
    for name, cand in new.items():
        cand = src.loc[cand.index].assign(catalog=name, n_big_dmag_bands=cand.n_big_dmag_bands.values)
        out[name] = pd.concat([out[name], cand]) if len(cand) else out[name]
    for name in out:                                                       # every candidate table carries the forced columns
        out[name] = src.loc[out[name].index].assign(catalog=name, n_big_dmag_bands=out[name].n_big_dmag_bands.values)
    return src, out, phot


def filter_field(field_id: int, data_dir: Optional[str] = None, cuts: Cuts = Cuts(), save: bool = True, verbose: bool = True,
                 n_jobs: Optional[int] = None):
    """Everything above for one field. Returns (src, envelopes, candidates, waterfalls), the last two keyed by catalog
    name; with `save`, writes them under `<data>/fields/<field>/filter/`."""
    data_dir = data_dir or get_data_path()
    src, envelopes, candidates, waterfalls = filter_prepared(prepare_field(field_id, data_dir, n_jobs), cuts, verbose=verbose)
    if cuts.ztf_forced and len(candidates['in_pstarr']):
        if verbose: print(f"Forced ZTF photometry of {len(candidates['in_pstarr'])} in_pstarr candidates")
        n_before = {k: len(v) for k, v in candidates.items()}
        src, candidates, phot = rejudge_forced(field_id, src, candidates, waterfalls, envelopes, cuts, data_dir, n_jobs)
        if verbose: print(f'  candidates {n_before} -> {dict((k, len(v)) for k, v in candidates.items())}')
    if save:
        out = os.path.join(field_dir(field_id, data_dir), 'filter')
        os.makedirs(out, exist_ok=True)
        src.to_parquet(os.path.join(out, 'objects.parquet'))
        for cname, cand in candidates.items():
            cand.to_parquet(os.path.join(out, f'{cname}_candidates.parquet'))
        for old in [f'{name}_stats.csv' for name in ['all', *CATALOG.values()]]:   # the previous layout's tables
            if os.path.exists(os.path.join(out, old)):
                os.remove(os.path.join(out, old))
        for survey in SURVEY_CHECKS:
            quality_table(src, survey, cuts).to_csv(os.path.join(out, f'quality_{survey}.csv'))
        sort_table(src).to_csv(os.path.join(out, 'sort.csv'))
        catalog_table(src, cuts).to_csv(os.path.join(out, 'catalogs.csv'))
        for m, per_band in envelopes.items():
            for b, env in per_band.items():
                np.savez(os.path.join(out, f'envelope_{m}_{b}.npz'), mag_grid=env.mag_grid, dmag_grid=env.dmag_grid, kde_ys=env.kde_ys)
    return src, envelopes, candidates, waterfalls


def _box_width_for_text(text: str, fontsize: float = 12.5, inches_per_unit: float = 0.5, padding: float = 0.5) -> float:
    """Return the minimum schemdraw Box w needed to contain `text` without clipping.

    Uses TextPath to measure glyph extents, then applies an empirical 1.13× correction
    to match matplotlib's actual rendered width (TextPath underestimates by ~13%).
    """
    fp = FontProperties(size=fontsize)
    max_w_pts = 0.0
    for line in text.split('\n'):
        if line.strip():
            tp = TextPath((0, 0), line, prop=fp)
            bb = tp.get_extents()
            max_w_pts = max(max_w_pts, bb.width)
    text_units = (max_w_pts / 72.0) / inches_per_unit * 1.13
    return max(3.0, text_units + padding)


EXPLAIN_COLS = (['ra', 'dec', 'ztf_idx', 'ps1_idx', 'catalog', 'catalog_reason', 'outcome', 'point_source']
                + [f'{b}_{c}' for b in BANDS for c in ('ztf_status', 'ps1_status', 'sigma', 'dropped_by')]
                + [f'{b}_{side}_{c}' for b in BANDS for side in ('ztf', 'ps1') for c in ('psf', 'psf_err', 'kron', 'kron_err', 'snr')]
                + [f'{b}_ps1_meas' for b in BANDS])                                       # what `band_photometry` reads


def explain(field_id: int, ra: float, dec: float, data_dir: Optional[str] = None, max_arcsec: float = 2.0) -> Optional[pd.Series]:
    """What the last filter run did with the object nearest (ra, dec): its statuses, magnitudes, catalog, the step that
    dropped each band and its outcome, read from the saved object table; None if nothing lies within `max_arcsec`."""
    path = os.path.join(field_dir(field_id, data_dir or get_data_path()), 'filter', 'objects.parquet')
    t = pd.read_parquet(path, columns=EXPLAIN_COLS)
    sep = SkyCoord(t.ra.values * u.deg, t.dec.values * u.deg).separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec
    i = int(np.argmin(sep))
    if sep[i] > max_arcsec:
        print(f'field {field_id}: no object within {max_arcsec}" of ({ra:.5f}, {dec:.5f}); nearest is {sep[i]:.1f}" away')
        return None
    r = t.iloc[i]
    cat = {**CATALOG, -1: NOT_COMPARABLE}[int(r.catalog)]
    fmt = lambda v: f'{v:.2f}' if np.isfinite(v) else '-'
    print(f'field {field_id}: object {sep[i]:.2f}" from ({ra:.5f}, {dec:.5f})  ztf_idx {r.ztf_idx}  ps1_idx {r.ps1_idx}  '
          f'{"point" if r.point_source else "extended"}  catalog: {cat} ({r.catalog_reason})')
    row = t.iloc[[i]]                                       # a one-row frame keeps the dtypes (`.to_frame().T` would not)
    for b in BANDS:
        (zm, _, zs, _), (pm, _, ps, _) = band_photometry(row, b, 'ztf'), band_photometry(row, b, 'ps1')
        print(f'  {b}: ZTF {r[f"{b}_ztf_status"]} {fmt(zm[0])} (S/N {fmt(zs[0])}) | PS1 {r[f"{b}_ps1_status"]} {fmt(pm[0])} '
              f'(S/N {fmt(ps[0])}) | sigma {fmt(r[f"{b}_sigma"])} | {r[f"{b}_dropped_by"]}')
    print(f'  outcome: {r.outcome}')
    return r


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Filter a field, or explain what the last run did with one object.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='filter one field; writes objects, candidates, stats and envelopes under <data>/fields/<field>/filter/')
    r.add_argument('field', type=int); r.add_argument('--data-dir', default=None)
    r.add_argument('--snr-keep', type=float, default=None, help='also apply the measured-sides S/N step at this value')
    r.add_argument('--n-jobs', type=int, default=None, help='processes for the forced ZTF photometry (default: SLURM_CPUS_PER_TASK, else 1)')
    e = sub.add_parser('explain', help='the object nearest a position: statuses, magnitudes, the step that dropped each band, outcome')
    e.add_argument('field', type=int); e.add_argument('ra', type=float); e.add_argument('dec', type=float)
    e.add_argument('--data-dir', default=None); e.add_argument('--max-arcsec', type=float, default=2.0)
    a = ap.parse_args()
    if a.cmd == 'run':
        _src, _env, _cands, _wfs = filter_field(a.field, a.data_dir, Cuts(snr_keep=a.snr_keep), save=True, verbose=True, n_jobs=a.n_jobs)
        print('candidates:', {k: len(v) for k, v in _cands.items()}, flush=True)
    else:
        explain(a.field, a.ra, a.dec, a.data_dir, a.max_arcsec)
