"""Filter one field for long-duration transients: ZTF deep-reference objects against the PS1 DR2 stack catalog.

Input: the field tables from `Extracting.field_tables`, one row per ZTF object with its PS1 match, or per unmatched
PS1 object. Each band of each object goes through these steps in order:

  1. quality      each survey's side passes its checks or is unusable, X (`ztf_checks`, `ps1_checks`);
  2. detection    a usable side is D (S/N >= SNR_MIN), L (measured below it) or U (nothing measured: the survey's
                  limit stands in) (`detection_status`);
  3. sorting      the (ZTF, PS1) pair sets what the band compares (`COMPARISON`), and the bands set the object's
                  catalog: in_both, in_ztf, in_pstarr or not comparable (`object_catalog`). A limit is the magnitude
                  at which a survey recovers LIMIT_COMPLETENESS of point sources (`completeness_limits`);
  4. confident    per-catalog checks that the object is real (`real_checks`, `branch_band_checks`);
  5. population   no Gaia proper motion or parallax at GAIA_NSIGMA (`population_checks`);
  6. envelopes    per band and morphology, a KDE of dmag = ZTF - PS1 over magnitude, from the two-sided bands that
                  pass step 4 (`kde_envelopes`);
  7. interesting  |sigma| > SIGMA_BOUNDARY against the envelope in >= 2 bands of the same sign (`judge_bands`);
  8. forced       each in_pstarr candidate is PSF-fit on the ZTF image and judged again (`rejudge_forced`).

A dropped band stays dropped, and an object leaves once fewer than two bands remain. Morphology is one decision per
object (`point_source`): point sources are judged on PSF magnitudes, extended objects on Kron. Each object's record
is `{b}_dropped_by` and `outcome` (`annotate_outcomes`); `explain` reads them back by position.

Files: filter_field.py (the run), filters.py (`Cuts`, the constants, every rule), envelope.py (envelopes and sigma),
forced.py (step 8), report.py (tables and flowcharts).

    python -m Filtering.filter_field run <field>
    python -m Filtering.filter_field explain <field> <ra> <dec>
"""
import glob
import os
import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree

from Extracting.field_tables import BANDS, field_dir
from Extracting.utils import chord, chord_to_arcsec, get_data_path, sky_xyz
from Extracting import ps1_skycells
from Filtering.filters import (BLEED_GROWTH, BLEED_L16, BRIGHT_STAR_G_MAX, CATALOG, GAIA_CANDIDATES,
    GAIA_MATCH_ARCSEC, GAIA_OBS_EPOCH, MORPHOLOGIES, NOT_COMPARABLE, PS1_EPOCH, SELF_ARCSEC, SPIKE_GROWTH, SPIKE_L16,
    SPIKE_PA, SPIKE_WIDTH_ARCSEC, STAR_R16, STAR_R_GROWTH, annotate_outcomes, assign_catalogs, _attach,
    band_photometry, cut_bands, Cuts, floor_err, floor_flux_err, floor_snr, judge_bands, morphology,
    quality_waterfall)
from Filtering.envelope import annotate_sigma, clip_envelope_sample, envelope_tables, kde_envelopes
from Filtering.forced import psf_stars, rejudge_forced
from Filtering.report import SURVEY_CHECKS, catalog_table, quality_table, sort_table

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
        raw_err = src[f'{b}_ps1_flux_err'].values
        err = floor_flux_err(flux, raw_err)
        cols[f'{b}_ps1_flux_err'] = err
        meas = np.isfinite(flux) & (raw_err > 0)                      # the catalog's own error: the floor makes every error positive
        cols[f'{b}_ps1_meas'] = meas
        cols[f'{b}_ps1_snr'] = np.where(meas, flux / np.where(err > 0, err, 1.0), np.nan)
    return _attach(src, cols)


# ----------------------------------------------------------------------------------------------- Gaia

GAIA_PAD_DEG = 0.4              # the Gaia table reaches this far past the images, for the brightest stars' masks
# (Gaia DR4 column, output column, dtype) carried onto each matched object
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
    """The field's Gaia DR4 table (`gaia_path`), read by the astrometry match and the bright-star mask. If missing, it
    is cut from the DR4 mirror over `box` = (ra0, ra1, dec0, dec1) and saved; the mirror lives on Cannon
    (`tools/prefetch_gaia.py`)."""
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
    (`position_epoch`: ~2021 for a ZTF object, ~2012 for a PS1-only one). Adds `gaia_sep_arcsec`, `gaia_g`, the proper
    motion and parallax columns the population cut reads, and the GAIA_EXTRA columns."""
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


# ----------------------------------------------------------------------------------------------- bright stars

def bright_star_radius(g: np.ndarray) -> np.ndarray:
    """Mask radius (arcsec) around a star of Gaia G magnitude `g`: STAR_R16 * STAR_R_GROWTH ** (16 - G), i.e. 3.90 at
    G = 16, 8.7 at 14, 44 at 10."""
    return STAR_R16 * STAR_R_GROWTH ** (16.0 - np.asarray(g, float))


def bright_stars(field_id: int, data_dir: Optional[str] = None, box: Optional[Tuple[float, float, float, float]] = None,
                 gaia: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Gaia stars with G < BRIGHT_STAR_G_MAX over the field (`ra`, `dec`, `phot_g_mean_mag`), moved to GAIA_OBS_EPOCH by
    their proper motions, where the ZTF images saw them."""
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


def spike_length(mag: np.ndarray, bleed: bool = False) -> np.ndarray:
    """Length in arcsec of a bright star's diffraction-spike strips, or of its bleed trail: L16 x growth^(16 - G).
    Measured on field 860's r reference images as where an arm drops below the Kron segmentation threshold, with L16
    raised to cover ~95% of stars (~90% for the trail); Notebooks/star_mask_860, section 4."""
    L16, growth = (BLEED_L16, BLEED_GROWTH) if bleed else (SPIKE_L16, SPIKE_GROWTH)
    return L16 * growth ** (16.0 - np.asarray(mag, float))


def ztf_columns(field_id: int, ra: np.ndarray, dec: np.ndarray, data_dir: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(column_pa, bleed_arm) at each position, from the reference quadrant it lies deepest inside. `column_pa`:
    position angle (deg, N through E) of the detector columns. `bleed_arm`: the SPIKE_PA arm a bleed trail runs along
    (0 on quadrants 1-2, 180 on 3-4). Zeros and NaN, with a warning, without reference images."""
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


def annotate_blends(src: pd.DataFrame, grids) -> pd.DataFrame:
    """Per band, for every PS1 object ZTF's catalog does not have in it and a brighter matched neighbour hides in ZTF,
    that neighbour: `{b}_ztf_blend_arcsec`, `{b}_ztf_blend_dmag` and `{b}_ztf_blend_limit_arcsec`; NaN where nothing
    hides it (`Extracting.blend.blend_columns`, with the field's `grids`: `Extracting.blend.field_blend_grids`)."""
    from Extracting.blend import blend_columns
    return _attach(src, blend_columns(src, grids))


def annotate_bright_stars(src: pd.DataFrame, stars: pd.DataFrame, out_to: float = 3.0) -> pd.DataFrame:
    """Adds `bright_star_d_over_R` (distance to the nearest bright star in units of its mask radius; inf beyond `out_to`
    radii) and `in_star_spike` (inside one of a star's eight spike strips, oriented along the detector columns at the
    star, `ztf_columns`; the bleed arm gets its longer length). A star within SELF_ARCSEC is the object itself."""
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


# ----------------------------------------------------------------------------------------------- the run

def field_box(src: pd.DataFrame, pad_deg: float = GAIA_PAD_DEG) -> Tuple[float, float, float, float]:
    """(ra0, ra1, dec0, dec1) around the objects, padded by GAIA_PAD_DEG for the brightest stars' masks; a
    field across RA = 0 gives ra0 < 0."""
    ra, dec = src.ra.values, src.dec.values
    if ra.max() - ra.min() > 180:                           # across RA = 0: shift the western half below zero
        ra = np.where(ra > 180, ra - 360, ra)
    return float(ra.min() - pad_deg), float(ra.max() + pad_deg), float(dec.min() - pad_deg), float(dec.max() + pad_deg)


def prepare_field(field_id: int, data_dir: Optional[str] = None, n_jobs: Optional[int] = None) -> pd.DataFrame:
    """Everything that does not depend on the cuts: the merged table with its Gaia match, PS1 skycell coverage,
    bright-star distances and spikes, and the brighter neighbour ZTF would have merged each object into
    (`annotate_blends`). Also builds and caches each reference image's ePSF and blend grid, in `n_jobs` processes."""
    from Extracting.blend import build_blend_grids, field_blend_grids
    from Extracting.epsf import build_epsfs
    data_dir = data_dir or get_data_path()
    base = load_merged(field_id, data_dir)
    gaia = gaia_field(field_id, data_dir, box=field_box(base))
    stars = bright_stars(field_id, data_dir, gaia=gaia)
    stars['column_pa'], stars['bleed_arm'] = ztf_columns(field_id, stars.ra.values, stars.dec.values, data_dir)
    base = annotate_bright_stars(annotate_skycells(annotate_gaia(base, gaia)), stars)
    sorted_ = assign_catalogs(base)
    build_epsfs(field_id, sorted_, psf_stars(sorted_, cut_bands(sorted_, 0)[0]), data_dir, n_jobs)
    build_blend_grids(field_id, sorted_, data_dir, n_jobs)
    return annotate_blends(base, field_blend_grids(field_id, data_dir))


def filter_prepared(base: pd.DataFrame, cuts: Cuts = Cuts(), verbose: bool = True):
    """The filter on a `prepare_field` table (left unmodified): catalogs, the quality stage, each catalog's chain up to
    the |sigma| cut, the envelopes (from the two-sided bands that pass the confident checks, before the Gaia checks),
    then sigma and the |sigma| rule. Returns (src, envelopes, candidates, waterfalls); `waterfalls['all']` is the
    shared quality stage."""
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


def filter_field(field_id: int, data_dir: Optional[str] = None, cuts: Cuts = Cuts(), save: bool = True, verbose: bool = True,
                 n_jobs: Optional[int] = None):
    """Everything above for one field. Returns (src, envelopes, candidates, waterfalls), the last two keyed by catalog
    name; with `save`, writes them under `<data>/fields/<field>/filter/`."""
    data_dir = data_dir or get_data_path()
    src, envelopes, candidates, waterfalls = filter_prepared(prepare_field(field_id, data_dir, n_jobs), cuts, verbose=verbose)
    if cuts.ztf_forced and len(candidates['in_pstarr']):
        if verbose: print(f"Forced ZTF photometry of {len(candidates['in_pstarr'])} in_pstarr candidates")
        n_before = {k: len(v) for k, v in candidates.items()}
        src, candidates, phot = rejudge_forced(field_id, src, candidates, envelopes, cuts, data_dir, n_jobs)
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


EXPLAIN_COLS = (['ra', 'dec', 'ztf_idx', 'ps1_idx', 'catalog', 'catalog_reason', 'outcome', 'point_source']
                + [f'{b}_{c}' for b in BANDS for c in ('ztf_status', 'ps1_status', 'sigma', 'dropped_by')]
                + [f'{b}_{side}_{c}' for b in BANDS for side in ('ztf', 'ps1') for c in ('psf', 'psf_err', 'kron', 'kron_err', 'snr')]
                + [f'{b}_ps1_meas' for b in BANDS] + [f'{b}_ztf_forced' for b in BANDS])                                       # what `band_photometry` reads


def explain(field_id: int, ra: float, dec: float, data_dir: Optional[str] = None, max_arcsec: float = 2.0) -> Optional[pd.Series]:
    """What the last filter run did with the object nearest (ra, dec): its statuses, magnitudes, catalog, the step that
    dropped each band and its outcome, read from the saved object table; None if nothing lies within `max_arcsec`."""
    path = os.path.join(field_dir(field_id, data_dir or get_data_path()), 'filter', 'objects.parquet')
    import pyarrow.parquet as pq
    have = set(pq.read_schema(path).names)                  # the forced columns exist only once a forced fit has run
    t = pd.read_parquet(path, columns=[c for c in EXPLAIN_COLS if c in have])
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
    r = sub.add_parser('run', help='filter one field; writes objects, candidates, the check tables and envelopes under <data>/fields/<field>/filter/')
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
