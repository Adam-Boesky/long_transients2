"""Filter one field for long-duration transients: ZTF deep-reference objects against the PS1 DR2 stack catalog.

Input: the field tables from `Extracting.field_tables`, one row per ZTF object with its PS1 match, or per unmatched
PS1 object. Each band of each object goes through these steps in order:

  1. quality      each survey's side passes its checks or is unusable, X (`ztf_checks`, `ps1_checks`,
                  `quality_filters`);
  2. detection    a usable side is D (S/N >= SNR_MIN), L (measured below it) or U (nothing measured: the survey's
                  limit stands in) (`detection_status`);
  3. sorting      the (ZTF, PS1) pair sets what the band compares (`COMPARISON`), and the bands set the object's
                  catalog: in_both, in_ztf, in_pstarr or not comparable (`object_catalog`). A limit is the magnitude
                  at which a survey recovers LIMIT_COMPLETENESS of point sources (`annotate_limits`);
  4. confident    per-catalog checks that the object is real (`real_checks`, `branch_band_checks`);
  5. population   no Gaia proper motion or parallax at `gaia_nsigma` (`population_checks`);
  6. envelopes    per band and morphology, a KDE of dmag = ZTF - PS1 over magnitude, from the two-sided bands that
                  pass step 4 (`kde_envelopes`);
  7. interesting  |sigma| > SIGMA_BOUNDARY against the envelope in >= 2 bands of the same sign (`interesting_filters`);
  8. forced       each in_pstarr candidate is PSF-fit on the ZTF image and judged again (`rejudge_forced`).

A dropped band stays dropped, and an object leaves once fewer than two bands remain (`Tally`). Morphology is one
decision per object (`point_source`): point sources are judged on PSF magnitudes, extended objects on Kron. Each
object's record is `{b}_dropped_by` and `outcome` (`Tally.annotate`); `explain` reads them back by position. The
counts after every step are `steps.csv` (`Tally.table`).

Files: filter_field.py (the run), filters.py (`Cuts`, the constants, every rule), tally.py (where everything
leaves), envelope.py (envelopes and sigma), forced.py (step 8), report.py (tables and flowcharts). The Gaia table
comes from `Extracting.gaia`, the bright-star mask columns from the build
(`Extracting.bright_stars.annotate_bright_stars`).

    python -m Filtering.filter_field run <field>
    python -m Filtering.filter_field explain <field> <ra> <dec>
"""
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree

from Extracting.gaia import GAIA_OBS_EPOCH, field_box, gaia_field, gaia_positions
from Extracting.ps1_stack import BANDS
from Extracting.utils import attach_columns, chord_to_arcsec, get_data_path, sky_xyz
from Extracting.ztf_objects import field_dir
from Filtering.filters import (CATALOG, NOT_COMPARABLE, Cuts, annotate_limits, annotate_morphology, assign_catalogs,
    band_photometry, best_filters, compared_filters, confident_filters, floor_err, floor_flux_err, floor_snr, forced_filters,
    interesting_filters, measured_filters, passes_all, population_filters, quality_filters, GAIA_SIDES)
from Filtering.envelope import annotate_sigma, fit_envelopes
from Filtering.forced import FORCED_COLS, apply_forced, forced_targets
from Filtering.tally import Tally
from Filtering.report import FORCED_STAGE, SURVEY_CHECKS, quality_table, sort_table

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
    return attach_columns(src, cols)


# ----------------------------------------------------------------------------------------------- Gaia

GAIA_MATCH_ARCSEC = 1.5         # match radius, the site's (source_db.constants.MATCH_RADIUS_ARCSEC)
GAIA_CANDIDATES = 4             # Gaia sources near an object, each then placed at the object's own epoch
PS1_EPOCH = 2012.5              # epoch of a PS1 position without a stack epoch of its own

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


def nearest_gaia(gaia: pd.DataFrame, ra: np.ndarray, dec: np.ndarray, epoch: np.ndarray, rough_epoch: float) -> Tuple[np.ndarray, np.ndarray]:
    """(Gaia row, separation in arcsec) of the Gaia source nearest each (ra, dec) with Gaia moved to that object's
    `epoch`: the nearest few at `rough_epoch`, each then placed at the object's own."""
    k = min(GAIA_CANDIDATES, len(gaia))
    xyz = sky_xyz(ra, dec)
    cand = cKDTree(sky_xyz(*gaia_positions(gaia, rough_epoch))).query(xyz, k=k)[1].reshape(len(ra), k)
    gra, gdec = gaia_positions(gaia.iloc[cand.ravel()], np.repeat(epoch, k))
    d = chord_to_arcsec(np.linalg.norm(sky_xyz(gra, gdec) - np.repeat(xyz, k, axis=0), axis=1)).reshape(len(ra), k)
    best, rows = d.argmin(axis=1), np.arange(len(ra))
    return cand[rows, best], d[rows, best]


def annotate_gaia(src: pd.DataFrame, gaia: pd.DataFrame, max_arcsec: float = GAIA_MATCH_ARCSEC) -> pd.DataFrame:
    """Nearest Gaia DR4 source within `max_arcsec` on each side an object has (GAIA_SIDES): its ZTF position with Gaia
    at GAIA_OBS_EPOCH (`gaia_ztf_*`), and its PS1 position with Gaia at the object's PS1 stack epoch, PS1_EPOCH where
    it has none (`gaia_ps1_*`). Each side adds `sep_arcsec`, `g`, the proper motion and parallax columns the
    population cut reads, and the GAIA_EXTRA columns."""
    ps1_epoch = src.ps1_epoch.values.astype(float)
    sides = {'ztf': (src.ztf_idx.values >= 0, src.ra.values, src.dec.values, np.full(len(src), GAIA_OBS_EPOCH), GAIA_OBS_EPOCH),
             'ps1': (np.isfinite(src.ps1_ra.values.astype(float)), src.ps1_ra.values.astype(float), src.ps1_dec.values.astype(float),
                     np.where(np.isfinite(ps1_epoch), ps1_epoch, PS1_EPOCH), PS1_EPOCH)}
    assert tuple(sides) == GAIA_SIDES
    cols = {}
    for side, (has, ra, dec, epoch, rough_epoch) in sides.items():
        idx, sep, rows = np.zeros(len(src), int), np.full(len(src), np.inf), np.flatnonzero(has)
        if len(gaia) and len(rows):
            idx[rows], sep[rows] = nearest_gaia(gaia, ra[rows], dec[rows], epoch[rows], rough_epoch)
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
        cols.update({f'gaia_{side}_sep_arcsec': np.where(ok, sep, np.nan).astype(np.float32), f'gaia_{side}_g': take('phot_g_mean_mag'),
                     f'gaia_{side}_pm': take('pm'), f'gaia_{side}_pmra': take('pmra'), f'gaia_{side}_pmdec': take('pmdec'),
                     f'gaia_{side}_pmra_err': take('pmra_error'), f'gaia_{side}_pmdec_err': take('pmdec_error'),
                     f'gaia_{side}_parallax_over_error': take('parallax_over_error'),
                     **{out.replace('gaia_', f'gaia_{side}_', 1): take(col, dtype) for col, out, dtype in GAIA_EXTRA}})
    return attach_columns(src, cols)


# ----------------------------------------------------------------------------------------------- the run

def prepare_field(field_id: int, data_dir: Optional[str] = None) -> pd.DataFrame:
    """The field's table with everything that does not depend on the cuts: the merged table with its error floors
    (`load_merged`), its Gaia match (`annotate_gaia`) and the neighbours that hide PS1 objects from ZTF
    (`Extracting.blend.annotate_blends`)."""
    from Extracting.blend import annotate_blends, field_blend_grids     # deferred: pulls in the Kron code
    data_dir = data_dir or get_data_path()
    src = load_merged(field_id, data_dir)
    src = annotate_gaia(src, gaia_field(field_id, data_dir, box=field_box(src)))
    src = annotate_blends(src, field_blend_grids(field_id, data_dir))
    return src


def filter_prepared(base: pd.DataFrame, cuts: Cuts = Cuts(), verbose: bool = True, envelopes: Optional[dict] = None,
                    point: Optional[np.ndarray] = None):
    """The filter on a `prepare_field` table (left unmodified), every step in order: limits and morphology, the
    quality filters, the sort into catalogs (`assign_catalogs`), then each catalog's filters. Run twice per field.
    The first pass, over every object, fits the envelopes to the bands left after the confident filters. The forced
    pass (`rejudge_forced`), over the objects re-measured by forced ZTF photometry, is given the field's `envelopes`
    and each object's morphology (`point`), and adds the forced filter.

    Returns (src, envelopes, candidates, steps): `src` with every object's record, the candidates by catalog name,
    and the step table (`Tally.table`)."""
    forced_pass = envelopes is not None
    if verbose: print(f'Filtering {len(base):,} objects')
    src = annotate_morphology(annotate_limits(base), point)
    tally = Tally(len(src))

    ztf_quality, ps1_quality = quality_filters(src, 'ztf', cuts), quality_filters(src, 'ps1', cuts)
    tally.apply(measured_filters(src) + ztf_quality + ps1_quality)

    src = assign_catalogs(src, passes_all(ztf_quality), passes_all(ps1_quality))   # the sides that passed are sorted
    tally.catalog = src.catalog.values
    tally.apply(compared_filters(src))
    for catalog in CATALOG:
        tally.apply(confident_filters(src, catalog, cuts), catalog)

    if not forced_pass:
        envelopes = fit_envelopes(src, tally.bands, cuts)
    src = annotate_sigma(src, envelopes)

    population = population_filters(src, cuts)
    for catalog in CATALOG:
        if forced_pass:
            tally.apply(forced_filters(src), catalog)
        tally.apply(population, catalog)
        tally.apply(interesting_filters(src, tally.bands), catalog)
        tally.apply(best_filters(src, tally.bands, cuts), catalog)

    src = tally.annotate(src)
    return src, envelopes, tally.candidates(src), tally.table()


def rejudge_forced(field_id: int, src: pd.DataFrame, candidates: Dict[str, pd.DataFrame], envelopes,
                   cuts: Cuts = Cuts(), data_dir: Optional[str] = None, n_jobs: Optional[int] = None):
    """Step 8: forced ZTF photometry of the in_pstarr candidates (`Extracting.psf.forced_ztf`), each then sorted
    (`assign_catalogs`) and filtered again (`filter_prepared`) with the field's envelopes and its morphology unchanged.
    Returns (src, candidates, phot, steps): `src` with the fit columns and the re-judged rows' new catalog and record
    (`outcome` prefixed 'forced ZTF: '); `candidates` with the in_pstarr rows replaced by the survivors; `steps`, the
    second pass's step table (`Tally.table`)."""
    from Extracting.psf import forced_ztf
    rows = np.zeros(len(src), bool); rows[src.index.get_indexer(candidates['in_pstarr'].index)] = True
    phot = forced_ztf(field_id, src, forced_targets(src, rows), data_dir, n_jobs)
    cols = {}
    for b in BANDS:
        p = phot[phot.band == b].reindex(src.index)
        for c in FORCED_COLS:
            cols[f'{b}_ztf_forced_{c}'] = p[c].values
    src = attach_columns(src, cols)

    # the second pass, over the re-measured rows only: a forced PSF magnitude must not change the morphology
    sub, _, survivors, steps = filter_prepared(apply_forced(src[rows], phot), cuts, verbose=False, envelopes=envelopes,
                                               point=src.point_source.values[rows])
    sub['outcome'] = pd.Categorical('forced ZTF: ' + sub.outcome.astype(str))

    # written back into the field's table and its candidates
    src = src.copy()
    for c in [c for c in sub.columns if c in src.columns]:
        if isinstance(src[c].dtype, pd.CategoricalDtype):                  # widen before writing the new labels in
            src[c] = src[c].astype(object)
        src.loc[sub.index, c] = sub[c].values
    for b in BANDS:
        src[f'{b}_ztf_forced'] = False
        src.loc[sub.index, f'{b}_ztf_forced'] = sub[f'{b}_ztf_forced'].values
    for c in [f'{b}_dropped_by' for b in BANDS] + ['outcome']:
        src[c] = pd.Categorical(src[c])
    out = {}
    for name in candidates:                                                # every candidate table carries the forced columns
        first_pass = candidates[name].iloc[:0] if name == 'in_pstarr' else candidates[name]
        both = pd.concat([first_pass.n_big_dmag_bands, survivors[name].n_big_dmag_bands])
        out[name] = src.loc[both.index].assign(catalog=name, n_big_dmag_bands=both.values)
    return src, out, phot, steps


STAGES = ('first pass', FORCED_STAGE)       # `steps.csv`: the filter over every object, then over the re-measured in_pstarr candidates


def filter_field(field_id: int, data_dir: Optional[str] = None, cuts: Cuts = Cuts(), save: bool = True, verbose: bool = True,
                 n_jobs: Optional[int] = None):
    """Everything above for one field, then the forced ZTF step (`rejudge_forced`). Returns (src, envelopes,
    candidates, steps); with `save`, writes them under `<data>/fields/<field>/filter/`. `steps` has one row per
    (stage, catalog, step): the objects and the bands of each kind left after it."""
    data_dir = data_dir or get_data_path()
    src, envelopes, candidates, steps = filter_prepared(prepare_field(field_id, data_dir), cuts, verbose=verbose)
    steps = {STAGES[0]: steps}
    if cuts.ztf_forced and len(candidates['in_pstarr']):
        if verbose: print(f"Forced ZTF photometry of {len(candidates['in_pstarr'])} in_pstarr candidates")
        n_before = {k: len(v) for k, v in candidates.items()}
        src, candidates, phot, steps[STAGES[1]] = rejudge_forced(field_id, src, candidates, envelopes, cuts, data_dir, n_jobs)
        if verbose: print(f'  candidates {n_before} -> {dict((k, len(v)) for k, v in candidates.items())}')
    steps = pd.concat(steps, names=['stage']).reset_index(level='stage').reset_index(drop=True)
    if save:
        out = os.path.join(field_dir(field_id, data_dir), 'filter')
        os.makedirs(out, exist_ok=True)
        src.to_parquet(os.path.join(out, 'objects.parquet'))
        for cname, cand in candidates.items():
            cand.to_parquet(os.path.join(out, f'{cname}_candidates.parquet'))
        for old in ['catalogs.csv'] + [f'{name}_stats.csv' for name in ['all', *CATALOG.values()]]:   # earlier layouts' tables
            if os.path.exists(os.path.join(out, old)):
                os.remove(os.path.join(out, old))
        steps.to_csv(os.path.join(out, 'steps.csv'), index=False)
        for survey in SURVEY_CHECKS:
            quality_table(src, survey, cuts).to_csv(os.path.join(out, f'quality_{survey}.csv'))
        sort_table(src).to_csv(os.path.join(out, 'sort.csv'))
        for m, per_band in envelopes.items():
            for b, env in per_band.items():
                np.savez(os.path.join(out, f'envelope_{m}_{b}.npz'), mag_grid=env.mag_grid, dmag_grid=env.dmag_grid, kde_ys=env.kde_ys)
    return src, envelopes, candidates, steps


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
    r = sub.add_parser('run', help='filter one field; writes objects, candidates, the step and check tables and envelopes under <data>/fields/<field>/filter/')
    r.add_argument('field', type=int); r.add_argument('--data-dir', default=None)
    r.add_argument('--snr-keep', type=float, default=None, help='also apply the measured-sides S/N step at this value')
    r.add_argument('--n-jobs', type=int, default=None, help='processes for the forced ZTF photometry (default: SLURM_CPUS_PER_TASK, else 1)')
    e = sub.add_parser('explain', help='the object nearest a position: statuses, magnitudes, the step that dropped each band, outcome')
    e.add_argument('field', type=int); e.add_argument('ra', type=float); e.add_argument('dec', type=float)
    e.add_argument('--data-dir', default=None); e.add_argument('--max-arcsec', type=float, default=2.0)
    a = ap.parse_args()
    if a.cmd == 'run':
        _src, _env, _cands, _steps = filter_field(a.field, a.data_dir, Cuts(snr_keep=a.snr_keep), save=True, verbose=True, n_jobs=a.n_jobs)
        print('candidates:', {k: len(v) for k, v in _cands.items()}, flush=True)
    else:
        explain(a.field, a.ra, a.dec, a.data_dir, a.max_arcsec)
