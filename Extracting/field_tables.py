"""Build a field's tables from the per-quadrant ZTF reference products and the PS1 stack catalog (`build_field`).

  1. per band: each quadrant's DAOPhot catalog, concatenated and deduplicated in the overlaps (`field_band`);
  2. the bands merged into ZTF objects by mutual nearest neighbour at MATCH_ARCSEC (`merge_bands`), the detections
     the peak culling keeps first (`cull_detections`);
  3. the PS1 stack catalog over the field (`ps1_field`) and PS1's coverage around every object (`annotate_ps1_coverage`);
  4. objects matched to PS1 at MATCH_ARCSEC, the culling-kept objects first (`match_ps1`);
  5. Kron photometry on the ZTF images, per quadrant and band (`kron_pass`); every radius is measured on the ZTF
     image, never taken from PS1;
  6. the merged table (`merge_tables`): one row per ZTF object, carrying its PS1 match's columns if it has one, then
     one row per unmatched PS1 object. Two lookups at every row's position are added as columns: the PS1 skycell it
     falls on (`ps1_skycells.annotate_skycells`) and whether it lies in a bright star's mask
     (`bright_stars.annotate_bright_stars`);
  7. each reference image's ePSF, from the merged table's clean, isolated point sources, or those isolated from all but
     faint neighbours where they are too few or give an unsound ePSF (`epsf.build_epsfs`), and from it the image's
     blend grid (`blend.build_blend_grids`).

Files: ztf_objects.py (steps 1-2 and each image's mask, depth and coverage), ztf_kron.py (step 5), bright_stars.py (the
bright stars: they seed their own basins and mask the objects around them), this file (PS1, the merged table, the driver).
"""
import argparse
import os
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import ps1_skycells, ps1_stack
from .blend import build_blend_grids
from .epsf import build_epsfs, psf_stars
from .bright_stars import annotate_bright_stars, bright_star_table
from .ps1_stack import BANDS
from .utils import at, attach_columns, chord, chord_to_arcsec, sky_xyz
from .ztf_objects import (DEPTH_COLS, MATCH_ARCSEC, field_band, field_dir, field_quadrants, merge_bands, quadrant_name,
    mutual_nearest, _quadrant_sky_grid, ztf_coverage)
from .ztf_kron import cull_detections, kept_objects, kron_pass

PS1_COVERAGE_ARCMIN = 1.0          # PS1's band-b stack reaches a position if it measured some object in b this close (the old pipeline's 1' rule)


# ----------------------------------------------------------------------------------------------- PS1

def annotate_ps1_coverage(ztf: pd.DataFrame, ps1: pd.DataFrame) -> pd.DataFrame:
    """Adds PS1's coverage at each ZTF object, per band: `{b}_ps1_covered` (a PS1 object measured in b within
    PS1_COVERAGE_ARCMIN). Pass the untrimmed partition catalog, so objects at the field's edge see their neighbours."""
    pos, p = sky_xyz(ztf.ra.values, ztf.dec.values), sky_xyz(ps1.ra.values, ps1.dec.values)
    out = {}
    for b in BANDS:
        meas = np.isfinite(ps1[f'{b}PSFFlux'].values) & (ps1[f'{b}PSFFluxErr'].values > 0)
        out[f'{b}_ps1_covered'] = (np.isfinite(cKDTree(p[meas]).query(pos, k=1, distance_upper_bound=chord(PS1_COVERAGE_ARCMIN * 60))[0])
                                   if meas.any() else np.zeros(len(pos), bool))
    return attach_columns(ztf, out)


def ps1_partitions(field: int, quadrants: Iterable[Tuple[int, int]], data_dir: Optional[str] = None, stack: Optional[str] = None) -> pd.DataFrame:
    """The cleaned stack catalog of every PS1 partition under the field's reference images (`ps1_stack.objects`),
    untrimmed."""
    grid = [_quadrant_sky_grid(field, ccd, qid, data_dir) for ccd, qid in quadrants]
    return ps1_stack.objects(np.concatenate([g[0] for g in grid]), np.concatenate([g[1] for g in grid]), stack).reset_index(drop=True)


def ps1_field(field: int, quadrants: Iterable[Tuple[int, int]], data_dir: Optional[str] = None,
              stack: Optional[str] = None, n_jobs: int = 1, full: Optional[pd.DataFrame] = None,
              cov: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The field's PS1 objects: the cleaned stack catalog of its partitions (`ps1_partitions`, or `full`), restricted to
    objects inside some image, with `ztf_coverage` (`cov`, if already computed). Objects on
    masked pixels stay, as possible counterparts. Returns (the field's objects, the untrimmed partition catalog)."""
    quadrants = list(quadrants)
    if full is None:
        full = ps1_partitions(field, quadrants, data_dir, stack)
    if cov is None:
        cov = ztf_coverage(full.ra.to_numpy(), full.dec.to_numpy(), field, quadrants, data_dir, n_jobs)
    cat = pd.concat([full, cov.drop(columns='on_image')], axis=1)
    return cat[cov.on_image.values].sort_values('PanSTARR_ID').reset_index(drop=True), full


# ----------------------------------------------------------------------------------------------- merged table

def _julian_year(mjd: np.ndarray) -> np.ndarray:
    return 2000.0 + (np.asarray(mjd, float) - 51544.5) / 365.25


PS1_ENTRY_COLS = ('ra', 'dec', 'objid', 'qualityFlag', 'nStackDetections', 'nDetections', 'n_primary_rows', 'epoch')   # carried as ps1_{c} and {b}_ps1_{c}


def merge_tables(bands: Dict[str, pd.DataFrame], ztf: pd.DataFrame, ps1: pd.DataFrame, matches: pd.DataFrame,
                 kept: np.ndarray, seeded: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
    """One row per object: every ZTF object with its PS1 match, then every PS1 object no ZTF object draws on. Values are
    as measured (no error floor). Columns: docs/object_columns.md.

    ZTF, per band: values from the detection's row in `ztf_{b}`; the image columns (`{b}_ccd`, `{b}_qid`, depth) are
    the detection's image, else the one `ztf_coverage` chose; with no detection, the Kron columns come from `seeded`
    (`{b}_ztf_kron_seeded`).

    PS1, per band: values and PS1_ENTRY_COLS from the row `match_ps1` gave that band (`{b}_ps1_idx`); the object-
    level columns from `ps1_idx`. A PS1 row any object draws on is not a PS1-only object.

    Missing: -1 / NaN / 0; PS1's integer columns keep PS1's MISSING (read with `ps1_stack.flag_set` /
    `ps1_stack.count`). `ztf_own_peak`: the object matches PS1 or the culling kept it (`kept`). `ps1_epoch`: Julian
    year of the PS1 position."""
    obj_ps1 = np.full(len(ztf), -1); obj_ps1[matches.ztf_obj.values] = matches.ps1.values
    sep = np.full(len(ztf), np.nan); sep[matches.ztf_obj.values] = matches.sep_arcsec.values
    used = np.zeros(len(ps1), bool); used[matches.ps1.values] = True
    for b in BANDS:
        used[matches[f'{b}_ps1'].values[matches[f'{b}_ps1'].values >= 0]] = True
    ps1_only = np.flatnonzero(~used)
    n_z, n_p = len(ztf), len(ps1_only)
    ps1_idx = np.concatenate([obj_ps1, ps1_only])
    has_ps1 = ps1_idx >= 0
    pi = np.where(has_ps1, ps1_idx, 0)
    from_ps1 = lambda values, fill: np.where(has_ps1, values[pi], fill)
    entry = {                                                             # what a PS1 row says about itself: (values, fill), per object and per band
        'ra': (ps1.ra.values, np.nan), 'dec': (ps1.dec.values, np.nan),
        'objid': (ps1.PanSTARR_ID.values.astype(np.int64), -1),
        'qualityFlag': (ps1.qualityFlag.fillna(0).values.astype(np.int64), 0),
        'nStackDetections': (ps1.nStackDetections.fillna(0).values.astype(np.int16), 0),
        'nDetections': (ps1.nDetections.fillna(0).values.astype(np.int32), 0),   # single-exposure detections, all PS1 filters
        'n_primary_rows': (ps1.n_primary_rows.fillna(0).values.astype(np.int16), 0),
        'epoch': (_julian_year(ps1[[f'{b}Epoch' for b in BANDS]].mean(axis=1).fillna(ps1.epochMean).values).astype(np.float32), np.float32(np.nan)),
    }
    assert tuple(entry) == PS1_ENTRY_COLS
    cols = {
        'ra': np.concatenate([ztf.ra.values, ps1.ra.values[ps1_only]]),
        'dec': np.concatenate([ztf.dec.values, ps1.dec.values[ps1_only]]),
        'ztf_idx': np.concatenate([np.arange(n_z), np.full(n_p, -1)]),
        'ps1_idx': ps1_idx,
        'match_sep_arcsec': np.concatenate([sep, np.full(n_p, np.nan)]).astype(np.float32),
        'ztf_own_peak': np.concatenate([kept | (obj_ps1 >= 0), np.ones(n_p, bool)]),
        **{f'ps1_{c}': from_ps1(values, fill) for c, (values, fill) in entry.items()},
    }
    nan_p = np.full(n_p, np.nan)
    for b in BANDS:
        cat = bands[b]; zi = ztf[f'{b}_idx'].values; det = zi >= 0
        take = lambda col: np.concatenate([np.where(det, at(cat[col].values, zi), np.nan), nan_p])
        sk = {c: np.full(n_z, np.nan) for c in ('kron_mag', 'kron_magerr', 'kron_masked_frac', 'kron_aperture_arcsec', 'kron_basin_px')}   # the seeded Kron, by object
        if seeded is not None and len(seeded.get(b, ())):
            for c in sk:
                sk[c][seeded[b].index.values] = seeded[b][c].values.astype(float)
        kron_col = lambda col: np.concatenate([np.where(det, at(cat[col].values, zi), sk[col]), nan_p])
        image = lambda col, obj_col, dtype: np.concatenate([
            np.where(det, at(cat[col].values, zi), ztf[obj_col].values), ps1[obj_col].values[ps1_only]]).astype(dtype)
        cols.update({
            f'{b}_ccd': image('ccd', f'{b}_ccd', np.int16), f'{b}_qid': image('qid', f'{b}_qid', np.int8),
            f'{b}_ztf_covered': np.concatenate([ztf[f'{b}_covered'].values, ps1[f'{b}_covered'].values[ps1_only]]),
            f'{b}_ztf_nan_dist': image('nan_dist_px', f'{b}_nan_dist_px', np.float32),
            **{f'{b}_ztf_{c}': image(c, f'{b}_{c}', np.float32) for c in DEPTH_COLS},
            f'{b}_ztf_psf': take('mag'), f'{b}_ztf_psf_err': take('magerr'), f'{b}_ztf_snr': take('snr'),
            f'{b}_ztf_sharp': take('sharp').astype(np.float32), f'{b}_ztf_chi': take('chi').astype(np.float32),
            f'{b}_ztf_sky': take('sky').astype(np.float32),
            f'{b}_ztf_flags': np.nan_to_num(take('flags'), nan=0).astype(np.int16),
            f'{b}_ztf_kron': kron_col('kron_mag'), f'{b}_ztf_kron_err': kron_col('kron_magerr'),
            f'{b}_ztf_kron_masked': kron_col('kron_masked_frac').astype(np.float32), f'{b}_ztf_kron_rap': kron_col('kron_aperture_arcsec').astype(np.float32),
            f'{b}_ztf_basin_px': kron_col('kron_basin_px').astype(np.float32),
            f'{b}_ztf_kron_seeded': np.concatenate([~det & np.isfinite(sk['kron_mag']), np.zeros(n_p, bool)]),
        })
        band_ps1 = np.full(n_z, -1); band_ps1[matches.ztf_obj.values] = matches[f'{b}_ps1'].values
        pb = np.concatenate([band_ps1, ps1_only])                         # the PS1 row band b comes from; a PS1-only object: its own
        from_ps1 = lambda values, fill, pb=pb: np.where(pb >= 0, values[np.clip(pb, 0, None)], fill)
        cols[f'{b}_ps1_idx'] = pb
        cols.update({f'{b}_ps1_{c}': from_ps1(values, fill) for c, (values, fill) in entry.items()})
        cols[f'{b}_ps1_nDetections_band'] = from_ps1(ps1[f'n{b}'].fillna(0).values.astype(np.int32), 0)   # that entry's single-exposure detections in band b
        cols[f'{b}_ps1_detected'] = from_ps1(ps1[f'{b}_detected'].values.astype(bool), False)
        for c in ('n_stack_det', 'n_single'):                              # that entry's detections in b, over all its rows and objIDs
            cols[f'{b}_ps1_{c}'] = from_ps1(ps1[f'{b}_{c}'].values.astype(np.int32), 0)
        for kind, col in (('psf_err', 'PSFMagErr'), ('kron_err', 'KronMagErr')):     # PS1 writes 1/(S/N): as magnitude errors, like ZTF's
            cols[f'{b}_ps1_{kind}'] = from_ps1(ps1_stack.mag_err(ps1[f'{b}{col}'].values), np.nan)
        for kind, col in (('psf', 'PSFMag'), ('kron', 'KronMag'),
                          ('flux', 'PSFFlux'), ('flux_err', 'PSFFluxErr'), ('kron_rad', 'KronRad'), ('psfQfPerfect', 'psfQfPerfect'), ('psfChiSq', 'psfChiSq'), ('sky', 'sky')):
            cols[f'{b}_ps1_{kind}'] = from_ps1(ps1[f'{b}{col}'].values, np.nan)
        for col in ('infoFlag', 'infoFlag2', 'infoFlag3'):                        # infoFlag3: STACK_PRIMARY, STACK_PHOT_SRC of the band's row
            cols[f'{b}_ps1_{col}'] = from_ps1(ps1[f'{b}{col}'].fillna(0).values.astype(np.int64), 0)
        cols[f'{b}_ps1_projcell'] = from_ps1(ps1[f'{b}_projcell'].fillna(-1).values.astype(np.int32), -1)
        cols[f'{b}_ps1_skycell'] = from_ps1(ps1[f'{b}_skycell'].fillna(-1).values.astype(np.int16), -1)
        cols[f'{b}_ps1_nFrames'] = from_ps1(ps1[f'{b}nFrames'].values.astype(float), np.nan).astype(np.float32)
        cols[f'{b}_ps1_covered'] = np.concatenate([ztf[f'{b}_ps1_covered'].values, np.ones(n_p, bool)])   # a PS1 object: PS1 reaches it
    cols['nearest_other_arcsec'] = nearest_other(pd.DataFrame({c: cols[c] for c in ('ra', 'dec', 'ztf_idx', 'ps1_idx', 'ps1_ra', 'ps1_dec')}))
    return pd.DataFrame(cols, copy=False)


NEAREST_MAX_ARCSEC = 60.0       # nearest_other_arcsec is NaN beyond this
IMAGE_FAILURES = 'image_failures.csv'   # in the field directory: `epsf.FAILURE_COLS` per image left without an ePSF and blend grid


def nearest_other(merged: pd.DataFrame, max_arcsec: float = NEAREST_MAX_ARCSEC) -> np.ndarray:
    """Distance (arcsec, float32) from each row to the nearest other catalogued source, ZTF or PS1, matched or not,
    before any filtering. The row's own entries are skipped; NaN beyond `max_arcsec`."""
    ztf_rows, ps1_rows = np.flatnonzero(merged.ztf_idx.values >= 0), np.flatnonzero(merged.ps1_idx.values >= 0)
    owner = np.r_[ztf_rows, ps1_rows]                                     # the row each entry belongs to
    entries = np.r_[sky_xyz(merged.ra.values[ztf_rows], merged.dec.values[ztf_rows]),
                    sky_xyz(merged.ps1_ra.values[ps1_rows], merged.ps1_dec.values[ps1_rows])]
    d, k = cKDTree(entries).query(sky_xyz(merged.ra.values, merged.dec.values), k=3, distance_upper_bound=chord(max_arcsec))
    own = owner[np.clip(k, 0, len(owner) - 1)] == np.arange(len(merged))[:, None]   # at most two entries are the row's own
    nearest = np.where(own | ~np.isfinite(d), np.inf, d).min(axis=1)
    return np.where(np.isfinite(nearest), chord_to_arcsec(np.where(np.isfinite(nearest), nearest, 0.0)), np.nan).astype(np.float32)


def _match_rounds(ra, dec, rounds, pra, pdec, radius_arcsec: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbours within the radius, in rounds: each group of rows (`rounds`) in turn against the PS1
    rows no earlier round took. (the PS1 row matched to each row, -1 if none; the separation in arcsec)."""
    idx = np.full(len(ra), -1); sep = np.full(len(ra), np.nan); taken = np.zeros(len(pra), bool)
    for rows in rounds:
        free = np.flatnonzero(~taken)
        j, s = mutual_nearest(ra[rows], dec[rows], pra[free], pdec[free], radius_arcsec)
        k = np.flatnonzero(j >= 0)
        idx[rows[k]] = free[j[k]]; sep[rows[k]] = s[k]; taken[free[j[k]]] = True
    return idx, sep


def match_ps1(bands: Dict[str, pd.DataFrame], ztf: pd.DataFrame, ps1: pd.DataFrame, radius_arcsec: float = MATCH_ARCSEC,
              kept: Optional[np.ndarray] = None) -> pd.DataFrame:
    """The ZTF-PS1 match, one row per matched ZTF object: `ztf_obj`, `ps1` (its PS1 row), `sep_arcsec`, and `{b}_ps1`
    (the PS1 row band b's values come from, -1 if none).

    PS1 can list one source as several entries with different bands, so the match is per band: ZTF objects against
    the PS1 rows detected in that band, mutual nearest within the radius, from the object's own detection in the band
    (else its position). Objects with a detection in the band go first; within each, those the culling kept (`kept`).

    The object's PS1 row is the one matched in the most bands (nearest on a tie). A band with no match takes that
    row's values, unless the row's detection there is matched to another ZTF object. An object matched in no band
    falls back to the PS1 rows with no g, r, i detection."""
    n = len(ztf); kept = np.ones(n, bool) if kept is None else np.asarray(kept, bool)
    detected = {b: ps1[f'{b}_detected'].values.astype(bool) for b in BANDS}
    row = np.full((n, len(BANDS)), -1); sep = np.full((n, len(BANDS)), np.nan)
    for k, b in enumerate(BANDS):
        zi = ztf[f'{b}_idx'].values; has = zi >= 0
        ra, dec = ztf.ra.values.copy(), ztf.dec.values.copy()
        ra[has], dec[has] = bands[b].ra.values[zi[has]], bands[b].dec.values[zi[has]]
        det = np.flatnonzero(detected[b])
        rounds = [np.flatnonzero(m) for m in (has & kept, has & ~kept, ~has & kept, ~has & ~kept)]
        j, sep[:, k] = _match_rounds(ra, dec, rounds, ps1.ra.values[det], ps1.dec.values[det], radius_arcsec)
        row[j >= 0, k] = det[j[j >= 0]]
    n_same = (row[:, :, None] == row[:, None, :]).sum(axis=2) * (row >= 0)        # bands matched to the same PS1 row
    best = np.argmax(n_same - np.nan_to_num(sep, nan=radius_arcsec) / (2 * radius_arcsec), axis=1)
    main, main_sep = row[np.arange(n), best].copy(), sep[np.arange(n), best].copy()   # -1 where no band matched
    forced_only = np.flatnonzero(~np.logical_or.reduce(list(detected.values())))
    none = main < 0
    j, s = _match_rounds(ztf.ra.values, ztf.dec.values, [np.flatnonzero(none & kept), np.flatnonzero(none & ~kept)],
                         ps1.ra.values[forced_only], ps1.dec.values[forced_only], radius_arcsec)
    main[j >= 0] = forced_only[j[j >= 0]]; main_sep[j >= 0] = s[j >= 0]
    for k in range(len(BANDS)):                                # an unmatched band: the object's PS1 row, if no other object holds its detection
        matched = row[:, k] >= 0
        holder = np.full(len(ps1), -1); holder[row[matched, k]] = np.flatnonzero(matched)
        free = (main >= 0) & ~matched & (holder[np.clip(main, 0, None)] < 0)
        row[free, k] = main[free]
    z = np.flatnonzero(main >= 0)
    return pd.DataFrame({'ztf_obj': z, 'ps1': main[z], 'sep_arcsec': main_sep[z], **{f'{b}_ps1': row[z, k] for k, b in enumerate(BANDS)}})


# ----------------------------------------------------------------------------------------------- driver

def build_field(field: int, quadrants: Sequence[Tuple[int, int]], data_dir: Optional[str] = None, overwrite: bool = False, n_jobs: int = 1):
    """Build one field's tables (the steps in the module docstring). Writes ztf_<b>.parquet, ztf.parquet, ps1.parquet
    and merged.parquet under the field directory; returns (bands, ztf, ps1, merged). Each table carries the row
    indices of the tables it was made from (`{b}_idx` on ztf, `ztf_idx` / `ps1_idx` on merged). Also saves each
    image's ePSF and blend grid under `quadrants/`, and the images left without them in IMAGE_FAILURES. The Kron pass and the bright-star masks read the field's Gaia table."""
    out = field_dir(field, data_dir)
    os.makedirs(out, exist_ok=True)
    bands = {b: field_band(field, quadrants, b, data_dir, n_jobs=n_jobs, overwrite=overwrite) for b in BANDS}
    stars = bright_star_table(field, pd.concat([bands[b][['ra', 'dec']] for b in BANDS]), data_dir)
    kept, kept_images = cull_detections(field, bands, stars, data_dir, n_jobs=n_jobs, overwrite=overwrite)
    ztf = merge_bands(bands, kept=kept)
    ps1_full = ps1_partitions(field, quadrants, data_dir)
    cov = ztf_coverage(np.r_[ztf.ra.values, ps1_full.ra.values], np.r_[ztf.dec.values, ps1_full.dec.values], field, quadrants, data_dir, n_jobs)   # one sweep over the images for both
    ztf = pd.concat([ztf.reset_index(drop=True), cov.iloc[:len(ztf)].drop(columns='on_image').reset_index(drop=True)], axis=1)
    ps1, _ = ps1_field(field, quadrants, data_dir, n_jobs=n_jobs, full=ps1_full, cov=cov.iloc[len(ztf):].reset_index(drop=True))
    ztf = annotate_ps1_coverage(ztf, ps1_full)
    kept_ztf = kept_objects(ztf, kept)
    matches = match_ps1(bands, ztf, ps1, kept=kept_ztf)
    bands, seeded = kron_pass(field, bands, ztf, matches, stars, kept, kept_images, data_dir, n_jobs=n_jobs, overwrite=overwrite)
    for b, cat in bands.items():
        cat.to_parquet(os.path.join(out, f'ztf_{b}.parquet'))
    merged = merge_tables(bands, ztf, ps1, matches, kept_ztf, seeded)
    merged = ps1_skycells.annotate_skycells(merged)
    merged = annotate_bright_stars(merged, stars)
    ztf.to_parquet(os.path.join(out, 'ztf.parquet'))
    ps1.to_parquet(os.path.join(out, 'ps1.parquet'))
    merged.to_parquet(os.path.join(out, 'merged.parquet'))
    failures = pd.concat([build_epsfs(field, merged, psf_stars(merged), data_dir, n_jobs, overwrite, psf_stars(merged, faint_neighbours=True)),
                          build_blend_grids(field, merged, data_dir, n_jobs, overwrite)]).drop_duplicates(['band', 'ccd', 'qid'])   # an image's first failure
    failures.to_csv(os.path.join(out, IMAGE_FAILURES), index=False)
    print(f'field {field}: {len(failures)} images without an ePSF and blend grid' + ''.join(
        f'\n  {r.band} {quadrant_name(r.ccd, r.qid)} ({r.step}): {r.error}' for r in failures.itertuples()), flush=True)
    for stale in ('ztf_objects.parquet', 'matches.parquet'):                           # the layout before merged.parquet
        if os.path.exists(os.path.join(out, stale)):
            os.remove(os.path.join(out, stale))
    return bands, ztf, ps1, merged


def footprint_quadrants(field: int, data_dir: Optional[str] = None) -> list:
    """The field's quadrants (ccd, qid) with an r-band image in the survey footprint (`Downloading.footprint`). Raises if
    the field is not in the footprint, or if the images on disk differ from the footprint's in any band."""
    from Downloading import footprint
    listed = footprint.load([field])
    if not len(listed):
        raise ValueError(f'field {field} is not in the footprint ({footprint.QUADRANTS})')
    for b in BANDS:
        want = set(map(tuple, listed.loc[listed.band == b, ['ccdid', 'qid']].values.tolist()))
        have = set(field_quadrants(field, data_dir, b))
        if want != have:
            raise FileNotFoundError(f'field {field}, {b}: {len(want - have)} footprint images are not on disk, and {len(have - want)} '
                                    f'images on disk are not in the footprint')
    return field_quadrants(field, data_dir)


if __name__ == '__main__':                                 # python -m Extracting.field_tables 860 --n-jobs 8
    ap = argparse.ArgumentParser(description='Build one field\'s source tables from its reference products and the PS1 mirror.')
    ap.add_argument('field', type=int)
    ap.add_argument('--n-jobs', type=int, default=1)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--data-dir', default=None)
    a = ap.parse_args()
    quads = footprint_quadrants(a.field, a.data_dir)
    print(f'field {a.field}: {len(quads)} quadrants', flush=True)
    bands, ztf, ps1, merged = build_field(a.field, quads, a.data_dir, overwrite=a.overwrite, n_jobs=a.n_jobs)
    print(f'done: ' + ', '.join(f'{b} {len(c):,}' for b, c in bands.items()) + f'; ZTF objects {len(ztf):,}; PS1 {len(ps1):,}; '
          f'matched {int(((merged.ztf_idx >= 0) & (merged.ps1_idx >= 0)).sum()):,}; merged rows {len(merged):,}', flush=True)
