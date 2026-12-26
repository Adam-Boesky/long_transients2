"""Combine every field's filter output (`Filtering.filter_field`) into one run, under `<data>/combined/`.

  <catalog>.parquet        the candidates of every field stacked, with `field`, `field_row` (the row's index in the
                           field's objects.parquet) and `group_id`
  steps.csv                the per-field step tables summed, then each catalog's duplicates step (`merge_steps`)
  quality_<survey>.csv     the per-field check tables summed (`report.quality_table`)
  status.csv               the per-field usable / detected / undetected counts summed (`report.status_table`)
  sort.csv                 the per-field sort tables summed (`report.sort_table`)
  flowchart.pdf            `report.catalog_flowchart` of steps.csv
  quality_<survey>.pdf     `report.draw_quality_flowchart` of quality_<survey>.csv and status.csv

Overlapping fields find an object more than once. Rows within GROUP_RADIUS_ARCSEC of each other, across fields and
catalogs, share a `group_id` (`group_ids`); no row is dropped. Every count in steps.csv before the duplicates step is a
sum over fields, so an object in an overlap counts once per field; that step counts distinct objects (`distinct`).

    python -m Filtering.combine_fields                  # every footprint field
    python -m Filtering.combine_fields --redraw-only    # the flowcharts again, from the saved tables
"""
import os
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from Downloading import footprint
from Extracting.ps1_stack import BANDS
from Extracting.utils import chord, get_data_path, sky_xyz
from Extracting.ztf_objects import MATCH_ARCSEC, field_dir
from Filtering.filters import CATALOG
from Filtering.report import COMBINED_STAGE, FORCED_STAGE, SURVEY_CHECKS, catalog_flowchart, draw_quality_flowchart, status_table
from Filtering.tally import KEPT

GROUP_RADIUS_ARCSEC = MATCH_ARCSEC   # rows this close are one object: the pipeline's match radius
STEP_KEY = ['stage', 'catalog', 'group', 'step']
DUPLICATES_GROUP = 'duplicates'  # the `group` of the steps added here


def group_ids(ra: np.ndarray, dec: np.ndarray, radius_arcsec: float = GROUP_RADIUS_ARCSEC) -> np.ndarray:
    """Links positions (deg) within `radius_arcsec` of each other, chains included: linked rows share an integer id
    (1, 2, ..., numbered by the group's mean RA, then Dec); a row with no partner gets -1."""
    n = len(ra)
    if n == 0:
        return np.zeros(0, np.int64)
    xyz = sky_xyz(np.asarray(ra, float), np.asarray(dec, float))
    pairs = cKDTree(xyz).query_pairs(chord(radius_arcsec), output_type='ndarray')
    _, group = connected_components(coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
    multi = np.flatnonzero(np.bincount(group) > 1)
    mean = np.zeros((group.max() + 1, 3))
    np.add.at(mean, group, xyz)                                            # summed unit vectors: safe across RA = 0
    lon = np.degrees(np.arctan2(mean[multi, 1], mean[multi, 0])) % 360
    lat = np.degrees(np.arcsin(mean[multi, 2] / np.linalg.norm(mean[multi], axis=1)))
    number = np.full(len(mean), -1, np.int64)
    number[multi[np.lexsort((lat, lon))]] = np.arange(1, len(multi) + 1)   # independent of the row order
    return number[group]


def distinct(cand: pd.DataFrame) -> np.ndarray:
    """One row per object of a catalog's candidates: of each `group_id`, the row with the most changed bands
    (`n_big_dmag_bands`), the first of those."""
    order = np.lexsort((np.arange(len(cand)), -cand.n_big_dmag_bands.values))
    gid = cand.group_id.values[order]
    keep = np.ones(len(cand), bool)
    keep[order[(gid > 0) & pd.Series(gid).duplicated().values]] = False
    return keep


def final_counts(steps: pd.DataFrame) -> Dict[str, int]:
    """The candidates of each catalog a step table ends with: what its first pass left, with the in_pstarr ones replaced
    by wherever the forced ZTF pass, if it ran, left them."""
    last = lambda stage, name: int(steps[(steps.stage == stage) & (steps.catalog == name)].objects.iloc[-1])
    forced = (steps.stage == FORCED_STAGE).any()
    first = steps.stage.iloc[0]
    return {name: (0 if forced and name == 'in_pstarr' else last(first, name)) + (last(FORCED_STAGE, name) if forced else 0)
            for name in CATALOG.values()}


def sum_steps(tables: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Per-field step tables summed, the steps in the order they first appear."""
    return pd.concat(tables).groupby(STEP_KEY, sort=False)[['objects', *BANDS]].sum().reset_index()


def merge_steps(steps: pd.DataFrame, candidates: Dict[str, pd.DataFrame], radius_arcsec: float = GROUP_RADIUS_ARCSEC) -> pd.DataFrame:
    """`steps` with each catalog's two COMBINED_STAGE steps appended (replacing any already there): its candidate rows
    over every field, then its distinct objects (`distinct`); g, r, i count the changed bands of those rows."""
    rows = []
    for name, cand in candidates.items():
        keep = distinct(cand)
        changed = {b: cand[f'{b}_dropped_by'].astype(str).values == KEPT for b in BANDS}
        for label, sel in (('candidates of every field', np.ones(len(cand), bool)), (f'one row per object (rows within {radius_arcsec:g} arcsec merged)', keep)):
            rows.append({'stage': COMBINED_STAGE, 'catalog': name, 'group': DUPLICATES_GROUP, 'step': label,
                         'objects': int(sel.sum()), **{b: int((changed[b] & sel).sum()) for b in BANDS}})
    return pd.concat([steps[steps.stage != COMBINED_STAGE], pd.DataFrame(rows)], ignore_index=True)


def sum_quality(tables: Iterable[pd.DataFrame], n_objects: int) -> pd.DataFrame:
    """Per-field check tables (`report.quality_table`) summed, the percentages of `n_objects` again."""
    t = pd.concat(tables).groupby(['band', 'check'], sort=False)[['after', 'total fail', 'unique']].sum()
    for c in ('total fail', 'unique'):
        t[f'{c} %'] = 100 * t[c] / max(n_objects, 1)
    return t[['after', 'total fail', 'total fail %', 'unique', 'unique %']]


def stack(tables: List[pd.DataFrame]) -> pd.DataFrame:
    """Candidate tables of several fields as one. A field with no forced fit lacks the forced columns: its
    `{b}_ztf_forced` flags are False, the rest missing."""
    tables = [t for t in tables if len(t)] or tables[:1]                   # an empty table would only blur the dtypes
    t = pd.concat(tables, ignore_index=True).copy()                        # one block: columns are added to it
    for c in [f'{b}_ztf_forced' for b in BANDS if f'{b}_ztf_forced' in t]:
        t[c] = t[c].eq(True)
    for c in t.columns[t.dtypes == 'category']:
        t[c] = t[c].astype(str)                                            # the fields' label sets differ
    return t


def combine_fields(fields: Optional[Iterable[int]] = None, data_dir: Optional[str] = None, out_subdir: str = 'combined',
                   radius_arcsec: float = GROUP_RADIUS_ARCSEC) -> Dict[str, pd.DataFrame]:
    """Writes the module docstring's files for `fields` (default: the footprint's) and returns the candidates per
    catalog. Raises if a field has no filter output, or its tables disagree with one another."""
    data_dir = data_dir or get_data_path()
    fields = sorted(footprint.load().field.unique()) if fields is None else sorted(fields)
    steps, sorts, statuses, quality, cands = [], [], [], {s: [] for s in SURVEY_CHECKS}, {name: [] for name in CATALOG.values()}
    for field in fields:
        src = os.path.join(field_dir(field, data_dir), 'filter')
        field_steps = pd.read_csv(os.path.join(src, 'steps.csv'))
        expected = final_counts(field_steps)
        for name in cands:
            cand = pd.read_parquet(os.path.join(src, f'{name}_candidates.parquet'))
            if len(cand) != expected[name]:
                raise RuntimeError(f'field {field}: {len(cand)} {name} candidates, but its steps.csv ends with {expected[name]}')
            cand.insert(0, 'field_row', cand.index)
            cand.insert(0, 'field', field)
            cands[name].append(cand)
        steps.append(field_steps)
        print(f'field {field}: {sum(expected.values()):,} candidates', flush=True)
        sorts.append(pd.read_csv(os.path.join(src, 'sort.csv'), index_col=0))
        status_cols = [f'{b}_{s}_status' for s in quality for b in BANDS]
        objects = pd.read_parquet(os.path.join(src, 'objects.parquet'), columns=status_cols, read_dictionary=status_cols)   # as categories: millions of rows
        if len(objects) != sorts[-1].loc['total', 'total']:
            raise RuntimeError(f"field {field}: {len(objects)} objects, but its sort.csv counts {sorts[-1].loc['total', 'total']}")
        statuses.append(pd.concat({s: status_table(objects, s) for s in quality}, names=['survey']))
        for s in quality:
            quality[s].append(pd.read_csv(os.path.join(src, f'quality_{s}.csv')))
    cands = {name: stack(tables) for name, tables in cands.items()}

    gid = group_ids(np.concatenate([c.ra.values for c in cands.values()]), np.concatenate([c.dec.values for c in cands.values()]), radius_arcsec)
    start = 0
    for name, cand in cands.items():                                       # one numbering over every catalog
        cand['group_id'] = gid[start:start + len(cand)]
        start += len(cand)
        print(f'{name}: {len(cand):,} rows from {cand.field.nunique()} fields, {int((cand.group_id > 0).sum()):,} sharing a group_id, '
              f'{int(distinct(cand).sum()):,} distinct objects', flush=True)

    out = os.path.join(data_dir, out_subdir)
    os.makedirs(out, exist_ok=True)
    for name, cand in cands.items():
        cand.to_parquet(os.path.join(out, f'{name}.parquet'))
    sort = pd.concat(sorts).groupby(level=0, sort=False).sum()
    sort = sort.reindex([i for i in sort.index if i != 'total'] + ['total'])
    sort.to_csv(os.path.join(out, 'sort.csv'))
    pd.concat(statuses).groupby(['survey', 'band'], sort=False).sum().to_csv(os.path.join(out, 'status.csv'))
    for s, tables in quality.items():
        sum_quality(tables, int(sort.loc['total', 'total'])).to_csv(os.path.join(out, f'quality_{s}.csv'))
    merge_steps(sum_steps(steps), cands, radius_arcsec).to_csv(os.path.join(out, 'steps.csv'), index=False)
    redraw_flowcharts(data_dir, out_subdir)
    return cands


def redraw_flowcharts(data_dir: Optional[str] = None, out_subdir: str = 'combined') -> None:
    """flowchart.pdf and each quality_<survey>.pdf from the combined tables on disk."""
    out = os.path.join(data_dir or get_data_path(), out_subdir)
    catalog_flowchart(pd.read_csv(os.path.join(out, 'steps.csv'))).save(os.path.join(out, 'flowchart.pdf'))
    n = int(pd.read_csv(os.path.join(out, 'sort.csv'), index_col=0).loc['total', 'total'])
    status = pd.read_csv(os.path.join(out, 'status.csv'), index_col=[0, 1])
    for s in SURVEY_CHECKS:
        table = pd.read_csv(os.path.join(out, f'quality_{s}.csv'), index_col=[0, 1])
        draw_quality_flowchart(s, table, status.loc[s], n).save(os.path.join(out, f'quality_{s}.pdf'))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description="Combine every field's filter output into one run.")
    ap.add_argument('--fields', type=int, nargs='+', default=None, help='only these fields (default: the footprint)')
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--out-subdir', default='combined', help='output directory under the data directory; set it to write beside an existing run')
    ap.add_argument('--radius', type=float, default=GROUP_RADIUS_ARCSEC, help='arcsec within which rows are one object')
    ap.add_argument('--redraw-only', action='store_true', help='only redraw the flowcharts from the tables already there')
    a = ap.parse_args()
    if a.redraw_only:
        redraw_flowcharts(a.data_dir, a.out_subdir)
    else:
        combine_fields(a.fields, a.data_dir, a.out_subdir, a.radius)
