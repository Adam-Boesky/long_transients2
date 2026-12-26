"""`Filtering.combine_fields`: fields' filter outputs stacked, their duplicates linked, their step tables summed."""
import os

import numpy as np
import pandas as pd
import pytest

from Filtering import combine_fields as cf
from Filtering.report import COMBINED_STAGE, FORCED_STAGE

ARCSEC = 1 / 3600


def test_group_ids_link_chains_and_number_by_ra():
    ra = np.array([10, 10 + ARCSEC, 10 + 2 * ARCSEC, 200.0, 359.9999, 0.0002, 5.0])   # a chain, a single, a pair across RA = 0, a single
    gid = cf.group_ids(ra, np.zeros(len(ra)))
    assert gid[0] == gid[1] == gid[2] > 0 and gid[4] == gid[5] > 0 and gid[3] == gid[6] == -1
    assert (gid[4], gid[0]) == (1, 2)                                   # by mean RA: the pair across 0 averages to just above it
    assert np.array_equal(cf.group_ids(ra[::-1], np.zeros(len(ra))), gid[::-1])   # whatever the row order
    assert len(cf.group_ids(np.zeros(0), np.zeros(0))) == 0


def test_distinct_keeps_the_row_with_most_changed_bands():
    cand = pd.DataFrame({'group_id': [1, 1, -1, -1, 2, 2], 'n_big_dmag_bands': [2, 3, 2, 2, 2, 2]})
    assert cf.distinct(cand).tolist() == [False, True, True, True, True, False]


def steps_table(n: dict, forced: dict = None) -> pd.DataFrame:
    """A field's steps.csv: each catalog sorted into and left with n[name] objects; `forced`: where that pass left them."""
    rows = [('first pass', 'all', 'comparison', '>= 2 comparable bands of one kind', sum(n.values()) + 5)]
    for stage, counts in (('first pass', n), (FORCED_STAGE, forced)):
        for name, k in (counts or {}).items():
            rows += [(stage, name, 'comparison', f'sorted into {name}', k + 1), (stage, name, 'interesting', '|σ| > 3 in >= 2 bands', k)]
    t = pd.DataFrame(rows, columns=cf.STEP_KEY + ['objects'])
    return t.assign(g=t.objects, r=t.objects, i=0)


def write_field(data_dir, field, ra: dict, forced: dict = None):
    """A field's filter directory holding candidates at `ra[name]` (dec 0), consistent with its step table."""
    out = os.path.join(data_dir, 'fields', f'{field:06d}', 'filter'); os.makedirs(out)
    first = {name: 0 if forced and name == 'in_pstarr' else len(v) for name, v in ra.items()}
    if forced:
        first['in_pstarr'] = sum(forced.values())
    steps_table(first, forced).to_csv(os.path.join(out, 'steps.csv'), index=False)
    for name, v in ra.items():
        cand = pd.DataFrame({'ra': v, 'dec': 0.0, 'catalog': name, 'n_big_dmag_bands': 2, 'outcome': pd.Categorical(['candidate'] * len(v)),
                             'g_dropped_by': 'kept', 'r_dropped_by': 'kept', 'i_dropped_by': 'a step'}, index=np.arange(len(v)) + 100)
        if forced:
            cand['g_ztf_forced'] = True
        cand.to_parquet(os.path.join(out, f'{name}_candidates.parquet'))
    pd.DataFrame({'in_both': [3, 3], 'total': [10, 10]}, index=['gri', 'total']).to_csv(os.path.join(out, 'sort.csv'))
    status = {f'{b}_{s}_status': list('DDDDDDLLUX') for s in ('ztf', 'ps1') for b in 'gri'}       # the 10 objects sort.csv counts
    pd.DataFrame(status).to_parquet(os.path.join(out, 'objects.parquet'))
    q = pd.DataFrame({'band': list('gri'), 'check': 'a check', 'after': 8, 'total fail': 2, 'total fail %': 20.0, 'unique': 1, 'unique %': 10.0})
    for s in ('ztf', 'ps1'):
        q.to_csv(os.path.join(out, f'quality_{s}.csv'), index=False)


def test_combine_fields(tmp_path):
    pytest.importorskip('schemdraw')
    d = str(tmp_path)
    write_field(d, 1, {'in_both': [10.0, 20.0], 'in_ztf': [30.0], 'in_pstarr': []})                                   # no forced pass
    write_field(d, 2, {'in_both': [10.0 + 0.5 * ARCSEC], 'in_ztf': [], 'in_pstarr': [30.0, 40.0]}, forced={'in_both': 0, 'in_ztf': 0, 'in_pstarr': 2})
    cands = cf.combine_fields([1, 2], d)
    both, ztf, ps = cands['in_both'], cands['in_ztf'], cands['in_pstarr']
    assert both.field.tolist() == [1, 1, 2] and both.field_row.tolist() == [100, 101, 100]
    assert both.group_id.tolist() == [1, -1, 1]                                    # the same object in two fields
    assert ztf.group_id.tolist() == ps.group_id.tolist()[:1] == [2] and ps.group_id.tolist()[1] == -1   # ... and in two catalogs
    assert both.g_ztf_forced.tolist() == [False, False, True] and both.outcome.tolist() == ['candidate'] * 3

    out = os.path.join(d, 'combined')
    steps = pd.read_csv(os.path.join(out, 'steps.csv'))
    first = steps[(steps.stage == 'first pass') & (steps.catalog == 'in_both')]
    assert first.objects.tolist() == [5, 3]                                        # summed over the fields
    merged = steps[steps.stage == COMBINED_STAGE].set_index(['catalog', 'step']).objects
    assert merged['in_both'].tolist() == [3, 2] and merged['in_ztf'].tolist() == [1, 1] and merged['in_pstarr'].tolist() == [2, 2]
    assert steps[(steps.stage == COMBINED_STAGE) & (steps.catalog == 'in_both')].i.tolist() == [0, 0]   # the changed bands only
    assert pd.read_csv(os.path.join(out, 'sort.csv'), index_col=0).loc['total', 'total'] == 20
    q = pd.read_csv(os.path.join(out, 'quality_ztf.csv'))
    assert q['total fail'].tolist() == [4] * 3 and q['total fail %'].tolist() == [20.0] * 3
    status = pd.read_csv(os.path.join(out, 'status.csv'), index_col=[0, 1])
    assert status.loc[('ztf', 'g')].tolist() == [18, 12, 6]                        # usable, detected, undetected
    assert pd.read_parquet(os.path.join(out, 'in_both.parquet')).group_id.tolist() == [1, -1, 1]
    pdfs = [os.path.join(out, f) for f in ('flowchart.pdf', 'quality_ztf.pdf', 'quality_ps1.pdf')]
    assert all(os.path.getsize(p) > 0 for p in pdfs)

    for p in pdfs:                                                                 # the flowcharts alone, from the saved tables
        os.remove(p)
    cf.redraw_flowcharts(d)
    assert all(os.path.getsize(p) > 0 for p in pdfs)


def test_combine_fields_raises_on_a_field_whose_tables_disagree(tmp_path):
    d = str(tmp_path)
    write_field(d, 1, {'in_both': [10.0], 'in_ztf': [], 'in_pstarr': []})
    p = os.path.join(d, 'fields', '000001', 'filter', 'in_both_candidates.parquet')
    pd.read_parquet(p).iloc[:0].to_parquet(p)
    with pytest.raises(RuntimeError, match='field 1: 0 in_both candidates, but its steps.csv ends with 1'):
        cf.combine_fields([1], d)
    with pytest.raises(FileNotFoundError):
        cf.combine_fields([7], d)                                                   # a field with no filter output
