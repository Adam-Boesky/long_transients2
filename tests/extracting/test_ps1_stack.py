"""ps1_stack: reducing PS1 stack measurements to one row per object, without losing or inventing objects."""
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from Extracting import ps1_stack
from Extracting.ps1_stack import BANDS, BAND_COLS, OBJECT_COLS, STACK_PHOT_SRC, STACK_PRIMARY

DETECTED = dict(PSFMag=20.0, PSFFlux=1e-5, PSFFluxErr=1e-6, infoFlag2=0)      # S/N 10
FORCED = dict(PSFMag=23.5, PSFFlux=1e-7, PSFFluxErr=1e-7, infoFlag2=4)
MISSING = dict(PSFMag=-999.0, PSFFlux=-999.0, PSFFluxErr=-999.0, nFrames=-999,     # what PS1 writes for a band a row did not measure:
               infoFlag=-999, infoFlag2=-999, infoFlag3=-999)                       # -999 in its integer flag columns too


def row(obj_id, sid, primary=1, phot_src=None, ra=10.0, dec=20.0, **bands):
    """One stack measurement. `primary` sets STACK_PRIMARY and `phot_src` (default: as `primary`) STACK_PHOT_SRC in
    every band's infoFlag3; `bands` maps a band to a dict of overrides (default: DETECTED)."""
    phot_src = primary if phot_src is None else phot_src
    r = {c: 0 for c in OBJECT_COLS}
    r.update(objID=obj_id, uniquePspsSTid=sid, _healpix_29=0, raMean=ra, decMean=dec, raStack=ra, decStack=dec,
             primaryDetection=primary, epochMean=56000.0)
    for b in BANDS:
        r.update({f'{b}{c}': 1.0 for c in BAND_COLS})
        r[f'{b}infoFlag3'] = (STACK_PRIMARY if primary else 0) | (STACK_PHOT_SRC if phot_src else 0)
        r.update({f'{b}{k}': v for k, v in {**DETECTED, **bands.get(b, {})}.items()})
    return r


def clean(*rows):
    return ps1_stack.clean(pd.DataFrame(list(rows))).set_index('PanSTARR_ID')


def test_single_measurement_passes_through():
    out = clean(row(1, 101))
    assert list(out.index) == [1]
    assert out.loc[1, 'n_rows'] == 1 and out.loc[1, 'n_primary_rows'] == 1
    for b in BANDS:
        assert out.loc[1, f'{b}_row'] == 101 and out.loc[1, f'{b}_detected']


def test_overlap_keeps_the_primary_detection_even_when_a_secondary_has_higher_snr():
    out = clean(row(1, 101, primary=1, g=dict(PSFFlux=5e-6)),                     # S/N 5
                row(1, 102, primary=0, g=dict(PSFFlux=5e-5)))                     # S/N 50
    assert out.loc[1, 'g_row'] == 101
    assert out.loc[1, 'n_rows'] == 2


@pytest.mark.parametrize('primary_band', [FORCED, MISSING], ids=['forced', 'missing'])
def test_band_comes_from_a_detected_secondary_when_the_primary_is_not_a_detection(primary_band):
    out = clean(row(1, 101, primary=1, phot_src=0, g=primary_band),          # no row is PS1's photometry source
                row(1, 102, primary=0))
    assert out.loc[1, 'g_row'] == 102 and out.loc[1, 'g_detected']
    assert out.loc[1, 'r_row'] == 101 and out.loc[1, 'i_row'] == 101           # other bands stay on the primary
    assert out.loc[1, 'qualityFlag'] == 0 and out.loc[1, 'ra'] == 10.0


def test_forced_only_band_keeps_the_primary_forced_measurement():
    out = clean(row(1, 101, primary=1, r=FORCED), row(1, 102, primary=0, r=FORCED))
    assert out.loc[1, 'r_row'] == 101 and not out.loc[1, 'r_detected']
    assert out.loc[1, 'rPSFMag'] == FORCED['PSFMag']


def test_object_without_a_primary_row_is_kept():
    out = clean(row(1, 101, primary=0, g=FORCED, r=FORCED), row(1, 102, primary=0))
    assert list(out.index) == [1]
    assert out.loc[1, 'n_primary_rows'] == 0
    assert out.loc[1, 'g_row'] == 102 and out.loc[1, 'g_detected']


def test_two_primary_rows_take_the_higher_snr_detection_and_are_counted():
    out = clean(row(1, 101, primary=1, g=dict(PSFFlux=3e-6)), row(1, 102, primary=1, g=dict(PSFFlux=4e-5)))
    assert out.loc[1, 'n_primary_rows'] == 2
    assert out.loc[1, 'g_row'] == 102


def test_object_columns_come_from_the_primary_row():
    out = clean(row(1, 101, primary=0, ra=10.001), row(1, 102, primary=1, ra=10.0))
    assert out.loc[1, 'ra'] == 10.0 and out.loc[1, 'primaryDetection'] == 1


def test_position_is_the_stack_position_with_the_mean_as_fallback():
    out = clean({**row(1, 101), 'raStack': 10.0001, 'decStack': 20.0002},
                {**row(2, 201), 'raStack': -999.0, 'decStack': -999.0})
    assert (out.loc[1, 'ra'], out.loc[1, 'dec']) == (10.0001, 20.0002)
    assert (out.loc[1, 'raMean'], out.loc[1, 'decMean']) == (10.0, 20.0)
    assert (out.loc[2, 'ra'], out.loc[2, 'dec']) == (10.0, 20.0)


def test_a_stack_row_joined_twice_counts_once():
    dup = row(1, 101)
    out = clean(dup, {**dup, 'raMean': 10.00001}, row(1, 102, primary=0))
    assert out.loc[1, 'n_rows'] == 2


def test_missing_values_become_nan_but_forced_values_stay():
    out = clean(row(1, 101, g=MISSING, r=FORCED))
    assert np.isnan(out.loc[1, 'gPSFMag']) and np.isnan(out.loc[1, 'gPSFFlux'])
    assert out.loc[1, 'rPSFMag'] == FORCED['PSFMag'] and not out.loc[1, 'r_detected']


def test_every_object_appears_exactly_once_and_ps1s_photometry_row_is_taken_when_there_is_one():
    rng = np.random.default_rng(0)
    rows, sid = [], 0
    for obj_id in range(1, 401):
        n = rng.integers(1, 5)
        primaries, sources = rng.random(n) < 0.6, rng.random(n) < 0.5
        for k in range(n):
            sid += 1
            kinds = {b: [DETECTED, FORCED, MISSING][rng.integers(0, 3)] for b in BANDS}
            rows.append(row(obj_id, sid, primary=int(primaries[k]), phot_src=int(sources[k]), ra=10.0 + 0.01 * obj_id, **kinds))
            if rng.random() < 0.05:                                              # an occasional duplicate join
                rows.append(dict(rows[-1]))
    raw = pd.DataFrame(rows)
    out = ps1_stack.clean(raw.copy()).set_index('PanSTARR_ID')
    assert out.index.is_unique and set(out.index) == set(raw.objID)
    by_id = raw.drop_duplicates('uniquePspsSTid').set_index('uniquePspsSTid')
    for b in BANDS:
        src = pd.Series(ps1_stack.flag_set(by_id[f'{b}infoFlag3'], STACK_PHOT_SRC), index=by_id.index)
        detected = ~ps1_stack.flag_set(by_id[f'{b}infoFlag2'], 4) & (by_id[f'{b}PSFFluxErr'] > 0)
        has_src = src.groupby(by_id.objID).any().reindex(out.index)
        chosen = by_id.loc[out[f'{b}_row']].set_index(out.index)
        assert ps1_stack.flag_set(chosen[f'{b}infoFlag3'], STACK_PHOT_SRC)[has_src.values].all()      # PS1's own choice wins
        no_src = ~has_src
        has_detection = detected.groupby(by_id.objID).any().reindex(out.index)
        assert (out[f'{b}_detected'][no_src] == has_detection[no_src]).all()        # else a detection is never passed over


def test_a_missing_value_sets_no_flag_and_is_no_count():
    flags = np.array([0, STACK_PRIMARY, STACK_PRIMARY | STACK_PHOT_SRC, -999])
    assert -999 & STACK_PRIMARY and -999 & STACK_PHOT_SRC                         # why: a raw bit test calls MISSING primary
    assert list(ps1_stack.flag_set(flags, STACK_PRIMARY)) == [False, True, True, False]
    assert list(ps1_stack.flag_set(np.array([4.0, np.nan, -999.0]), 4)) == [True, False, False]
    assert list(ps1_stack.is_missing(np.array([1.0, -999.0, np.nan]))) == [False, True, True]
    c = ps1_stack.count(np.array([12, -999, 0]))
    assert c[0] == 12 and np.isnan(c[1]) and c[2] == 0 and list(ps1_stack.count(np.array([3, -999]), fill=0)) == [3, 0]


def test_a_row_missing_a_band_is_neither_primary_nor_the_bands_photometry_source():
    # PS1 writes -999 into a missing band's infoFlag3; read raw, that has STACK_PRIMARY and STACK_PHOT_SRC set
    missing_g = row(1, 101, primary=0, phot_src=0, g=MISSING)                    # a secondary row with no g at all
    out = clean(missing_g, row(1, 102, primary=0, phot_src=0, g=FORCED))
    assert out.loc[1, 'n_primary_rows'] == 0                                       # no row is primary in any band it measured
    assert out.loc[1, 'g_row'] == 102 and out.loc[1, 'gPSFMag'] == FORCED['PSFMag']   # g from the row that measured it
    assert not out.loc[1, 'g_detected']


def test_ps1s_magnitude_error_is_one_over_snr_and_becomes_a_magnitude_error():
    flux, flux_err = 1e-5, 1e-6                                                    # S/N 10: PS1 writes PSFMagErr = 0.1
    e = ps1_stack.mag_err(np.array([flux_err / flux, -999.0, np.nan]))
    assert np.isclose(e[0], 2.5 / np.log(10) / 10) and np.isnan(e[1]) and np.isnan(e[2])   # 0.1086 mag, as ZTF's would be


def test_a_band_prefers_the_row_measured_on_that_bands_primary_stack():
    # neither row is PS1's adopted measurement and both are forced in g and r: the tie-break is primary in THAT band
    prim_g = dict(**FORCED, infoFlag3=STACK_PRIMARY)
    prim_r = dict(**FORCED, infoFlag3=STACK_PRIMARY)
    out = clean(row(1, 102, primary=0, phot_src=0, g=prim_g, r=FORCED),        # primary in g only
                row(1, 101, primary=0, phot_src=0, g=FORCED, r=prim_r))        # primary in r only (lower id: wins a plain tie)
    assert out.loc[1, 'g_row'] == 102 and out.loc[1, 'r_row'] == 101


def test_band_detection_counts_cover_every_row_and_every_merged_objid():
    a = 1 / 3600
    stack = lambda sid, **kw: {**row(1, sid, **kw), 'ng': 0, 'nr': 0, 'ni': 0}                 # the member with the stack photometry ...
    out = clean(stack(101), stack(102, primary=0, r=FORCED),                                  # ... on two stack images, r detected on one
                {**row(2, 201, dec=20.0 + 0.1 * a, g=FORCED, r=FORCED, i=MISSING), 'ng': 12, 'nr': 9, 'ni': -999})   # its twin: the single-exposure detections
    assert len(out) == 1 and out.n_objids.iloc[0] == 2
    o = out.iloc[0]
    assert (o.g_n_stack_det, o.r_n_stack_det, o.i_n_stack_det) == (2, 1, 2)
    assert (o.g_n_single, o.r_n_single, o.i_n_single) == (12, 9, 0)                           # summed over both objIDs, MISSING as 0
    assert o.ng == 0                                                                           # PS1's own column: the winning objID's alone


def test_missing_values_are_never_read_as_a_magnitude_and_integer_columns_keep_them():
    out = clean(row(1, 101, g=MISSING))
    assert all(np.isnan(out.loc[1, f'g{c}']) for c in ('PSFMag', 'PSFFlux', 'PSFFluxErr'))
    assert out.loc[1, 'gnFrames'] == -999 and out.loc[1, 'ginfoFlag3'] == -999   # as PS1 wrote them, read via flag_set / count
    assert not out.loc[1, 'g_detected']


def test_primary_comes_from_infoflag3_not_the_primarydetection_column():
    out = clean({**row(1, 101, primary=0, ra=10.001), 'primaryDetection': 1},      # flagged primary only by the bad column
                row(1, 102, primary=1, ra=10.0))
    assert out.loc[1, 'ra'] == 10.0 and out.loc[1, 'n_primary_rows'] == 1


def _write_partition(root, norder, npix, rows):
    path = os.path.join(root, f'Norder={norder}', f'Dir={npix // 10000 * 10000}', f'Npix={npix}.parquet')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), path)


def test_objects_reads_the_covering_partitions_and_keeps_an_object_split_across_them_once(tmp_path):
    import hpgeom
    pix = lambda ra, dec: int(hpgeom.angle_to_pixel(2 ** 4, ra, dec, nest=True))
    a, b = pix(10.0, 20.0), pix(200.0, -20.0)
    _write_partition(tmp_path, 4, a, [row(1, 101, ra=10.0), row(2, 201, ra=10.01)])
    _write_partition(tmp_path, 4, b, [row(2, 202, ra=200.0, dec=-20.0), row(3, 301, ra=200.01, dec=-20.0)])
    one = ps1_stack.objects(np.array([10.0]), np.array([20.0]), str(tmp_path))
    assert sorted(one.PanSTARR_ID) == [1, 2]
    both = ps1_stack.objects(np.array([10.0, 200.0]), np.array([20.0, -20.0]), str(tmp_path))
    assert sorted(both.PanSTARR_ID) == [1, 2, 3]
    with pytest.raises(FileNotFoundError):
        ps1_stack.objects(np.array([100.0]), np.array([0.0]), str(tmp_path))


def test_each_band_records_the_skycell_its_row_came_from():
    out = clean({**row(1, 101, primary=1, phot_src=0, g=FORCED), 'skyCellID': 46}, {**row(1, 102, primary=0), 'skyCellID': 56})
    assert out.loc[1, 'g_skycell'] == 56 and out.loc[1, 'g_row'] == 102         # g from the detected secondary
    assert out.loc[1, 'r_skycell'] == 46 and out.loc[1, 'r_row'] == 101         # r from the primary


def test_objids_within_half_an_arcsec_are_one_object_with_each_band_from_the_member_that_has_it():
    a = 1 / 3600
    out = clean(row(1, 101, g=MISSING, r=MISSING, i=MISSING),                    # PS1's split pair: this one has no g, r, i ...
                row(2, 201, dec=20.0 + 0.1 * a),                                 # ... this one has them, 0.1" away
                row(3, 301, dec=20.0 + 2.0 * a),                                 # a real neighbour at 2"
                row(4, 401, ra=11.0), row(4, 402, ra=11.0, primary=0))           # an ordinary object with two rows
    assert sorted(out.index) == [2, 3, 4]                                        # named by its best row's objID
    assert out.loc[2, 'n_objids'] == 2 and out.loc[2, 'n_rows'] == 2 and list(out.loc[[3, 4], 'n_objids']) == [1, 1]
    assert all(out.loc[2, f'{b}_row'] == 201 and out.loc[2, f'{b}_detected'] for b in BANDS)
    assert out.loc[2, 'dec'] == 20.0 + 0.1 * a


def test_close_objids_link_transitively():
    a = 1 / 3600
    out = clean(row(1, 101), row(2, 201, dec=20.0 + 0.4 * a), row(3, 301, dec=20.0 + 0.8 * a))   # 1-2 and 2-3 within 0.5", 1-3 not
    assert len(out) == 1 and out.n_objids.iloc[0] == 3
