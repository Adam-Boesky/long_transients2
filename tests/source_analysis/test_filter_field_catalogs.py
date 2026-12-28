"""filter_field: each band's (ZTF, PS1) status, the comparison it makes, and the catalog an object lands in."""
import numpy as np
import pandas as pd
from unittest import mock

import pytest
from astropy.table import Table

from Filtering import filter_field as ff, envelope, filters, forced, report
from Filtering.filters import GROUPS, Step, compared_filters, confident_filters, measured_filters, passes_all, quality_filters
from Filtering.tally import KEPT, Tally
from Extracting import blend, bright_stars, gaia as gaia_tab, ps1_skycells, ps1_stack

BANDS = ps1_stack.BANDS
OFF = filters.NO_CUTS                  # the pipeline with every optional cut off
CASE_CUTS = OFF.replace(ps1_psf_qf_min=0.85)   # ... for CASES, whose Q code needs the psfQfPerfect cut
# ZTF codes: D S/N >= 5, S S/N >= 5 with sharp 0.8, L S/N < 5, U no detection, X flagged, N not covered, - no ZTF object (covered)
# PS1 codes: D S/N >= 5, L S/N < 5, F forced flux <= 0, M no measurement, X DEFECT, S ON_SPIKE, Q psfQfPerfect 0.8,
# - no PS1 object
ZTF = {'D': dict(det=True, snr=10.0), 'S': dict(det=True, snr=10.0, sharp=0.8), 'L': dict(det=True, snr=4.0), 'U': dict(det=False), 'X': dict(det=True, snr=10.0, flags=1),
       'N': dict(det=False, covered=False), '-': dict(det=False)}
PS1 = {'D': (1e-5, 1e-6, 0, 0, 1.0), 'L': (3e-6, 1e-6, 0, 0, 1.0), 'F': (-1e-6, 1e-6, 0, 0, 1.0),
       'M': (np.nan, np.nan, 0, 0, np.nan), 'X': (1e-5, 1e-6, ps1_stack.DEFECT, 0, 1.0), 'S': (1e-5, 1e-6, 0, ps1_stack.ON_SPIKE, 1.0),
       'Q': (1e-5, 1e-6, 0, 0, 0.8), '-': (np.nan, np.nan, 0, 0, np.nan)}


POS_CELL = tuple(int(v[0]) for v in ps1_skycells.skycell_of([10.0], [20.0]))   # the skycell holding `object_row`'s position


def object_row(ztf: str, ps1: str, n_stack_detections: int = 3) -> dict:
    """One object from three-letter g, r, i status codes per survey, in the columns of the merged table (`field_tables.merge_tables`, `load_merged`)."""
    r = {'ra': 10.0, 'dec': 20.0, 'ccd': 1, 'qid': 1, **{f'{b}_{c}': v for b in BANDS for c, v in (('ccd', 1), ('qid', 1))}, 'ps1_qualityFlag': 0, 'ps1_catalog_missing': False, 'ps1_pos_projcell': POS_CELL[0], 'ps1_pos_skycell': POS_CELL[1], **{f'{b}_ps1_covered': True for b in BANDS}, **{f'{b}_ps1_{c}': 0 for b in BANDS for c in ('projcell', 'skycell')},
         'ps1_nStackDetections': n_stack_detections, 'ps1_n_primary_rows': 1,
         'ztf_idx': -1 if set(ztf) <= {'-', 'N'} else 0, 'ps1_idx': -1 if set(ps1) == {'-'} else 0,
         **{f'{b}_ps1_{c}': v for b in BANDS for c, v in (('idx', -1 if set(ps1) == {'-'} else 0), ('objid', -1 if set(ps1) == {'-'} else 1),   # every band from the one PS1 entry
                                                          ('nStackDetections', n_stack_detections), ('n_primary_rows', 1), ('qualityFlag', 0),
                                                          ('infoFlag3', ps1_stack.STACK_PRIMARY | ps1_stack.STACK_PHOT_SRC))},
         **{f'gaia_{side}_{c}': np.nan for side in filters.GAIA_SIDES for c in ('pm', 'pmra', 'pmdec', 'pmra_err', 'pmdec_err', 'parallax_over_error')}, 'bright_star_d_over_R': np.inf, 'in_star_spike': False,
         'nearest_other_arcsec': np.nan, 'ztf_own_peak': True, 'ps1_epoch': np.nan,
         **{f'{b}_ztf_basin_px': np.nan for b in BANDS}, **{f'{b}_ztf_kron_seeded': False for b in BANDS}, **{f'{b}_ztf_blend_arcsec': np.nan for b in BANDS}}
    for b, zc, pc in zip(BANDS, ztf, ps1):
        z = {'det': False, 'snr': np.nan, 'flags': 0, 'covered': True, **ZTF[zc]}
        flux, err, flag, flag2, qf = PS1[pc]
        meas = np.isfinite(flux)
        r.update({f'{b}_ztf_snr': z['snr'], f'{b}_ztf_flags': z['flags'], f'{b}_ztf_sharp': z.get('sharp', 0.0), f'{b}_ztf_chi': z.get('chi', 1.0), f'{b}_ztf_sky': z.get('sky', 0.0),
                  f'{b}_ztf_covered': z['covered'], f'{b}_ztf_image_built': z.get('built', True), f'{b}_ztf_nan_dist': 20.0, f'{b}_ztf_kron_masked': 0.0,
                  f'{b}_ztf_psf': 20.0 if z['det'] else np.nan, f'{b}_ztf_psf_err': 0.1, f'{b}_ztf_kron': np.nan,
                  f'{b}_ztf_kron_err': np.nan, f'{b}_ztf_kron_rap': np.nan, f'{b}_ps1_kron_rad': np.nan, f'{b}_ztf_maglim_header': 21.0, f'{b}_ztf_mag_5sigma': 21.0, f'{b}_ztf_gpctsig': 1.0, f'{b}_ztf_medpunc': 1.0,
                  f'{b}_ps1_flux': flux, f'{b}_ps1_flux_err': err, f'{b}_ps1_meas': meas,
                  f'{b}_ps1_snr': flux / err if meas else np.nan, f'{b}_ps1_infoFlag': flag, f'{b}_ps1_infoFlag2': flag2,
                  f'{b}_ps1_psfQfPerfect': qf, f'{b}_ps1_psfChiSq': 1.0, f'{b}_ps1_sky': 0.0, f'{b}_ps1_detected': bool(meas and flux > 0 and flux / err >= 5), f'{b}_ps1_nFrames': 10.0,
                  f'{b}_ps1_psf': 20.0 if meas and flux > 0 else np.nan, f'{b}_ps1_psf_err': 0.1,
                  f'{b}_ps1_kron': np.nan, f'{b}_ps1_kron_err': np.nan, f'{b}_sigma': np.nan})
    return r


# (ZTF g r i, PS1 g r i, catalog, comparison per band, survives the >= 2 band rule); the numbers are the cases we discussed
CASES = {
    '1':  ('DDD', 'DDD', 0, (0, 0, 0), True),
    '2':  ('DDD', 'DLL', 0, (0, 1, 1), True),                                  # one two-sided band + D/L bands: in_both, the D/L bands against the forced flux or limit
    '2 D/U': ('DDD', 'D--', -1, (-1, -1, -1), False),                           # ... but D/U bands (no PS1 object) do not count: one two-sided band
    '3 no PS1 measurement': ('DDD', 'DMM', -1, (-1, -1, -1), False),
    '3 forced flux <= 0':   ('DDD', 'DFF', 0, (0, 1, 1), True),                 # a forced flux <= 0 is still a measurement (L): in_both, those bands against the limit
    '4':  ('DDD', 'LLL', 1, (1, 1, 1), True),
    '4 mirrored': ('LLL', 'DDD', 2, (2, 2, 2), True),
    '5':  ('LDD', 'DDD', 0, (-1, 0, 0), True),
    '6':  ('UDD', 'DDD', 0, (-1, 0, 0), True),
    '7':  ('XDD', 'DDD', 0, (-1, 0, 0), True),
    '8':  ('DDD', 'DDX', 0, (0, 0, -1), True),
    '9':  ('LLD', 'LLD', -1, (-1, -1, -1), False),
    'in_both, one two-sided band': ('DUU', 'DDD', -1, (-1, -1, -1), False),
    'one-sided bands of one kind despite a PS1 detection': ('DDX', 'LLD', 1, (1, 1, -1), True),
    'mixed one-sided kinds': ('DUU', 'LDD', -1, (-1, -1, -1), False),
    '10': ('DDD', '---', 1, (1, 1, 1), True),
    '11': ('DDU', '---', 1, (1, 1, -1), True),
    '12': ('DLU', '---', -1, (-1, -1, -1), False),
    '13': ('---', 'DDD', 2, (2, 2, 2), True),
    '14': ('---', 'DDL', 2, (2, 2, -1), True),
    '15': ('---', 'DMM', -1, (-1, -1, -1), False),
    '16': ('---', 'DDX', 2, (2, 2, -1), True),
    'PS1 band on a spike': ('DDD', 'DDS', 0, (0, 0, -1), True),
    'PS1 band mostly masked': ('DDD', 'DQQ', -1, (-1, -1, -1), False),
    'not covered by ZTF': ('NNN', 'DDD', -1, (-1, -1, -1), False),
    'detected by neither': ('LLL', 'LLL', -1, (-1, -1, -1), False),
}


STACK_LIMIT = 22.0                  # the stand-in injection-recovery magnitude of every PS1 stack


@pytest.fixture(scope='module', autouse=True)
def stack_recovery():
    """PS1's injection table is not on disk in tests: every stack recovers LIMIT_COMPLETENESS at STACK_LIMIT (module scope, for `src`)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(ps1_stack, 'stack_recovery_mag', lambda b, proj, cell, p, path=None: np.where(np.asarray(proj) >= 0, STACK_LIMIT, np.nan))
    yield
    mp.undo()


def sort_tally(rows, cuts=OFF, point=None):
    """A table through the quality filters and the sort, as `filter_prepared` does it: (the sorted table, its tally)."""
    src = filters.annotate_morphology(filters.annotate_limits(rows), point)
    tally = Tally(len(src))
    ztf_quality, ps1_quality = quality_filters(src, 'ztf', cuts), quality_filters(src, 'ps1', cuts)
    tally.apply(measured_filters(src) + ztf_quality + ps1_quality)
    src = filters.assign_catalogs(src, passes_all(ztf_quality), passes_all(ps1_quality))
    tally.catalog = src.catalog.values
    tally.apply(compared_filters(src))
    return src, tally


def sort(rows, cuts=OFF, point=None):
    """A table with its statuses and catalogs."""
    return sort_tally(rows, cuts, point)[0]


def confident(rows, cuts=OFF):
    """The tally of a table after the quality filters, the sort and the confident filters."""
    src, tally = sort_tally(rows, cuts)
    for catalog in filters.CATALOG:
        tally.apply(confident_filters(src, catalog, cuts), catalog)
    return tally


def run(s, cuts=OFF):
    """Every filter on a sorted table that already carries its sigmas: (the step table, the candidates per catalog
    name, the table with its record)."""
    with mock.patch.object(ff, 'fit_envelopes', lambda *a: {}), mock.patch.object(ff, 'annotate_sigma', lambda src, envelopes: src):
        src, _, candidates, table = ff.filter_prepared(s, cuts, verbose=False)
    return table, candidates, src


def still_in(tally) -> np.ndarray:
    """The objects with a band still in."""
    return sum(tally.bands[b] for b in BANDS) > 0


def steps(table, catalog: str) -> list:
    """The labels of one catalog's steps ('all': the shared ones), in order, from a step table or a tally."""
    table = table.table() if isinstance(table, Tally) else table
    return list(table.step[table.catalog == catalog])


@pytest.fixture(scope='module')
def src():
    return sort(pd.DataFrame([object_row(z, p) for z, p, *_ in CASES.values()], index=list(CASES)), CASE_CUTS)


@pytest.mark.parametrize('case', CASES)
def test_catalog_and_band_comparisons(src, case):
    _, _, catalog, comparisons, _ = CASES[case]
    assert src.loc[case, 'catalog'] == catalog
    assert tuple(src.loc[case, f'{b}_cat'] for b in BANDS) == comparisons


@pytest.mark.parametrize('case', CASES)
def test_the_chain_keeps_an_object_only_with_two_compared_bands(src, case):
    *_, survives = CASES[case]
    assert still_in(sort_tally(src, CASE_CUTS)[1])[list(CASES).index(case)] == survives
    assert (src.loc[case, 'catalog_reason'] == '') == survives


def test_a_flagged_ps1_band_is_never_read_as_a_non_detection(src):
    assert (src.loc['8', 'i_ztf_status'], src.loc['8', 'i_ps1_status']) == ('D', 'X')
    assert filters.detection_status(src.loc[['8']], 'i')[1][0] == 'D'      # a measurement, on an unusable side
    assert envelope.compared_magnitudes(src.loc[['8']], 'i')[2][0] != src.loc['8', 'i_ps1_rec75_limit']


def test_one_sided_bands_use_the_sub_threshold_measurement_where_brighter_than_the_limit(src):
    used = lambda case, b: envelope.compared_magnitudes(src.loc[[case]], b)                                                 # (ztf, ztf_err, ps1, ps1_err)
    assert used('4', 'g')[2][0] == 20.0 and used('4', 'g')[3][0] > 0 and src.loc['4', 'g_ps1_use_forced']                   # PS1 'L' with a forced mag
    assert used('10', 'g')[2][0] == src.loc['10', 'g_ps1_rec75_limit'] and not src.loc['10', 'g_ps1_use_forced']                                       # no PS1 object: the limit
    assert used('4 mirrored', 'g')[0][0] == 20.0 and used('4 mirrored', 'g')[1][0] > 0 and src.loc['4 mirrored', 'g_ztf_use_meas']   # ZTF 'L', symmetric
    assert used('13', 'g')[0][0] == pytest.approx(filters.ztf_recovery_mag(21.0, 1.0, 1.0), abs=1e-5) and used('13', 'g')[1][0] == 0   # no detection: the recovery limit of the image, not MAGLIM
    s = sort(pd.DataFrame([object_row('DDD', 'LFF')], index=['forced <= 0']), OFF)                        # in_ztf, no magnitude in r, i: the limit
    z, ze, p, pe = envelope.compared_magnitudes(s, 'r')
    assert p[0] == s.loc['forced <= 0', 'r_ps1_rec75_limit'] and pe[0] == 0 and s.loc['forced <= 0', 'r_cat'] == 1


def test_an_in_both_object_drops_its_d_u_bands_and_keeps_d_l_bands_beside_a_single_two_sided_one(src):
    for case, band in (('5', 'g'), ('6', 'g')):
        assert src.loc[case, 'catalog'] == 0 and src.loc[case, f'{band}_cat'] == -1
    for case in ('2', '3 forced flux <= 0'):                                       # one two-sided band + D/L bands: in_both, the D/L bands kept
        assert src.loc[case, 'catalog'] == 0 and tuple(src.loc[case, [f'{b}_cat' for b in BANDS]]) == (0, 1, 1)
    assert src.loc['2 D/U', 'catalog'] == -1 and src.loc['2 D/U', 'catalog_reason'] == 'one two-sided band'
    z = envelope.compared_magnitudes(src.loc[['6']], 'g')[0][0]
    assert z != src.loc['6', 'g_ztf_rec75_limit'] or np.isnan(z)


def test_an_in_pstarr_object_needs_two_ps1_stack_detections_with_or_without_a_ztf_match_and_in_both_none():
    rows = {'in_pstarr, ZTF match, 1 detection': object_row('LLL', 'DDD', 1), 'in_pstarr, ZTF match, 2 detections': object_row('LLL', 'DDD', 2),
            'in_pstarr, no ZTF, 1 detection': object_row('---', 'DDD', 1), 'in_pstarr, no ZTF, 2 detections': object_row('---', 'DDD', 2),
            'in_both, 1 detection': object_row('DDD', 'DDD', 1), 'in_both, 2 detections': object_row('DDD', 'DDD', 2),
            'in_ztf, 1 detection': object_row('DDD', 'LLL', 1)}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    cuts = OFF.replace(ps1_min_stack_detections=2, ps1_min_stack_detections_no_ztf=2)
    survivors = lambda catalog, cuts=cuts: still_in(confident(s, cuts)) & (s.catalog.values == catalog)
    assert list(survivors(2)) == [False, True, False, True, False, False, False]    # the same bar without a ZTF match
    assert list(survivors(2, OFF.replace(ps1_min_stack_detections_no_ztf=2))) == [True, True, False, True, False, False, False]   # each bar is its own cut
    assert list(survivors(0)) == [False, False, False, False, True, True, False]    # in_both: ZTF vouches for it, no stack-detection test
    assert list(survivors(1)) == [False, False, False, False, False, False, True]   # in_ztf: the PS1 side is a limit, no stack test


def test_a_bright_star_mask_makes_the_ztf_side_unusable_only_when_the_mask_is_on():
    rows = {'inside the circle': {**object_row('DDD', 'DDD'), 'bright_star_d_over_R': 0.5},
            'in a spike': {**object_row('UUU', 'DDD'), 'bright_star_d_over_R': 2.0, 'in_star_spike': True},
            'outside': {**object_row('DDD', 'DDD'), 'bright_star_d_over_R': 1.5}}
    frame = pd.DataFrame(list(rows.values()), index=list(rows))
    on = sort(frame, OFF.replace(bright_star_mask=True))
    assert list(on.g_ztf_status) == ['X', 'X', 'D'] and list(on.g_ps1_status) == ['D', 'D', 'D']   # PS1 judges its own side
    assert list(on.catalog) == [-1, -1, 0]                                                       # masked: not comparable
    off = sort(frame, OFF)
    assert list(off.catalog) == [0, 2, 0]


def test_bright_star_distance_is_in_units_of_the_star_mask_radius():
    R = float(bright_stars.bright_star_radius(12.0))
    dec0 = 30.0
    offsets = np.array([0.5, 2.0, 10.0]) * R / 3600                        # along declination, in degrees
    src = pd.DataFrame({'ra': np.full(3, 150.0), 'dec': dec0 + offsets})
    stars = pd.DataFrame({'ra': [150.0], 'dec': [dec0], 'phot_g_mean_mag': [12.0], 'column_pa': [0.0], 'bleed_arm': [np.nan]})
    d = bright_stars.annotate_bright_stars(src, stars).bright_star_d_over_R.values
    assert d[:2] == pytest.approx([0.5, 2.0]) and np.isinf(d[2])


def test_the_sharpness_check_drops_the_band_not_the_object_and_ignores_sub_threshold_detections():
    rows = {'broad in g': object_row('SDD', 'DDD'), 'broad in g and r': object_row('SSD', 'DDD'),
            'broad in g at S/N 4': {**object_row('LDD', 'DDD'), 'g_ztf_sharp': 0.8}, 'no ZTF detection': object_row('---', 'DDD')}
    src = pd.DataFrame(list(rows.values()), index=list(rows)); point = np.ones(len(src), bool)
    label = 'ZTF: |sharp| <= 0.5 at S/N >= 5'
    assert list(dict(filters.ztf_checks(src, 'g', point, OFF.replace(sharp_max=0.5)))[label]) == [False, False, True, True]
    assert label not in dict(filters.ztf_checks(src, 'g', point, OFF))
    s = sort(src, OFF.replace(sharp_max=0.5))
    assert list(s.g_ztf_status) == ['X', 'X', 'L', 'U'] and list(s.catalog) == [0, -1, 0, 2]      # two sound bands keep the object


def test_in_ztf_point_sources_need_a_good_psf_fit_in_each_band_and_the_other_catalogs_do_not():
    rows = {'clean': object_row('DDD', 'LLL'), 'poor fit': {**object_row('DDD', 'LLL'), **{f'{b}_ztf_chi': 3.0 for b in BANDS}},
            'poor fit in g': {**object_row('DDD', 'LLL'), 'g_ztf_chi': 3.0},
            'in_both, poor fit': {**object_row('DDD', 'DDD'), **{f'{b}_ztf_chi': 3.0 for b in BANDS}}}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.catalog) == [1, 1, 1, 0]
    cuts = OFF.replace(in_ztf_chi_max=2.5); label = 'ZTF: DAOPhot chi <= 2.5 (in_ztf point sources)'
    tally = confident(s, cuts)
    assert label in steps(tally, 'in_ztf') and label not in steps(tally, 'in_both')
    assert list(tally.bands['g']) == [True, False, False, True] and list(tally.bands['r'])[:3] == [True, False, True]   # the band, not the object
    extended = dict(filters.branch_band_checks(s.assign(point_source=False), 1, cuts))[label]
    assert list(extended['g'])[:3] == [True, True, True]                                                # point sources only


def test_the_stack_flags_make_a_detected_band_from_a_flagged_entry_unusable_and_leave_limits_alone():
    flagged = lambda row, bit, bands=BANDS: {**row, **{f'{b}_ps1_qualityFlag': bit for b in bands}}
    rows = {'suspect': flagged(object_row('DDD', 'DDD'), ps1_stack.SUSPECT_STACK), 'bad': flagged(object_row('DDD', 'DDD'), ps1_stack.BAD_STACK),
            'clean': object_row('DDD', 'DDD'), 'ztf only, bad': flagged(object_row('DDD', 'LLL'), ps1_stack.BAD_STACK),
            'g from a bad entry': {**flagged(object_row('DDD', 'DDD'), ps1_stack.BAD_STACK, 'g'), 'g_ps1_objid': 2}}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.catalog) == [-1, -1, 0, 1, 0]                       # nothing left to compare; a PS1 limit is not judged by the flag
    assert list(s.g_ps1_status) == ['X', 'X', 'D', 'L', 'X'] and list(s.r_ps1_status) == ['X', 'X', 'D', 'L', 'D']
    assert list(s.g_cat) == [-1, -1, 0, 1, -1] and list(s.r_cat) == [-1, -1, 0, 1, 0]
    tally = confident(s, OFF)                                 # the flags are judged once, in the shared steps
    assert not {'PS1: not BAD_STACK', 'PS1: not SUSPECT_STACK'} & {step for name in filters.CATALOG.values() for step in steps(tally, name)}


def test_the_error_floor_adds_in_quadrature_and_caps_snr_consistently():
    assert filters.floor_err(np.array([0.0, 0.1])) == pytest.approx([0.01, np.hypot(0.1, 0.01)])
    snr = np.array([5.0, 50.0, 1e6])
    floored = filters.floor_snr(snr)
    assert floored[0] == pytest.approx(5.0, rel=2e-3)                       # faint detections barely move (5.0 -> 4.995)
    assert floored[2] == pytest.approx(1.0857 / filters.ERR_FLOOR_MAG, rel=1e-3) # bright ones cap at ~109
    flux, err = np.array([1.0, -0.5]), np.array([1e-6, 0.1])
    assert flux[0] / filters.floor_flux_err(flux, err)[0] == pytest.approx(1.0857 / filters.ERR_FLOOR_MAG, rel=1e-3)
    assert filters.floor_flux_err(flux, err)[1] == pytest.approx(np.hypot(0.1, 0.01 / 1.0857 * 0.5))


def test_the_snr_10_step_comes_last_and_re_checks_the_sigma_rule_on_the_strong_bands():
    rows = {'all strong': object_row('DDD', 'DDD'), 'one weak band': object_row('DDD', 'DDD'), 'one-sided weak limit side': object_row('DDD', 'LLL')}
    rows['one weak band'].update({'i_ps1_snr': 7.0})
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    for b in BANDS:
        s[f'{b}_sigma'] = 4.0                                              # every compared band stands out
    s.loc['one weak band', 'g_sigma'] = 0.0                                # ... except g: only r, i carry it
    table, strong, _ = run(s, OFF.replace(snr_keep=10.0))
    assert steps(table, 'in_both')[-3:] == ['measured sides S/N >= 10', '|σ| > 3 in >= 2 bands at that S/N', '... >= 2 of them the same sign at that S/N']
    assert list(run(s, OFF)[1]['in_both'].index) == ['all strong', 'one weak band']     # off: both are candidates
    assert list(strong['in_both'].index) == ['all strong']                               # on: i goes, g never stood out
    assert list(strong['in_ztf'].index) == ['one-sided weak limit side']                 # a limit side has no S/N to test


def test_a_compared_band_needs_snr_10_on_each_measured_side_but_not_on_a_limit():
    rows = {'two-sided, PS1 at 7': object_row('DDD', 'DDD'), 'one-sided, ZTF at 7': object_row('DDD', 'LLL'),
            'one-sided, ZTF at 12': object_row('DDD', 'LLL')}
    rows['two-sided, PS1 at 7'].update({'g_ps1_snr': 7.0})
    rows['one-sided, ZTF at 7'].update({'g_ztf_snr': 7.0})
    rows['one-sided, ZTF at 12'].update({f'{b}_ztf_snr': 12.0 for b in BANDS})
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert filters.measured_sides_snr_ok(s, 'g').all()                     # off by default
    ok = filters.measured_sides_snr_ok(s, 'g', 10.0)
    assert list(ok) == [False, False, True]                           # the PS1 limit side of a one-sided band has no S/N to test
    assert tuple(s.loc['two-sided, PS1 at 7', [f'{b}_cat' for b in BANDS]]) == (0, 0, 0)   # sorting is still at S/N 5


def test_faint_envelope_edges_are_the_running_extremes_and_the_median_stays():
    mag_grid, dmag_grid = np.arange(19, 23, 1.0), np.linspace(-5, 5, 4001)
    centre, width = np.array([0.0, 0.1, -0.2, 0.0]), np.array([0.2, 0.3, 0.15, 0.25])    # rows at 21 and 22 pull in
    ys = np.exp(-0.5 * ((dmag_grid[None] - centre[:, None]) / width[:, None]) ** 2)
    out = envelope.widen_faint_rows(ys, mag_grid, dmag_grid, from_mag=20.0)
    before = np.array([envelope._row_edges(r, dmag_grid, (3.0, 2.0, 1.0)) [:2] for r in ys])    # (row, lo/hi, level)
    after = np.array([envelope._row_edges(r, dmag_grid, (3.0, 2.0, 1.0))[:2] for r in out])
    assert np.allclose(after[2:, 0], np.minimum.accumulate(before[:, 0])[2:], atol=5e-3)   # lower edges: running minimum
    assert np.allclose(after[2:, 1], np.maximum.accumulate(before[:, 1])[2:], atol=5e-3)   # upper edges: running maximum
    assert [envelope._row_edges(r, dmag_grid, (1.0,))[2] for r in out] == pytest.approx(centre, abs=5e-3)
    assert np.array_equal(out[:2], ys[:2])


def test_an_unmeasured_envelope_row_takes_the_nearest_measured_row():
    ys = np.array([[np.nan, np.nan], [1.0, 2.0], [np.nan, np.nan], [3.0, 4.0], [np.nan, np.nan]])
    assert envelope.fill_unmeasured_rows(ys).tolist() == [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]
    assert np.isnan(envelope.fill_unmeasured_rows(np.full((2, 2), np.nan))).all()
    tabs = {'r': Table({'ZTF_rPSFMag': np.r_[np.full(100, 18.0), np.full(10, 21.0)], 'ZTF_rPSFMagErr': np.full(110, 0.05),
                        'PSTARR_rPSFMag': np.r_[np.full(100, 18.0), np.full(10, 21.0)], 'PSTARR_rPSFMagErr': np.full(110, 0.05)})}
    env = envelope.kde_envelopes(tabs, mag_grid=np.arange(18, 21.01, 0.25), min_per_row=50)['r']
    assert np.allclose(env.kde_ys[-1], env.kde_ys[0]) and not np.isnan(env.kde_ys).any()   # 10 objects at 21: unmeasured, takes the 18 mag row


def test_the_ps1_sky_cut_marks_a_high_sky_ps1_band_untrustworthy_and_can_be_turned_off():
    row = {**object_row('DDD', 'DDD'), 'g_ps1_sky': 3e-7}
    rows = pd.DataFrame([row], index=['high sky in g'])
    assert tuple(sort(rows, OFF).loc['high sky in g', [f'{b}_cat' for b in BANDS]]) == (0, 0, 0)
    s = sort(rows, OFF.replace(ps1_sky_max=1e-7))
    assert s.loc['high sky in g', 'g_ps1_status'] == 'X' and tuple(s.loc['high sky in g', [f'{b}_cat' for b in BANDS]]) == (-1, 0, 0)
    assert 'PS1: residual sky <= 1e-07' in steps(confident(s, OFF.replace(ps1_sky_max=1e-7)), 'all')


def test_the_nframes_cut_marks_a_few_frame_ps1_band_untrustworthy_and_can_be_turned_off():
    rows = pd.DataFrame([{**object_row('DDD', 'DDD'), 'g_ps1_nFrames': 3.0, 'r_ps1_nFrames': 0.0}], index=['few frames'])
    assert tuple(sort(rows, OFF).loc['few frames', [f'{b}_cat' for b in BANDS]]) == (0, 0, 0)
    s = sort(rows, OFF.replace(ps1_min_nframes=4))
    assert tuple(s.loc['few frames', [f'{b}_ps1_status' for b in BANDS]]) == ('X', 'X', 'D')
    assert 'PS1: stack nFrames >= 4' in steps(confident(s, OFF.replace(ps1_min_nframes=4)), 'all')  


def _grids(boundary=2.5, limit=22.0):
    """Blend grids (`Extracting.blend.field_blend_grids`) with one boundary (arcsec) everywhere; north is +y in the image."""
    from Extracting.blend import BLEND_ANGLES, BLEND_MAG_STEP, BLEND_N_SRC, BLEND_NBR_MAGS, BlendGrid
    src_mags = limit - BLEND_MAG_STEP * np.arange(BLEND_N_SRC)[::-1]
    grid = np.full((BLEND_N_SRC, len(BLEND_NBR_MAGS), len(BLEND_ANGLES)), boundary, np.float32)
    return {b: {(1, 1): BlendGrid(src_mags, BLEND_NBR_MAGS, BLEND_ANGLES, grid.copy(), np.array([[-1.0, 0.0], [0.0, 1.0]]) / 3600)} for b in BANDS}


def _pair(sep_arcsec, nbr_ztf_mag, nbr='DDD', nbr_ps1='DDD', grids=None):
    """An in_pstarr object (PS1 PSF 20 in every band) and a neighbour `sep_arcsec` north of it."""
    tgt = {**object_row('---', 'DDD', 4), 'ps1_ra': 10.0, 'ps1_dec': 20.0}
    other = {**object_row(nbr, nbr_ps1), 'dec': 20.0 + sep_arcsec / 3600, 'ps1_ra': 10.0, 'ps1_dec': 20.0 + sep_arcsec / 3600,
             **{f'{b}_ztf_psf': nbr_ztf_mag for b in BANDS}}
    return blend.annotate_blends(pd.DataFrame([tgt, other], index=['target', 'neighbour']), grids or _grids())


def test_a_ps1_only_object_is_hidden_by_a_brighter_matched_neighbour_inside_the_grid_boundary():
    hidden = lambda *a, **k: bool(np.isfinite(_pair(*a, **k).loc['target', 'r_ztf_blend_arcsec']))
    assert hidden(2.0, 19.0) and not hidden(3.0, 19.0)          # the boundary is 2.5"
    assert hidden(2.0, 20.0) and not hidden(2.0, 20.5)          # a neighbour as bright hides it; a fainter one never does
    assert not hidden(2.0, 19.0, nbr_ps1='---')                 # a ZTF detection with no PS1 match is not a neighbour
    s = _pair(2.0, 19.0)
    assert np.isclose(s.loc['target', 'r_ztf_blend_arcsec'], 2.0, atol=1e-3) and np.isclose(s.loc['target', 'r_ztf_blend_dmag'], 1.0)
    assert np.isclose(s.loc['target', 'r_ztf_blend_limit_arcsec'], 2.5) and np.isnan(s.loc['neighbour', 'r_ztf_blend_arcsec'])   # a ZTF-detected band is never a target
    unbuilt = _pair(2.0, 19.0, grids={b: {} for b in BANDS})    # an image the build left without a grid hides nothing, and is marked
    assert s.r_ztf_image_built.all() and not unbuilt.r_ztf_image_built.any() and np.isnan(unbuilt.loc['target', 'r_ztf_blend_arcsec'])


def test_the_boundary_is_the_grids_at_the_pairs_magnitudes_and_direction():
    """A neighbour 2" north (+y, 90 deg), 1 mag brighter than the 20 mag object, on a grid with limit 22."""
    from Extracting.blend import BLEND_ANGLES, BLEND_MAG_STEP, BLEND_NBR_MAGS
    hidden = lambda g: bool(np.isfinite(_pair(2.0, 19.0, grids=g).loc['target', 'r_ztf_blend_arcsec']))
    along = _grids(1.0); across = _grids(1.0)
    for b in BANDS:
        along[b][1, 1].grid[..., BLEND_ANGLES == 90] = 3.0; across[b][1, 1].grid[..., BLEND_ANGLES % 180 == 0] = 3.0
    assert hidden(along) and not hidden(across)                 # only the boundary along the pair counts
    k_src, k_nbr = -1 - int(2.0 / BLEND_MAG_STEP), int(np.argmin(np.abs(BLEND_NBR_MAGS - 19.0)))
    here = _grids(1.0); elsewhere = _grids(3.0)
    for b in BANDS:
        here[b][1, 1].grid[k_src, k_nbr] = 3.0; elsewhere[b][1, 1].grid[k_src, k_nbr] = 1.0
    assert hidden(here) and not hidden(elsewhere)               # ... at the object's and the neighbour's magnitudes
    faint = _grids(1.0, limit=19.0)                             # the object is 1 mag fainter than the grid's limit:
    for b in BANDS:
        faint[b][1, 1].grid[-1] = 3.0                             # judged with the grid's faintest row
    assert hidden(faint)


def test_the_resolvability_check_drops_hidden_in_pstarr_bands_and_no_other_catalogs():
    s = _pair(2.0, 19.0)
    s.loc['target', ['g_ztf_blend_arcsec', 'g_ztf_blend_dmag']] = np.nan    # g resolved, r and i hidden: one band left, fewer than two
    one_left = sort(s, OFF)
    alive = lambda t, catalog, on: list(still_in(confident(t, OFF.replace(ztf_resolved=on))) & (t.catalog.values == catalog))
    assert alive(one_left, 2, False) == [True, False] and alive(one_left, 2, True) == [False, False]
    assert alive(one_left, 0, True) == [False, True]            # in_both is never cut
    s.loc['target', ['r_ztf_blend_arcsec', 'r_ztf_blend_dmag']] = np.nan
    assert alive(sort(s, OFF), 2, True) == [True, False]          # two resolved bands: kept
    assert steps(confident(one_left, OFF.replace(ztf_resolved=True)), 'in_pstarr')[-1] == filters.RESOLVED_STEP   # the last confident step


def test_an_extended_in_ztf_object_with_a_huge_basin_is_dropped():
    ext = lambda px: {**_extended(object_row('DDD', '---')), 'g_ztf_basin_px': 20.0, 'r_ztf_basin_px': px, 'i_ztf_basin_px': np.nan}
    rows = {'extended, 100 px': ext(100.0), 'extended, 400 px in r': ext(400.0),
            'point, 400 px': {**object_row('DDD', '---'), 'r_ztf_basin_px': 400.0}, 'no basin column values': object_row('DDD', '---')}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    alive = lambda px: list(still_in(confident(s, OFF.replace(in_ztf_basin_px_max=px))))
    assert list(s.point_source) == [False, False, True, True]
    assert alive(150) == [True, False, True, True] and alive(None) == [True] * 4


def test_a_ztf_object_that_is_not_its_own_peak_is_compared_in_no_band():
    rows = {'own peak': {**object_row('DDD', '---'), 'ztf_own_peak': True}, 'on a brighter object': {**object_row('DDD', '---'), 'ztf_own_peak': False}}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.catalog) == [1, -1] and list(s.g_ztf_status) == ['D', 'X']
    out = confident(s, OFF).annotate(s)
    assert out.g_dropped_by.iloc[1] == 'ZTF: its own peak (kept by the culling, or matched to PS1)'

def _reference_field(rng, n=6000, kron_offset=0.0):
    """ZTF objects over 18-24 mag, PS1 recovering a fraction of them that falls from 1 at 21 to 0 at 23, and the
    mirror image (PS1 objects that ZTF recovers); Kron `kron_offset` brighter than PSF (0: point sources); one quadrant."""
    mag = rng.uniform(18, 24, n)
    rec = rng.random(n) < np.clip(1 - (mag - 21) / 2, 0, 1)
    rows = [object_row('DDD', 'DDD' if r else '---') for r in rec] + [object_row('DDD' if r else 'UUU', 'DDD') for r in rec]
    s = pd.DataFrame(rows)
    for b in BANDS:
        s[f'{b}_ztf_psf'] = np.where(filters.ztf_detected(s, b), np.r_[mag, mag], np.nan); s[f'{b}_ztf_kron'] = s[f'{b}_ztf_psf'] - kron_offset; s[f'{b}_ztf_kron_err'] = 0.1
        s[f'{b}_ps1_psf'] = np.where(s[f'{b}_ps1_detected'], np.r_[mag, mag], np.nan); s[f'{b}_ps1_kron'] = s[f'{b}_ps1_psf'] - kron_offset; s[f'{b}_ps1_kron_err'] = 0.1
        s[f'{b}_ztf_maglim_header'] = 23.6; s[f'{b}_ztf_mag_5sigma'] = 23.3; s[f'{b}_ps1_nFrames'] = 30.0
    return s, mag, rec


def test_the_ztf_recovery_magnitude_follows_the_image_depth_and_noise_ratio():
    assert filters.ztf_recovery_mag(23.3, 1.0, 1.0, completeness=0.5) == pytest.approx(23.3)                    # 50% recovery is the 5-sigma depth itself
    assert filters.ztf_recovery_mag(23.3, 1.0, 1.0, completeness=0.9) == pytest.approx(23.3 - 2.5 * np.log10(1 + 1.2816 / 5), abs=1e-3)
    assert filters.ztf_recovery_mag(23.3, 1.5, 1.0) < filters.ztf_recovery_mag(23.3, 1.0, 1.0)                     # noisier than modelled: shallower
    assert filters.ztf_recovery_mag(23.3, 1.0, 1.0, snr_min=3.0) > filters.ztf_recovery_mag(23.3, 1.0, 1.0, snr_min=5.0)
    assert np.isnan(filters.ztf_recovery_mag(np.nan, 1.0, 1.0)) and np.isnan(filters.ztf_recovery_mag(23.3, np.nan, 1.0))


def test_annotate_limits_reads_each_survey_off_its_own_image(monkeypatch):
    s, mag, rec = _reference_field(np.random.default_rng(0))
    out = filters.annotate_limits(s)
    assert (out.g_ps1_rec75_limit == STACK_LIMIT).all()
    assert np.allclose(out.g_ztf_rec75_limit, filters.ztf_recovery_mag(23.3, 1.0, 1.0), atol=1e-5)
    ext, _, _ = _reference_field(np.random.default_rng(0), kron_offset=0.5)    # the references' morphology is irrelevant to either
    assert filters.annotate_limits(ext)[['g_ps1_rec75_limit', 'g_ztf_rec75_limit']].equals(out[['g_ps1_rec75_limit', 'g_ztf_rec75_limit']])
    per_cell = lambda b, proj, cell, p, path=None: np.where(np.asarray(cell) == 7, 21.5, np.nan)    # only skycell 7 reaches 90%
    monkeypatch.setattr(ps1_stack, 'stack_recovery_mag', per_cell)
    s.loc[s.index[:10], 'g_ps1_skycell'] = 7
    lim = filters.annotate_limits(s).g_ps1_rec75_limit
    assert (lim.iloc[:10] == 21.5).all() and lim.iloc[10:].isna().all()                             # no stand-in: the others are uncovered


def test_a_band_whose_stack_never_reaches_the_completeness_is_uncovered_by_ps1(monkeypatch):
    rows = {'ztf only': object_row('DDD', '---'), 'ps1 forced only in g': object_row('DDD', 'LDD'), 'ps1 detected in g': object_row('DDD', 'DDD')}
    s = pd.DataFrame(list(rows.values()), index=list(rows))
    s.loc[:, 'g_ps1_skycell'] = 7
    monkeypatch.setattr(ps1_stack, 'stack_recovery_mag', lambda b, proj, cell, p, path=None: np.where((np.asarray(cell) == 7) & (b == 'g'), np.nan, STACK_LIMIT))
    label = f'PS1: stack reaches {100 * filters.LIMIT_COMPLETENESS:g}% at the position'
    assert list(dict(filters.ps1_checks(s, 'g', filters.point_source(s), OFF))[label]) == [False, False, True]                 # waived only for a PS1 detection in the band
    assert dict(filters.ps1_checks(s, 'r', filters.point_source(s), OFF))[label].all()
    out = sort(s, OFF)
    assert list(out.g_ps1_status) == ['X', 'X', 'D'] and out.g_ps1_rec75_limit.isna().all()
    assert list(out.r_ps1_status) == ['U', 'D', 'D'] and list(out.catalog) == [1, 0, 0]            # r and i still carry the first object


def test_the_ps1_stack_is_the_band_rows_skycell_else_the_one_holding_the_position():
    s = pd.DataFrame([object_row('DDD', 'DDD'), object_row('DDD', '---')])
    s.loc[0, ['g_ps1_projcell', 'g_ps1_skycell']] = [1234, 56]
    s.loc[1, ['g_ps1_projcell', 'g_ps1_skycell']] = [-1, -1]
    s['ps1_pos_projcell'], s['ps1_pos_skycell'] = 2000, 3
    proj, cell = filters.ps1_stack_cell(s, 'g')
    assert list(proj) == [1234, 2000] and list(cell) == [56, 3]


def test_an_extended_object_is_detected_and_compared_on_its_kron_photometry_only():
    def extended(ztf_kron_err, ps1_kron_err, ztf_kron=18.5, ps1_kron=18.5):
        r = object_row('DDD', 'DDD')                                                           # PSF S/N 10 on both sides
        r.update({f'{b}_ztf_kron': ztf_kron for b in BANDS}); r.update({f'{b}_ztf_kron_err': ztf_kron_err for b in BANDS})
        r.update({f'{b}_ps1_kron': ps1_kron for b in BANDS}); r.update({f'{b}_ps1_kron_err': ps1_kron_err for b in BANDS})
        return r
    rows = {'kron S/N 10 both': extended(0.1, 0.1), 'ztf kron S/N 3': extended(0.36, 0.1),
            'ztf kron missing': extended(0.1, 0.1, ztf_kron=np.nan), 'ps1 kron missing': extended(0.1, 0.1, ps1_kron=np.nan)}
    s = pd.DataFrame(list(rows.values()), index=list(rows))
    assert not filters.point_source(s).any()                                                       # PSF - Kron = 1.5 in every band
    out = sort(s, OFF)
    assert list(out.g_ztf_status) == ['D', 'L', 'X', 'D'] and list(out.g_ps1_status) == ['D', 'D', 'D', 'X']
    assert list(out.g_cat) == [0, 2, -1, -1]                                                  # Kron S/N 3: PS1 against the ZTF limit
    z, z_err, p, p_err = envelope.compared_magnitudes(out.loc[['kron S/N 10 both']], 'g')
    assert (z[0], z_err[0], p[0], p_err[0]) == (18.5, 0.1, 18.5, 0.1)                            # Kron, never PSF
    mag, err, snr, measured = filters.band_photometry(s, 'g', 'ztf', np.zeros(len(s), bool))
    assert snr[0] == pytest.approx(filters.MAG_SNR / 0.1) and snr[1] == pytest.approx(filters.MAG_SNR / 0.36) and np.isnan(snr[2]) and not measured[2]
    assert 'extended: ZTF Kron measured for a detection at S/N >= 5' in [l for l, _ in filters.ztf_checks(s, 'g', np.zeros(len(s), bool), OFF)]
    faint = {**object_row('LLL', 'DDD'), **{f'{b}_ps1_kron': 18.5 for b in BANDS}, **{f'{b}_ps1_kron_err': 0.1 for b in BANDS}}   # ZTF PSF S/N 4, no ZTF Kron: extended by PS1
    f = sort(pd.DataFrame([faint], index=['faint, no kron']), OFF).iloc[0]
    assert not f.point_source and f.g_ztf_status == 'L' and f.g_cat == 2 and f.catalog == 2 and not f.g_ztf_use_meas   # sub-threshold: the ZTF limit stands in
    psf = filters.band_photometry(s, 'g', 'ztf', np.ones(len(s), bool))                              # as point sources: the PSF numbers
    assert psf[0][0] == 20.0 and psf[2][0] == 10.0 and psf[3].all()


def test_a_band_records_whether_it_compares_psf_or_kron_and_the_magnitudes_follow():
    s, mag, rec = _reference_field(np.random.default_rng(0))
    point, extended = object_row('DDD', '---'), object_row('DDD', '---')
    for r in (point, extended):
        r.update({f'{b}_ztf_kron_err': 0.1 for b in BANDS}); r.update({f'{b}_ztf_maglim_header': 23.6 for b in BANDS}); r.update({f'{b}_ps1_nFrames': 30.0 for b in BANDS})
    point.update({f'{b}_ztf_kron': 20.0 for b in BANDS}); extended.update({f'{b}_ztf_kron': 19.0 for b in BANDS})
    table = pd.concat([s, pd.DataFrame([point, extended], index=['point', 'extended'])])
    out = sort(table, OFF)
    assert list(out.loc[['point', 'extended'], 'point_source']) == [True, False]
    z, _, p, _ = envelope.compared_magnitudes(out.loc[['point', 'extended']], 'g')
    assert list(z) == [20.0, 19.0] and list(p) == list(out.loc[['point', 'extended'], 'g_ps1_rec75_limit'])    # in_ztf: the PS1 side is the limit


def test_the_star_mask_uses_exact_angles_far_from_the_fields_median_declination():
    dec0 = 80.0
    east = lambda arcsec: arcsec / 3600 / np.cos(np.radians(dec0))      # RA offset for a true east offset at dec0
    # a bright object, a faint one 2.8" east of it, and filler rows at Dec 70 that pull the
    # field's median declination far from 80, where a single cos(dec) misjudges east-west distances by ~2x
    src = pd.DataFrame({'ra': [150.0, 150.0 + east(2.8), 10.0, 20.0, 30.0], 'dec': [dec0, dec0, 70.0, 70.0, 70.0],
                        'ztf_idx': [0, 1, 2, 3, 4], 'ps1_idx': -1, 'ps1_ra': np.nan, 'ps1_dec': np.nan})
    stars = pd.DataFrame({'ra': [150.0], 'dec': [dec0], 'phot_g_mean_mag': [14.0], 'column_pa': [0.0], 'bleed_arm': [np.nan]})
    R = float(bright_stars.bright_star_radius(14.0))
    obj = pd.DataFrame({'ra': [150.0 + east(1.5 * R), 150.0 + east(0.75 * R)], 'dec': [dec0, dec0]})
    d = bright_stars.annotate_bright_stars(pd.concat([obj, src[['ra', 'dec']].iloc[2:]], ignore_index=True), stars).bright_star_d_over_R.values
    assert d[0] == pytest.approx(1.5, abs=0.01) and d[1] == pytest.approx(0.75, abs=0.01)


def test_an_object_is_not_masked_by_its_own_star_entry():
    R = float(bright_stars.bright_star_radius(14.0))
    src = pd.DataFrame({'ra': [150.0, 150.0], 'dec': [30.0, 30.0 + R / 3600]})
    stars = pd.DataFrame({'ra': [150.0], 'dec': [30.0], 'phot_g_mean_mag': [14.0], 'column_pa': [0.0], 'bleed_arm': [np.nan]})      # the first object itself, as a PS1 point source
    d = bright_stars.annotate_bright_stars(src, stars).bright_star_d_over_R.values
    assert np.isinf(d[0]) and d[1] == pytest.approx(1.0, abs=0.01)                      # one mask radius away


def test_a_limit_only_supports_a_change_in_the_direction_it_constrains():
    class Env:                                                                  # a stand-in envelope: sigma = dmag / 0.1
        def sigma(self, mag, dmag):
            return np.asarray(dmag) / 0.1, np.zeros(len(dmag), bool)
    rows = {'in_ztf brighter than the PS1 limit': object_row('DDD', '---'), 'in_ztf fainter than the PS1 limit': object_row('DDD', '---'),
            'in_pstarr brighter than the ZTF limit': object_row('UUU', 'DDD'), 'in_pstarr fainter than the ZTF limit': object_row('UUU', 'DDD'),
            'in_ztf against a forced measurement': object_row('DDD', 'LLL')}
    rows['in_ztf fainter than the PS1 limit'].update({f'{b}_ztf_psf': 23.5 for b in BANDS})         # PS1 stack limit 22.0
    rows['in_pstarr fainter than the ZTF limit'].update({f'{b}_ps1_psf': 21.5 for b in BANDS})      # ZTF limit ~20.75 (m5 21.0, eta 1)
    rows['in_ztf against a forced measurement'].update({f'{b}_ps1_psf': 20.5 for b in BANDS})       # ZTF 20: fainter in PS1, two-sided
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    out = envelope.annotate_sigma(s, {m: {b: Env() for b in BANDS} for m in filters.MORPHOLOGIES})
    p_lim, z_lim = s.loc['in_ztf brighter than the PS1 limit', 'g_ps1_rec75_limit'], s.loc['in_pstarr brighter than the ZTF limit', 'g_ztf_rec75_limit']
    assert out.g_sigma.round(1).tolist() == [round((20.0 - p_lim) / 0.1, 1), 0.0, round((z_lim - 20.0) / 0.1, 1), 0.0, -5.0]


def test_every_step_carries_its_group_in_pipeline_order():
    s = sort(pd.DataFrame([object_row('DDD', 'DDD'), object_row('DDD', '---')]), OFF)
    for b in BANDS:
        s[f'{b}_sigma'] = 4.0
    table = run(s, OFF.replace(bright_star_mask=True, gaia_nsigma=5.0, snr_keep=10.0))[0]
    shared, in_both = table[table.catalog == 'all'], table[table.catalog == 'in_both']
    order = list(GROUPS)
    for groups in (list(shared.group), list(in_both.group)):
        assert [order.index(g) for g in groups] == sorted(order.index(g) for g in groups)
    assert set(shared.group) == {'structure', 'quality', 'comparison'} and shared.step.iloc[-1] == filters.COMPARABLE
    assert in_both.step.iloc[0] == 'sorted into in_both' and set(in_both.group) == {'comparison', 'confident', 'population', 'interesting', 'best'}


def test_a_position_in_a_bad_polar_skycell_has_no_usable_ps1_side_with_or_without_a_ps1_object():
    pole = {'ra': 157.9, 'dec': 73.85}                                          # inside bad skycell 2583.046; 2583.056 is good
    bad = {**pole, **{f'{b}_ps1_{c}': v for b in BANDS for c, v in (('projcell', 2583), ('skycell', 46))}}
    rows = {'in_both, bad cell': {**object_row('DDD', 'DDD'), **bad}, 'in_ztf, bad cell': {**object_row('DDD', '---'), **bad},
            'in_pstarr, bad cell': {**object_row('UUU', 'DDD'), **bad}, 'in_ztf, good cell': object_row('DDD', '---'),
            'in_both, g from a bad cell': {**object_row('DDD', 'DDD'), **pole, **{f'{b}_ps1_{c}': v for b in BANDS for c, v in (('projcell', 2583), ('skycell', 56))},
                                           'g_ps1_skycell': 46}}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.g_ps1_status) == ['X', 'X', 'X', 'U', 'X'] and list(s.g_cat) == [-1, -1, -1, 1, -1]
    assert list(s.r_ps1_status) == ['X', 'X', 'X', 'U', 'D'] and list(s.r_cat) == [-1, -1, -1, 1, 0]      # only the bad band goes
    assert list(s.catalog) == [-1, -1, -1, 1, 0]                                 # nothing comparable in a bad skycell
    assert 'PS1: not in a flagged polar skycell' in [l for l, _ in filters.ps1_checks(s, 'g', s.point_source.values, OFF)]


def test_skycell_lookup_matches_mast_and_the_bad_list():
    from Extracting import ps1_skycells as sc
    proj, cell = sc.skycell_of([157.9, 10.0], [73.85, 20.0])                    # MAST's ps1filenames.py: 2583 / 046 (badflag 1)
    assert (proj[0], cell[0]) == (2583, 46) and sc.is_bad([157.9], [73.85])[0] and not sc.is_bad([10.0], [20.0])[0]
    assert len(sc.bad_cells()) == 461 and (2583, 46) in sc.bad_cells()
    centres = [(l.split()[0], float(l.split()[1]), float(l.split()[2])) for l in open(sc.BAD_CELLS_FILE) if l.startswith('skycell.')]
    names = [tuple(int(v) for v in n.split('.')[1:]) for n, _, _ in centres]
    cover = sc.covering_skycells([r for _, r, _ in centres], [d for _, _, d in centres])
    below_cap = np.array([d < 84 for _, _, d in centres])                      # the tessellation is special-cased at the pole
    hit = np.array([n in {(int(p), int(c)) for p, c in row} for n, row in zip(names, cover)])
    assert hit[below_cap].mean() > 0.99                                         # every listed centre lies in its own skycell
    assert sc.is_bad([r for _, r, _ in centres][:50], [d for _, _, d in centres][:50]).all()


def test_the_skycell_check_judges_each_band_by_its_own_row_and_is_liberal_without_a_ps1_object():
    s = pd.DataFrame({'ra': [157.9] * 3, 'dec': [73.85] * 3, 'ps1_idx': [0, 1, -1],
                      'g_ps1_projcell': [2583, 2583, -1], 'g_ps1_skycell': [46, 56, -1],                  # 046 is bad, 056 is not
                      'r_ps1_projcell': [2583, 2583, -1], 'r_ps1_skycell': [56, 46, -1],
                      'i_ps1_projcell': [2583, 2583, -1], 'i_ps1_skycell': [56, 56, -1]})
    assert list(filters.ps1_skycell_bad(s, 'g')) == [True, False, True] and list(filters.ps1_skycell_bad(s, 'r')) == [False, True, True]
    assert list(filters.ps1_skycell_bad(s, 'i')) == [False, False, True] and list(filters.ps1_skycell_bad(s)) == [True, True, True]


def test_the_sharpness_check_can_be_limited_to_point_sources():
    src = pd.DataFrame([object_row('SSS', 'DDD')] * 2, index=['point', 'extended']); point = np.array([True, False])
    everyone, point_only = OFF.replace(sharp_max=0.5), OFF.replace(sharp_max=0.5, sharp_point_only=True)
    assert list(dict(filters.ztf_checks(src, 'r', point, everyone))['ZTF: |sharp| <= 0.5 at S/N >= 5']) == [False, False]
    assert list(dict(filters.ztf_checks(src, 'r', point, point_only))['ZTF: |sharp| <= 0.5 at S/N >= 5 (point sources)']) == [False, True]


def test_spike_strips_run_from_the_star_along_the_eight_angles_out_to_their_length_and_not_across():
    G = 10.0; R = bright_stars.bright_star_radius(G); L = float(bright_stars.spike_length(G)); W = bright_stars.SPIKE_WIDTH_ARCSEC
    assert L == pytest.approx(bright_stars.SPIKE_L16 * bright_stars.SPIKE_GROWTH ** 6) and L > 2 * R
    dec0, cosd = 30.0, np.cos(np.radians(30.0))
    def at(d_arcsec, pa, across=0.0):                                               # a position d along PA with an offset across
        th = np.radians(pa); dx = d_arcsec * np.sin(th) + across * np.cos(th); dy = d_arcsec * np.cos(th) - across * np.sin(th)
        return 150.0 + dx / 3600 / cosd, dec0 + dy / 3600
    pts = [at(0.7 * L, 90), at(0.7 * L, 30), at(0.7 * L, 150), at(0.7 * L, 210),            # along a spike, beyond the circle: masked
           at(1.2 * L, 90), at(0.7 * L, 60), at(0.7 * L, 90, across=W)]                    # past the tip, between spikes, off to the side: not
    src = pd.DataFrame({'ra': [p[0] for p in pts], 'dec': [p[1] for p in pts]})
    stars = pd.DataFrame({'ra': [150.0], 'dec': [dec0], 'phot_g_mean_mag': [G], 'column_pa': [0.0], 'bleed_arm': [np.nan]})
    out = bright_stars.annotate_bright_stars(src, stars)
    assert list(out.in_star_spike) == [True, True, True, True, False, False, False]
    assert list(bright_stars.bright_star_masked(out)) == [True, True, True, True, False, False, False]
    assert out.bright_star_d_over_R.iloc[0] == pytest.approx(0.7 * L / R, rel=1e-3) and 0.7 * L / R > 1   # along the spike but outside the circle: the strip did it
    turned = bright_stars.annotate_bright_stars(src, stars.assign(column_pa=60.0))           # detector turned 60 deg: strips along 60, 90, 150, 210, ...
    assert list(turned.in_star_spike) == [True, True, True, True, False, True, False]


def test_the_bleed_trail_is_longer_and_only_on_its_side_of_the_column():
    G = 10.0; L, trail = float(bright_stars.spike_length(G)), float(bright_stars.spike_length(G, bleed=True))
    assert trail == pytest.approx(bright_stars.BLEED_L16 * bright_stars.BLEED_GROWTH ** 6) and trail > 2 * L
    d = 0.5 * (L + trail) / 3600                                                    # past a spike's tip, inside the trail's
    src = pd.DataFrame({'ra': [150.0, 150.0], 'dec': [30.0 + d, 30.0 - d]})          # north and south of the star
    stars = pd.DataFrame({'ra': [150.0], 'dec': [30.0], 'phot_g_mean_mag': [G], 'column_pa': [0.0], 'bleed_arm': [np.nan]})
    spikes = lambda **columns: list(bright_stars.annotate_bright_stars(src, stars.assign(**columns)).in_star_spike)
    assert spikes() == [True, True]                                                 # side unknown: both column arms get the trail's length
    assert spikes(bleed_arm=0.0) == [True, False] and spikes(bleed_arm=180.0) == [False, True]
    assert spikes(bleed_arm=0.0, column_pa=180.0) == [False, True]                  # +y pointing south: the trail runs south




def test_the_record_holds_the_step_that_dropped_each_band_and_the_step_at_which_the_object_left():
    src = pd.DataFrame({'ra': [1.0, 2.0, 3.0]})
    on = lambda *v: np.array(v, bool)
    tally = Tally(3)
    tally.catalog = np.array([0, -1, 0])
    tally.apply([Step('structure', 'start', {'g': on(1, 1, 1), 'r': on(1, 1, 1), 'i': on(1, 0, 1)}),
                 Step('quality', 'quality A', {'g': on(1, 0, 1), 'r': on(1, 0, 1), 'i': on(0, 0, 1)})])
    tally.apply([Step('confident', 'confident B', {'g': on(1, 1, 0), 'r': on(1, 1, 1), 'i': on(1, 1, 1)}),
                 Step('interesting', '|σ| step', on(1, 1, 0))], catalog=0)          # object-wide: every band goes
    out = tally.annotate(src)
    assert list(out.outcome) == ['candidate', 'dropped: quality A', 'dropped: |σ| step']
    assert tally.table()[['catalog', 'step', 'objects']].values.tolist() == [['all', 'start', 3], ['all', 'quality A', 2], ['in_both', 'confident B', 2], ['in_both', '|σ| step', 1]]
    assert list(tally.candidates(src)['in_both'].n_big_dmag_bands) == [2]
    assert list(out.g_dropped_by) == [KEPT, 'quality A', 'confident B']
    assert list(out.i_dropped_by) == ['quality A', 'start', '|σ| step']
    assert list(out.r_dropped_by) == [KEPT, 'quality A', '|σ| step']


def test_a_position_where_dr2_has_no_catalog_gives_the_ps1_side_nothing_to_say():
    from Extracting import ps1_skycells
    assert list(ps1_skycells.catalog_missing([200.0, 200.0, 10.0, 215.0, 76.5], [35.48, 35.6, -31.0, -33.0, -27.0])) == [True, False, True, True, True]
    assert list(ps1_skycells.catalog_missing([200.0, 200.0, 200.0, 200.0], [35.4579, 35.4995, 35.4565, 35.5025])) == [True, True, False, False]  # 10" pad
    rows = {'ztf only, in a box': {**object_row('DDD', '---'), 'ps1_catalog_missing': True}, 'ztf only, covered': object_row('DDD', '---')}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.catalog) == [-1, 1] and 'PS1: catalog covers the position' in [l for l, _ in filters.ps1_checks(s, 'g', s.point_source.values, OFF)]


def test_without_a_ps1_object_a_band_needs_ps1_objects_nearby_for_its_limit_to_stand_in():
    rows = {'ztf only, PS1 reaches it': object_row('DDD', '---'), 'ztf only, no PS1 objects near in g': {**object_row('DDD', '---'), 'g_ps1_covered': False},
            'matched, flag irrelevant': {**object_row('DDD', 'DDD'), 'g_ps1_covered': False}}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.g_ps1_status) == ['U', 'X', 'D'] and list(s.catalog) == [1, 1, 0]            # r and i still carry the second object
    assert "PS1: objects within 1' in the band" in [l for l, _ in filters.ps1_checks(s, 'g', s.point_source.values, OFF)]


def gaia_sides(ztf: dict, ps1: dict = None) -> pd.DataFrame:
    """Gaia match columns from each side's {column: values}; the PS1 side unmatched unless given."""
    n = len(next(iter(ztf.values())))
    ps1 = ps1 or {c: [np.nan] * n for c in ztf}
    return pd.DataFrame({f'gaia_{side}_{c}': v for side, cols in (('ztf', ztf), ('ps1', ps1)) for c, v in cols.items()})


def test_the_proper_motion_cut_uses_the_components_errors_in_quadrature():
    s = gaia_sides({'pmra': [3.0, 3.0, np.nan], 'pmdec': [4.0, 4.0, np.nan], 'pmra_err': [0.5, 1.5, np.nan],
                    'pmdec_err': [0.5, 1.5, np.nan], 'parallax_over_error': [1.0, 1.0, np.nan]})
    assert filters.gaia_pm_significance(s, 'ztf')[:2] == pytest.approx([10.0, 10 / 3])   # pm 5, sigma 0.5 and 1.5
    pm_ok, plx_ok = filters.gaia_population_ok(s)
    assert list(pm_ok) == [False, True, True] and list(plx_ok) == [True, True, True]   # no Gaia match passes


def test_either_gaia_match_can_cut_an_object():
    still = {'pmra': [0.1, 0.1, 0.1], 'pmdec': [0.0, 0.0, 0.0], 'pmra_err': [0.5, 0.5, 0.5], 'pmdec_err': [0.5, 0.5, 0.5], 'parallax_over_error': [0.0, 0.0, 0.0]}
    moving = {'pmra': [300.0, np.nan, 0.1], 'pmdec': [0.0, np.nan, 0.0], 'pmra_err': [0.5, np.nan, 0.5], 'pmdec_err': [0.5, np.nan, 0.5], 'parallax_over_error': [0.0, np.nan, 9.0]}
    pm_ok, plx_ok = filters.gaia_population_ok(gaia_sides(still, moving))             # the PS1 match alone moves, is absent, has a parallax
    assert list(pm_ok) == [False, True, True] and list(plx_ok) == [True, True, False]
    pm_ok, plx_ok = filters.gaia_population_ok(gaia_sides(moving, still))             # and the same from the ZTF match
    assert list(pm_ok) == [False, True, True] and list(plx_ok) == [True, True, False]


def test_a_ztf_detection_with_a_failed_psf_fit_is_unusable_if_a_point_source():
    rows = {'good': object_row('DDD', '---'), 'chi 7 in r': object_row('DDD', '---')}
    src = pd.DataFrame(list(rows.values()), index=list(rows))
    src.loc['chi 7 in r', 'r_ztf_chi'] = 7.0
    for point, expect in ((True, [True, False]), (False, [True, True])):          # an extended object's PSF fit fails by nature
        assert list(dict(filters.ztf_checks(src, 'r', np.full(2, point), filters.Cuts()))['ZTF: DAOPhot chi <= 6 (point sources)']) == expect
        assert list(dict(filters.ztf_checks(src, 'r', np.full(2, point), filters.Cuts(chi_point_only=False)))['ZTF: DAOPhot chi <= 6']) == [True, False]
    assert not any('chi' in label for label, _ in filters.ztf_checks(src, 'r', np.ones(2, bool), OFF))


def test_a_ps1_band_with_a_failed_psf_fit_is_unusable():
    rows = {'good': object_row('DDD', 'DDD'), 'chi2 40 in r': object_row('DDD', 'DDD'), 'no ps1': object_row('DDD', '---')}
    src = pd.DataFrame(list(rows.values()), index=list(rows))
    src.loc['chi2 40 in r', 'r_ps1_psfChiSq'] = 40.0
    src.loc['no ps1', 'r_ps1_psfChiSq'] = 100.0
    ok = dict(filters.ps1_checks(src, 'r', filters.point_source(src), filters.Cuts()))['PS1: psfChiSq <= 36 (point sources)']
    assert list(ok) == [True, False, True]
    assert list(dict(filters.ps1_checks(src, 'r', np.zeros(3, bool), filters.Cuts()))['PS1: psfChiSq <= 36 (point sources)']) == [True, True, True]
    assert not any('psfChiSq' in label for label, _ in filters.ps1_checks(src, 'r', filters.point_source(src), OFF))


def test_stack_detections_count_only_the_ps1_entries_that_lend_a_detected_band():
    pstarr = lambda n=3, **band: {**object_row('LLL', 'DDD', n_stack_detections=n), **band}
    rows = {'one entry': pstarr(),
            'g from a second detected entry': pstarr(g_ps1_objid=2, g_ps1_nStackDetections=2),
            'i forced from a second entry': {**object_row('LLL', 'DDL'), 'i_ps1_objid': 2, 'i_ps1_nStackDetections': 5},
            'g from a bad one-detection entry': pstarr(g_ps1_objid=2, g_ps1_nStackDetections=1, g_ps1_qualityFlag=ps1_stack.BAD_STACK),
            'two one-detection entries': pstarr(1, g_ps1_objid=2)}           # unflagged, both detected: they add up
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.catalog) == [2, 2, 2, 2, 2] and s.loc['g from a bad one-detection entry', 'g_ps1_status'] == 'X'
    assert list(filters.ps1_stack_detections(s)) == [3, 5, 3, 3, 2]
    two = {f'{b}_ps1_qualityFlag': ps1_stack.BAD_STACK for b in BANDS}                # in PS1 a one-detection entry is BAD_STACK
    s = sort(pd.DataFrame([pstarr(1, g_ps1_objid=2, **two)]), OFF)
    assert list(s.catalog) == [-1]


def test_ps1s_missing_value_in_a_flag_or_count_is_no_flag_and_no_count():
    # -999 read as bits would be BAD_STACK, SUSPECT_STACK, DEFECT, ON_SPIKE, ... all at once
    missing = {f'{b}_ps1_{c}': -999 for b in BANDS for c in ('infoFlag', 'infoFlag2', 'qualityFlag', 'nStackDetections')}
    rows = {'clean': object_row('LLL', 'DDD'), 'missing flags': {**object_row('LLL', 'DDD'), **missing}}
    src = pd.DataFrame(list(rows.values()), index=list(rows))
    point = filters.point_source(src)
    for b in BANDS:
        checks = dict(filters.ps1_checks(src, b, point, filters.Cuts()))
        for label in [l for l, _, _ in filters.PS1_BAND_FLAGS] + [l for l, _ in filters.PS1_ENTRY_FLAGS]:
            assert list(checks[label]) == [True, True], label
    s = sort(src, OFF)
    assert list(filters.ps1_stack_detections(s)) == [3, 0]                    # a missing count adds nothing (not -999 detections) ...
    frames = src.assign(r_ps1_nFrames=[10.0, -999.0])                   # ... and a missing frame count is not "enough frames"
    assert list(dict(filters.ps1_checks(frames, 'r', point, filters.Cuts(ps1_min_nframes=4)))['PS1: stack nFrames >= 4']) == [True, False]


def test_a_ps1_object_seen_only_in_a_neighbouring_skycell_is_unusable_in_every_band():
    overlap = {f'{b}_ps1_n_primary_rows': 0 for b in BANDS}
    rows = {'primary': object_row('DDD', 'DDD'), 'overlap only': {**object_row('DDD', 'DDD'), **overlap}, 'no ps1': {**object_row('DDD', '---'), **overlap},
            'g from an overlap-only entry': {**object_row('DDD', 'DDD'), 'g_ps1_n_primary_rows': 0}}       # each band is judged by its own PS1 entry
    src = pd.DataFrame(list(rows.values()), index=list(rows))
    for b in BANDS:
        ok = dict(filters.ps1_checks(src, b, filters.point_source(src), filters.Cuts()))['PS1: a row from the primary skycell']
        assert list(ok) == [True, False, True, b != 'g']
    assert not any('primary skycell' in label for label, _ in filters.ps1_checks(src, 'r', filters.point_source(src), OFF))


def test_a_ps1_detection_measured_off_the_primary_stack_is_unusable_and_a_limit_is_not_judged_by_it():
    off = lambda bands, flag=ps1_stack.STACK_PHOT_SRC: {f'{b}_ps1_infoFlag3': flag for b in bands}      # PS1 used it, but not from the primary stack
    rows = {'primary': object_row('LLL', 'DDD'), 'g off primary': {**object_row('LLL', 'DDD'), **off('g')},
            'all off primary': {**object_row('LLL', 'DDD'), **off(BANDS)}, 'missing flag': {**object_row('LLL', 'DDD'), **off('g', -999)},
            'off primary, only a limit': {**object_row('DDD', 'LLL'), **off(BANDS)}}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), filters.Cuts())
    assert list(s.g_ps1_status) == ['D', 'X', 'X', 'X', 'L'] and list(s.r_ps1_status) == ['D', 'D', 'X', 'D', 'L']
    assert list(s.catalog) == [2, 2, -1, 2, 1]                          # in_ztf keeps its PS1 limits; a missing flag is not primary
    assert not any('primary stack' in label for label, _ in filters.ps1_checks(s, 'r', s.point_source.values, OFF))



def test_each_object_is_judged_against_the_envelope_of_its_own_morphology():
    class Env:                                                                  # sigma = dmag / scale
        def __init__(self, scale): self.scale = scale
        def sigma(self, mag, dmag): return np.asarray(dmag) / self.scale, np.zeros(len(dmag), bool)
    def with_kron(row, excess):                      # both surveys: PSF - Kron = excess in every band, errors 0.1
        return {**row, **{f'{b}_{side}_kron': 20.0 - excess for b in BANDS for side in ('ztf', 'ps1')}, **{f'{b}_{side}_kron_err': 0.1 for b in BANDS for side in ('ztf', 'ps1')}}
    rows = {'point': with_kron(object_row('DDD', 'DDD'), 0.0), 'extended': with_kron(object_row('DDD', 'DDD'), 1.0)}
    for r in rows.values(): r.update({f'{b}_ztf_psf': 20.5 for b in BANDS})                         # dmag = +0.5 in PSF; Kron dmag = 0 (both Kron 19.0)
    rows['extended'].update({f'{b}_ztf_kron': 19.5 for b in BANDS})                                  # ... and +0.5 in Kron for the extended one
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(filters.morphology(s)) == ['point', 'extended']
    out = envelope.annotate_sigma(s, {'point': {b: Env(0.1) for b in BANDS}, 'extended': {b: Env(0.5) for b in BANDS}})
    assert out.g_sigma.round(1).tolist() == [5.0, 1.0]                      # the same 0.5 mag change: 5 sigma for a star, 1 for a galaxy


def test_the_envelope_clip_follows_a_rolling_median_and_removes_only_far_outliers():
    rng = np.random.default_rng(0); n = 4000
    mag = rng.uniform(17, 23, n); d = rng.normal(0.02 * (mag - 17), 0.05 + 0.03 * (mag - 17))    # a drifting, widening population
    d[:20] += 3.0                                                                               # twenty far outliers
    med, mad = envelope.rolling_median_mad(mag, d)
    in_range = envelope.ENVELOPE_MAG_GRID >= 17                                                       # the grid starts brighter than the sample
    assert np.allclose(med[in_range], 0.02 * (envelope.ENVELOPE_MAG_GRID[in_range] - 17), atol=0.03) and np.all(np.diff(mad[in_range][4:-4]) > -0.01)   # tracks the drift and the widening
    rows = [{**object_row('DDD', 'DDD'), **{f'{b}_ztf_psf': m + x / 2 for b in BANDS}, **{f'{b}_ps1_psf': m - x / 2 for b in BANDS}} for m, x in zip(mag, d)]
    s = sort(pd.DataFrame(rows), OFF)
    keep = envelope.clip_envelope_sample(s, {b: np.ones(n, bool) for b in BANDS}, 5.0)['g']
    assert not keep[:20].any() and keep[20:].mean() > 0.999                                    # the outliers go, the population stays


def test_a_sub_threshold_measurement_is_used_only_when_brighter_than_the_limit(src):   # `src` for its stack-limit patch
    rows = {'forced 4 sigma, fainter than the limit': object_row('DDD', 'LLL'), 'forced 4 sigma, brighter than the limit': object_row('DDD', 'LLL')}
    for b in BANDS:                                                              # PS1 limit 22.0 (STACK_LIMIT)
        rows['forced 4 sigma, fainter than the limit'].update({f'{b}_ps1_flux': 3.8e-6, f'{b}_ps1_flux_err': 0.95e-6, f'{b}_ps1_snr': 4.0, f'{b}_ps1_psf': 22.45})
        rows['forced 4 sigma, brighter than the limit'].update({f'{b}_ps1_flux': 6.0e-6, f'{b}_ps1_flux_err': 1.5e-6, f'{b}_ps1_snr': 4.0, f'{b}_ps1_psf': 21.95})
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.catalog) == [1, 1]
    assert not s.loc['forced 4 sigma, fainter than the limit', 'g_ps1_use_forced'] and s.loc['forced 4 sigma, brighter than the limit', 'g_ps1_use_forced']


def test_a_forced_ztf_measurement_resorts_a_ps1_only_object():
    rows = {'measured': object_row('---', 'DDD'), 'faint': object_row('---', 'DDD'), 'no flux': object_row('---', 'DDD')}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.catalog) == [2, 2, 2]
    targets = forced.forced_targets(s, np.ones(len(s), bool))
    assert all(targets[b].all() for b in BANDS)
    phot = pd.DataFrame([dict(index=i, band=b, mag=mag, mag_err=1.0857 / abs(snr), snr=snr)
                         for i, mag, snr in (('measured', 20.0, 20.0), ('faint', 21.5, 2.0), ('no flux', np.nan, -1.0))
                         for b in BANDS]).set_index('index')
    s2 = sort(forced.apply_forced(s, phot), OFF)
    assert list(s2.catalog) == [0, 2, 2]                                      # D/D -> in_both; L beside D stays in_pstarr; a flux <= 0 keeps the limit
    assert list(s2.r_ztf_status) == ['D', 'L', 'L'] and list(s2.r_ztf_forced) == [True, True, True]   # a flux <= 0 is still a measurement, as PS1's
    assert np.isnan(s2.loc['no flux', 'r_ztf_psf']) and not s2.loc['no flux', 'r_ztf_use_meas'] and s2.loc['no flux', 'r_cat'] == 2
    assert s2.loc['measured', 'r_ztf_psf_err'] == pytest.approx(np.hypot(1.0857 / 20, filters.ERR_FLOOR_MAG))       # the calibration floor, as on catalog values
    assert s2.loc['measured', 'r_ztf_snr'] == pytest.approx(filters.floor_snr(np.array([20.0]))[0]) and s2.loc['no flux', 'r_ztf_snr'] == pytest.approx(-1.0, abs=1e-3)
    assert s2.loc['faint', 'r_ztf_rec75_limit'] < 21.5 and not s2.loc['faint', 'r_ztf_use_meas']   # fainter than the limit: the limit stands
    assert forced.forced_targets(s2, np.ones(len(s2), bool))['r'].tolist() == [False, False, False]
    phot.loc['no flux', ['mag', 'mag_err', 'snr']] = phot.loc['measured', ['mag', 'mag_err', 'snr']].values
    phot.loc[(phot.index == 'no flux') & (phot.band != 'g'), ['mag', 'mag_err', 'snr']] = [np.nan, np.nan, -1.0]
    s3 = sort(forced.apply_forced(s, phot), OFF)                    # detected in g only, flux <= 0 in r, i: in_both, like PS1's 'DFF'
    assert s3.loc['no flux', 'catalog'] == 0 and [s3.loc['no flux', f'{b}_cat'] for b in BANDS] == [0, 2, 2]


def test_a_forced_ztf_flux_brighter_than_ps1_is_flagged_at_any_snr():
    rows = {k: object_row('---', 'DDD') for k in ('brighter', 'fainter', 'catalog detection', 'brighter below S/N 5')}
    rows['catalog detection'] = object_row('DDD', 'DDD')
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    phot = pd.DataFrame([dict(index=i, band=b, mag=20.0, mag_err=1.0857 / 20, snr=20.0) for i in ('brighter', 'fainter') for b in BANDS]
                        + [dict(index='brighter below S/N 5', band=b, mag=20.0, mag_err=1.0857 / 4, snr=4.0) for b in BANDS]).set_index('index')
    s2 = sort(forced.apply_forced(s, phot), OFF)
    assert s2.loc['brighter below S/N 5', 'r_ztf_status'] == 'L' and s2.loc['brighter', 'r_ztf_status'] == 'D'
    for b in BANDS:
        s2[f'{b}_sigma'] = [-5.0, 5.0, -5.0, -5.0]                            # ZTF brighter, fainter; brighter in ZTF's own catalog; brighter, not a detection
    assert filters.forced_brighter(s2).tolist() == [True, False, False, True]


def test_a_forced_ztf_detection_drops_an_extended_ps1_only_objects_bands():
    ext = {**object_row('---', 'DDD'), **{f'{b}_ps1_kron': 18.5 for b in BANDS}, **{f'{b}_ps1_kron_err': 0.1 for b in BANDS}}   # extended by PS1
    s = sort(pd.DataFrame([ext] * 2, index=['detected', 'faint']), OFF)
    assert not s.point_source.any() and list(s.catalog) == [2, 2]
    assert all(forced.forced_targets(s, np.ones(len(s), bool))[b].all() for b in BANDS)
    phot = pd.DataFrame([dict(index=i, band=b, mag=mag, mag_err=1.0857 / snr, snr=snr)
                         for i, mag, snr in (('detected', 20.0, 20.0), ('faint', 21.5, 2.0)) for b in BANDS]).set_index('index')
    s2 = sort(forced.apply_forced(s, phot), OFF)
    assert not s2.point_source.any()                                          # a PSF magnitude without a Kron has no say in the morphology
    assert list(s2.r_ztf_status) == ['X', 'L'] and list(s2.r_cat) == [-1, 2]  # a source ZTF has but cannot judge; below S/N 5 the limit stands
    assert list(s2.catalog) == [-1, 2] and not s2.loc['faint', 'r_ztf_use_meas']


def test_a_proper_motion_must_be_significant_and_above_the_quaia_limit():
    # AT2017dm-like AGN (1.29 mas/yr at 5.3 sigma, G 18.9), a star (12 mas/yr at 40 sigma), a faint star under Quaia's
    # limit at G 20.5 (5 mas/yr < 7.9), a fast but insignificant motion, and a significant motion with no Gaia G
    src = gaia_sides({'pmra': [1.015, 12.0, 5.0, 8.0, 3.0], 'pmdec': [-0.802, 0.0, 0.0, 0.0, 0.0],
                      'pmra_err': [0.271, 0.3, 0.5, 4.0, 0.3], 'pmdec_err': [0.188, 0.3, 0.5, 4.0, 0.3],
                      'g': [18.9, 17.0, 20.5, 18.0, np.nan], 'parallax_over_error': [0.5, 0.0, 0.0, 0.0, 6.0]})
    assert filters.gaia_pm_significance(src, 'ztf')[0] == pytest.approx(5.3, abs=0.1)
    assert float(filters.quaia_pm_limit(18.25)) == pytest.approx(1.0) and float(filters.quaia_pm_limit(20.25)) == pytest.approx(10 ** 0.8)
    pm_ok, plx_ok = filters.gaia_population_ok(src)
    assert list(pm_ok) == [True, False, True, True, False]       # without G, significance alone decides
    assert list(plx_ok) == [True, True, True, True, False]


def _extended(row):
    """`row` made extended: PSF - Kron = 1 mag in every band on both sides, Kron errors 0.1."""
    for b in BANDS:
        for s in ('ztf', 'ps1'):
            row.update({f'{b}_{s}_kron': row[f'{b}_{s}_psf'] - 1.0 if np.isfinite(row[f'{b}_{s}_psf']) else np.nan, f'{b}_{s}_kron_err': 0.1})
    return row


def test_the_kron_masking_check_applies_to_extended_objects_only():
    rows = {'clean': _extended(object_row('DDD', 'DDD')), 'masked 30%': {**_extended(object_row('DDD', 'DDD')), 'r_ztf_kron_masked': 0.3}}
    src = pd.DataFrame(list(rows.values()), index=list(rows))
    label = 'extended: ZTF Kron aperture <= 10% masked'
    assert list(dict(filters.ztf_checks(src, 'r', np.zeros(2, bool), filters.Cuts()))[label]) == [True, False]
    assert list(dict(filters.ztf_checks(src, 'r', np.ones(2, bool), filters.Cuts()))[label]) == [True, True]
    assert not any('masked' in l and 'Kron' in l for l, _ in filters.ztf_checks(src, 'r', np.zeros(2, bool), OFF))


def test_a_band_with_a_measurement_brighter_than_the_envelopes_is_dropped_after_the_sort():
    rows = {'20 mag': object_row('DDD', 'DDD'), 'r at 14 mag in ZTF': object_row('DDD', 'DDD'), 'in_ztf, r at 14 mag': object_row('DDD', '---')}
    src = pd.DataFrame(list(rows.values()), index=list(rows))
    src.loc[['r at 14 mag in ZTF', 'in_ztf, r at 14 mag'], 'r_ztf_psf'] = 14.0
    s = sort(src, OFF)
    assert list(s.r_cat) == [0, 0, 1]                                        # the bright band is still sorted
    assert list(filters.in_envelope_range(s, 'r')) == [True, False, False] and list(filters.in_envelope_range(s, 'g')) == [True] * 3   # a limit side is never too bright
    tally = confident(s, OFF)
    assert filters.RANGE_STEP in steps(tally, 'in_both') and list(tally.bands['r']) == [True, False, False] and list(tally.bands['g']) == [True] * 3   # the band, not the object
    kron = s.assign(i_ps1_kron=14.5)                                          # a point source's Kron magnitude counts too
    assert list(filters.in_envelope_range(kron, 'i')) == [False, False, True]     # the in_ztf row compares PS1's limit in i


def test_bright_star_mask_radius_keeps_its_faint_end_and_grows_by_1p5_per_magnitude():
    assert bright_stars.bright_star_radius(16.0) == pytest.approx(850.0 * 1.4 ** -16)
    assert bright_stars.bright_star_radius(10.0) / bright_stars.bright_star_radius(11.0) == pytest.approx(1.5)


def test_bright_stars_are_moved_to_the_gaia_obs_epoch_by_their_proper_motion():
    dt = gaia_tab.GAIA_OBS_EPOCH - 2016.0
    gaia = pd.DataFrame({'ra': [150.0, 150.0, 150.0], 'dec': [60.0, 60.0, 60.0], 'phot_g_mean_mag': [8.0, 9.0, 15.0],
                         'pmra': [1000.0, np.nan, 0.0], 'pmdec': [-500.0, np.nan, 0.0], 'ref_epoch': [2016.0, 2016.0, 2016.0]})
    st = bright_stars.bright_stars(860, gaia=gaia)
    assert len(st) == 2                                                    # G 15 is not a mask star
    assert (st.dec.values[0] - 60.0) * 3.6e6 == pytest.approx(-500.0 * dt)
    assert (st.ra.values[0] - 150.0) * 3.6e6 * np.cos(np.radians(60.0)) == pytest.approx(1000.0 * dt)
    assert (st.ra.values[1], st.dec.values[1]) == (150.0, 60.0)              # no proper motion: left in place
    no_pm = bright_stars.bright_stars(860, gaia=gaia[['ra', 'dec', 'phot_g_mean_mag']])
    assert (no_pm.ra.values == 150.0).all()                                # a table without astrometry: unchanged


def test_gaia_is_matched_at_the_ztf_position_and_epoch_and_at_the_ps1_position_and_epoch():
    a = 1 / 3600                                                             # a star at 300 mas/yr in declination, J2016
    gaia = pd.DataFrame({'ra': [150.0, 151.0], 'dec': [60.0, 60.0], 'phot_g_mean_mag': [17.0, 18.0], 'pmra': [0.0, 0.0], 'pmdec': [300.0, 0.0],
                         'pm': [300.0, 0.0], 'pmra_error': [0.1, 0.1], 'pmdec_error': [0.1, 0.1], 'parallax_over_error': [1.0, 1.0], 'ref_epoch': [2016.0, 2016.0]})
    at = lambda year: 60.0 + 0.3 * (year - 2016.0) * a
    # the star seen by both; by ZTF only; by PS1 only; and a PS1 object paired with a ZTF object still at the star's 2012 place
    src = pd.DataFrame({'ra': 150.0, 'dec': [at(2021.0), at(2021.0), at(2012.0), at(2012.0)], 'ztf_idx': [0, 1, -1, 2],
                        'ps1_ra': [150.0, np.nan, 150.0, 150.0], 'ps1_dec': [at(2012.0), np.nan, at(2012.0), at(2012.0)],
                        'ps1_epoch': [2012.0, np.nan, 2012.0, 2012.0]})
    out = ff.annotate_gaia(src, gaia)
    assert out.gaia_ztf_sep_arcsec.values[:2] == pytest.approx([0.0, 0.0], abs=1e-3) and np.isnan(out.gaia_ztf_sep_arcsec.values[2:]).all()   # 2.7" off at 2021
    assert out.gaia_ps1_sep_arcsec.values[[0, 2, 3]] == pytest.approx([0.0, 0.0, 0.0], abs=1e-3) and np.isnan(out.gaia_ps1_sep_arcsec.values[1])
    assert out.gaia_ps1_pm.values[3] == pytest.approx(300.0)
    assert not filters.gaia_population_ok(out)[0][[0, 1, 2, 3]].any()        # every one of them is cut as a moving star
    no_epoch = ff.annotate_gaia(src.assign(ps1_epoch=np.nan), gaia)          # without a stack epoch the PS1 side uses PS1_EPOCH (2012.5)
    assert no_epoch.gaia_ps1_sep_arcsec.values[[0, 2, 3]] == pytest.approx([0.15, 0.15, 0.15], abs=1e-3)


def test_gaia_field_reads_its_table_or_cuts_one_from_the_dr4_mirror(tmp_path):
    from Downloading import gaia as mirror
    with pytest.raises(FileNotFoundError, match='no Gaia DR4 table'):                    # no table, no mirror
        gaia_tab.gaia_field(1, data_dir=str(tmp_path), box=(9.0, 11.0, 4.0, 6.0))
    rows = pd.DataFrame({c: [0.0, 0.0] for c in mirror.COLUMNS}).assign(source_id=[4295806720, 2**62 + 7], ra=[10.0, 30.0], dec=[5.0, 5.0],
                                                                       phot_g_mean_mag=[9.0, 12.0], ref_epoch=2017.5)
    for code in {mirror.region_codes(2, mirror.healpix_nested(2, np.array([r]), np.array([5.0])))[0] for r in (9.0, 10.0, 11.0, 30.0)}:
        (tmp_path / 'gaia_dr4' / 'dataset' / f'region={code}').mkdir(parents=True)
        rows.to_parquet(tmp_path / 'gaia_dr4' / 'dataset' / f'region={code}' / 'a.parquet')
    pd.DataFrame({'source_id': [1], **{c: [0.0] for c in mirror.NSS_COLUMNS}}).to_parquet(mirror.nss_patch_path(str(tmp_path / 'gaia_dr4')))   # `read_box` fills from it; nothing here needs it
    g = gaia_tab.gaia_field(1, data_dir=str(tmp_path), box=(9.0, 11.0, 4.0, 6.0))
    assert g.ra.unique().tolist() == [10.0] and g.source_id.dtype == np.int64           # only the box; ids exact
    assert (tmp_path / 'gaia_cache' / '000001_gaia_dr4.parquet').exists()
    assert len(gaia_tab.gaia_field(1, data_dir=str(tmp_path))) == len(g)                       # read back without a box


def test_reading_a_box_the_mirror_does_not_fully_hold_is_an_error(tmp_path):
    from Downloading import gaia as mirror
    code = mirror.region_codes(2, mirror.healpix_nested(2, np.array([10.0]), np.array([5.0])))[0]
    (tmp_path / 'dataset' / f'region={code}').mkdir(parents=True)
    pd.DataFrame({c: [0.0] for c in mirror.COLUMNS}).assign(source_id=[1]).to_parquet(tmp_path / 'dataset' / f'region={code}' / 'a.parquet')
    with pytest.raises(FileNotFoundError, match='lacks part of the box'):
        mirror.read_box(9.0, 40.0, 4.0, 6.0, out=str(tmp_path))                          # reaches cells with no file


def test_annotate_gaia_carries_the_dr4_source_id_exactly_and_flags_as_nullable():
    gaia = pd.DataFrame({'ra': [150.0], 'dec': [60.0], 'ref_epoch': [2017.5], 'pmra': [0.0], 'pmdec': [0.0], 'pm': [0.0],
                         'pmra_error': [0.1], 'pmdec_error': [0.1], 'parallax_over_error': [1.0], 'phot_g_mean_mag': [18.0],
                         'source_id': [2**62 + 12345], 'unreliable_astrometry': pd.array([None], dtype='boolean'), 'ruwe': [1.1]})
    src = pd.DataFrame({'ra': [150.0, 151.0], 'dec': [60.0, 60.0], 'ztf_idx': [0, 1], 'ps1_ra': [150.0, np.nan], 'ps1_dec': [60.0, np.nan], 'ps1_epoch': np.nan})
    out = ff.annotate_gaia(src, gaia)
    for side in filters.GAIA_SIDES:                                          # the first object matches on both sides, the second on neither
        ids = out[f'gaia_{side}_source_id']
        assert ids.dtype == 'Int64' and ids[0] == 2**62 + 12345 and pd.isna(ids[1])
        assert out[f'gaia_{side}_ruwe'].values[0] == pytest.approx(1.1) and np.isnan(out[f'gaia_{side}_ruwe'].values[1])
        assert pd.isna(out[f'gaia_{side}_unreliable_astrometry'][0]) and np.isnan(out[f'gaia_{side}_bp'].values[0])   # null flag stays null; absent column is missing
        assert {o.replace('gaia_', f'gaia_{side}_', 1) for _, o, _ in ff.GAIA_EXTRA} <= set(out.columns)


def test_the_population_cut_warns_that_the_dr4_cuts_are_pending():
    src = gaia_sides({c: [np.nan] for c in ('pmra', 'pmdec', 'pmra_err', 'pmdec_err', 'parallax_over_error', 'g')})
    with pytest.warns(UserWarning, match='DR4-specific cuts are not implemented'):
        filters.gaia_population_ok(src)

def test_a_seeded_ztf_kron_is_a_ztf_measurement_of_an_extended_object_only():
    def seeded(row, on=True):
        for b in ('g', 'r'):                                       # no DAOPhot detection in g, r: the builder's Kron at the position
            row.update({f'{b}_ztf_kron': 19.0, f'{b}_ztf_kron_err': 0.1, f'{b}_ztf_kron_seeded': on})
        row['i_ztf_kron_seeded'] = False
        return row
    rows = {'extended, seeded': seeded(_extended(object_row('UUD', 'DDD'))),
            'extended, not seeded': seeded(_extended(object_row('UUD', 'DDD')), on=False),
            'point, seeded': seeded(object_row('UUD', 'DDD'))}
    s = sort(pd.DataFrame(list(rows.values()), index=list(rows)), OFF)
    assert list(s.g_ztf_status) == ['D', 'U', 'U'] and list(s.r_ztf_status) == ['D', 'U', 'U']   # a point source is judged on PSF
    assert list(s.catalog) == [0, -1, -1]          # measured in ZTF: in_both; else one two-sided band beside U/D bands: not comparable


def test_extended_needs_5_sigma_combined_and_each_measuring_survey_to_agree():
    def row(ps1_kron, ztf_kron):                                       # PSF 20.0 +- 0.1 on both sides, Kron errors 0.1
        r = object_row('DDD', 'DDD')
        r.update({f'{b}_{side}_{c}': v for b in BANDS for side, k in (('ps1', ps1_kron), ('ztf', ztf_kron)) for c, v in (('kron', k), ('kron_err', 0.1))})
        return r
    rows = {'both 1.5 mag': row(18.5, 18.5),
            'both 0.5 mag (4.5 sigma combined)': row(19.5, 19.5),                # each survey 3.2 sigma: not 5 combined
            'PS1 1.5 mag, ZTF point': row(18.5, 20.0),                            # 8.5 sigma combined, but ZTF finds none
            'PS1 1.5 mag, no ZTF Kron': row(18.5, np.nan)}                         # ZTF measures no band: PS1 decides
    s = pd.DataFrame(list(rows.values()), index=list(rows))
    assert list(filters.point_source(s)) == [False, True, True, False]


def test_a_band_fainter_than_psf_21_votes_point():
    def row(psf):                                                      # PSF - Kron 1.5 mag at 0.1 errors in every band and survey
        r = object_row('DDD', 'DDD')
        r.update({f'{b}_{side}_{c}': v for b, m in zip(BANDS, psf) for side in ('ps1', 'ztf')
                  for c, v in (('psf', m), ('psf_err', 0.1), ('kron', m - 1.5), ('kron_err', 0.1))})
        return r
    rows = {'all bright': row((20.0, 20.0, 20.0)),
            'all faint': row((21.5, 21.5, 21.5)),
            'g bright only': row((20.0, 21.5, 21.5)),                  # one extended band of three measured
            'r faint only': row((20.0, 21.5, 20.0))}                   # two of three
    s = pd.DataFrame(list(rows.values()), index=list(rows))
    assert list(filters.point_source(s)) == [False, True, True, False]


def test_the_step_table_and_the_significant_bands_count_only_the_bands_still_in():
    rows = {'two big bands': object_row('DDD', 'DDD'), 'one of them too bright': object_row('DDD', 'DDD')}
    src = pd.DataFrame(list(rows.values()), index=list(rows))
    src.loc['one of them too bright', 'g_ztf_psf'] = 14.0                    # g leaves at the range step, so only r is big
    s = sort(src, OFF).assign(g_sigma=5.0, r_sigma=5.0, i_sigma=0.0)
    table, candidates, out = run(s, OFF)
    cand = candidates['in_both']
    assert list(cand.index) == ['two big bands']
    assert filters.RANGE_STEP in steps(table, 'in_both') and table.objects[table.catalog == 'in_both'].iloc[-1] == len(cand)
    assert list(report.significant_bands_table({'in_both': out.loc[cand.index]}).index) == ['gr']


def test_a_decided_morphology_is_kept_when_an_object_is_sorted_again():
    r = object_row('DDD', 'DDD')                                             # PSF - Kron 1.5 mag in every band and survey: extended
    r.update({f'{b}_{side}_{c}': v for b in BANDS for side in ('ps1', 'ztf') for c, v in (('kron', 18.5), ('kron_err', 0.1))})
    src = pd.DataFrame([r])
    assert not sort(src, OFF).point_source.iloc[0]
    assert sort(src, OFF, point=np.array([True])).point_source.iloc[0]   # `rejudge_forced`: the forced PSF magnitude has no say


def test_a_band_without_a_ztf_limit_has_no_sigma():
    class Flat:                                                              # an envelope that puts every finite dmag at 4 sigma
        def sigma(self, mag, dmag):
            return (np.where(np.isfinite(dmag), 4.0, np.nan),)
    src = pd.DataFrame([{**object_row('---', 'DDD'), 'g_ztf_mag_5sigma': np.nan}])
    s = envelope.annotate_sigma(sort(src, OFF), {m: {b: Flat() for b in BANDS} for m in filters.MORPHOLOGIES})
    assert s.g_cat.iloc[0] == 2 and np.isnan(s.g_sigma.iloc[0]) and s.r_sigma.iloc[0] == 4.0   # not 0: a NaN is not a measured agreement
