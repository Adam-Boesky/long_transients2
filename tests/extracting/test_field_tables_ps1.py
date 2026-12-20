"""field_tables.ps1_field: which PS1 objects a field keeps, and which quadrant each is assigned, on synthetic images."""
import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS

from Extracting import field_tables as ft, ps1_stack, ztf_kron as zk, ztf_objects as zo

SIZE = 100                                     # pixels per side, 1"/px


def _wcs(ra0):
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [ra0, 0.0]
    w.wcs.crpix = [SIZE / 2 + 0.5, SIZE / 2 + 0.5]
    w.wcs.cdelt = [-1 / 3600, 1 / 3600]
    return w


# Two quadrants overlapping by 40": A centred at RA 10 deg, B 60" west of it (RA falls with x, so A's x > 60 is in B).
WCS_A, WCS_B = _wcs(10.0), _wcs(10.0 - 60 / 3600)


def _bad(*pixels):
    bad = np.zeros((SIZE, SIZE), bool)
    for x, y in pixels:
        bad[y, x] = True
    return bad


def _sky(wcs, x, y):
    ra, dec = wcs.pixel_to_world_values(x, y)
    return float(ra), float(dec)


@pytest.fixture
def field(monkeypatch):
    """Quadrant A has a bad pixel 3 px from the overlap object; B has one 15 px away, plus a pixel masked in g only. A is
    the deeper image (MAGLIM 22 against 21)."""
    near_x, near_y = 80, 50                                          # A-pixel of the overlap object
    ra_o, dec_o = _sky(WCS_A, near_x, near_y)
    bx, by = (int(round(float(v))) for v in WCS_B.world_to_pixel_values(ra_o, dec_o))
    tie_ax, tie_ay = 85, 20                                          # the tie object, masked in every band of A
    ra_t, dec_t = _sky(WCS_A, tie_ax, tie_ay)
    tbx, tby = (int(round(float(v))) for v in WCS_B.world_to_pixel_values(ra_t, dec_t))
    ra_c, dec_c = _sky(WCS_A, 70, 80)                                # a clean overlap object: far from every mask in both
    masks = {
        (1, 1): {b: (_bad((near_x + 3, near_y), (tie_ax, tie_ay)), WCS_A) for b in 'gri'},
        (1, 2): {'g': (_bad((bx - 15, by), (tbx, tby)), WCS_B), 'r': (_bad((bx - 15, by)), WCS_B),
                 'i': (_bad((bx - 15, by)), WCS_B)},
    }
    from scipy.ndimage import distance_transform_edt
    with_dist = lambda bad, wcs: (bad, zo._unpack_dist(zo._pack_dist(distance_transform_edt(~bad))), wcs)
    monkeypatch.setattr(zo, 'quadrant_mask', lambda field, ccd, qid, band, data_dir=None: with_dist(*masks[(ccd, qid)][band]))
    depth = {(1, 1): dict(maglim_header=22.0, gpctsig=1.3, medpunc=1.0, mag_5sigma=21.7), (1, 2): dict(maglim_header=21.0, gpctsig=1.2, medpunc=1.0, mag_5sigma=20.7)}
    monkeypatch.setattr(zo, 'quadrant_depth', lambda field, ccd, qid, band, data_dir=None: depth[(ccd, qid)])
    cat = pd.DataFrame({
        'PanSTARR_ID': [1, 2, 3, 4, 5],
        'ra': [_sky(WCS_A, 10, 50)[0], ra_o, ra_t, 11.0, ra_c],       # A only, overlap near a mask in A, tie, outside both, clean overlap
        'dec': [_sky(WCS_A, 10, 50)[1], dec_o, dec_t, 0.0, dec_c],
        **{f'{b}{c}': v for b in 'gri' for c, v in (('PSFFlux', 1.0), ('PSFFluxErr', 0.1), ('nFrames', 10))},
    })
    monkeypatch.setattr(ps1_stack, 'objects', lambda ra, dec, directory=None: cat.copy())
    return ft.ps1_field(0, [(1, 1), (1, 2)])[0].set_index('PanSTARR_ID')


def test_objects_outside_every_image_are_dropped_and_the_rest_kept(field):
    assert sorted(field.index) == [1, 2, 3, 5]


def test_an_object_in_one_image_takes_that_quadrant_in_every_band(field):
    for b in 'gri':
        assert (field.loc[1, f'{b}_ccd'], field.loc[1, f'{b}_qid']) == (1, 1) and field.loc[1, f'{b}_covered']
        assert field.loc[1, f'{b}_maglim_header'] == 22.0 and field.loc[1, f'{b}_mag_5sigma'] == pytest.approx(21.7) and field.loc[1, f'{b}_gpctsig'] == pytest.approx(1.3)


def test_a_clean_image_beats_a_deeper_one_where_the_position_is_near_a_mask(field):
    for b in 'gri':                                                  # A is deeper but its copy is 3 px from a mask
        assert (field.loc[2, f'{b}_ccd'], field.loc[2, f'{b}_qid']) == (1, 2)
        assert field.loc[2, f'{b}_nan_dist_px'] == pytest.approx(15) and field.loc[2, f'{b}_maglim_header'] == 21.0


def test_among_clean_images_the_deeper_one_wins(field):
    for b in 'gri':
        assert (field.loc[5, f'{b}_ccd'], field.loc[5, f'{b}_qid']) == (1, 1) and field.loc[5, f'{b}_maglim_header'] == 22.0


def test_coverage_is_decided_band_by_band(field):
    assert not field.loc[3, 'g_covered'] and field.loc[3, 'g_ccd'] == -1 and np.isnan(field.loc[3, 'g_maglim_header']) and np.isnan(field.loc[3, 'g_mag_5sigma'])   # masked in g everywhere
    assert field.loc[3, 'r_covered'] and (field.loc[3, 'r_ccd'], field.loc[3, 'r_qid']) == (1, 2)                 # B's r is clean there


def _band(ra, dec, snr):
    return pd.DataFrame({'ra': ra, 'dec': dec, 'snr': snr, 'mag': 20.0, 'magerr': 0.1, 'chi': 1.0, 'sharp': 0.0, 'flags': 0})


def test_merge_bands_links_every_pair_without_a_band_order_and_averages_positions():
    s = 1 / 3600                                                              # one arcsecond, in degrees
    g = _band([10.0], [20.0], [50.0])                                         # the star in g
    r = _band([10.0 + 0.2 * s, 10.0 + 1.5 * s], [20.0, 20.0], [100.0, 5.0])    # the star 0.2" off, a faint neighbour 1.5" away
    i = _band([10.0, 10.0 + 0.4 * s], [20.0 + 0.2 * s, 20.0 + 3.0 * s], [20.0, 8.0])   # the star; an unrelated i source 3" away
    for order in ({'g': g, 'r': r, 'i': i}, {'i': i, 'r': r, 'g': g}):
        o = zo.merge_bands(order).sort_values(['ra', 'dec']).reset_index(drop=True)
        n = o[['g_idx', 'r_idx', 'i_idx']].ge(0).sum(axis=1)
        assert len(o) == 3 and sorted(n) == [1, 1, 3]
        star = o[n == 3].iloc[0]
        assert (star.g_idx, star.r_idx, star.i_idx) == (0, 0, 0)
        assert abs(star.ra - (10.0 + 0.2 * s * 100 / 170)) < 1e-7              # S/N-weighted mean: r (100) pulls hardest
        assert 0 < star.r_sep < 0.2 and star.g_sep > 0
        assert set(zip(o.g_idx, o.r_idx, o.i_idx)) == {(0, 0, 0), (-1, 1, -1), (-1, -1, 1)}


def test_merge_bands_splits_a_component_with_two_rows_of_one_band_at_its_longest_edge():
    s = 1 / 3600
    g = _band([10.0], [20.0], [10.0])
    r = _band([10.0 + 0.3 * s], [20.0], [10.0])                               # r1: 0.3" from g1
    i = _band([10.0 + 0.9 * s, 10.0 - 0.8 * s], [20.0, 20.0], [10.0, 10.0])  # i1: 0.6" from r1 (mutual); i2: 0.8" from g1 (mutual with g1)
    o = zo.merge_bands({'g': g, 'r': r, 'i': i})
    counts = o[['g_idx', 'r_idx', 'i_idx']].ge(0).sum(axis=1)
    assert len(o) == 2 and sorted(counts) == [1, 3]                           # the 0.8" g-i2 edge goes; i2 stands alone
    three = o[counts == 3].iloc[0]
    assert (three.g_idx, three.r_idx, three.i_idx) == (0, 0, 0)


def test_ps1_neighbourhood_reports_coverage_and_the_median_frames_of_the_nearest_ps1_objects():
    s = 1 / 3600
    ps1 = pd.DataFrame({'ra': [10.0] * 5 + [12.0], 'dec': 20.0 + np.array([1, 2, 3, 4, 5, 0]) * s,
                        **{f'{b}nFrames': [4, 6, 8, 10, 30, 2] for b in 'gri'},
                        **{f'{b}PSFFlux': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] for b in 'gri'}, **{f'{b}PSFFluxErr': [0.1] * 6 for b in 'gri'}})
    ps1.loc[:4, 'gPSFFlux'] = np.nan                                           # nothing measured in g near (10, 20)
    out = ft.ps1_neighbourhood(np.array([10.0, 50.0]), np.array([20.0, 0.0]), ps1)
    assert out.r_ps1_nframes_local[0] == 8 and np.isnan(out.r_ps1_nframes_local[1])    # the far 2-frame object is no neighbour
    assert out.r_ps1_covered[0] and not out.r_ps1_covered[1] and not out.g_ps1_covered[0]


def test_ps1_neighbourhood_ignores_a_neighbour_whose_frame_count_is_missing():
    s = 1 / 3600
    ps1 = pd.DataFrame({'ra': [10.0] * 3, 'dec': 20.0 + np.array([1, 2, 3]) * s,
                        **{f'{b}nFrames': [10, 12, -999] for b in 'gri'},             # PS1's MISSING: that row has no band b
                        **{f'{b}PSFFlux': [1.0] * 3 for b in 'gri'}, **{f'{b}PSFFluxErr': [0.1] * 3 for b in 'gri'}})
    assert ft.ps1_neighbourhood(np.array([10.0]), np.array([20.0]), ps1).r_ps1_nframes_local[0] == 11


A = 1 / 3600


def _ps1(rows):
    """PS1 rows from (ra offset in arcsec, detected bands)."""
    return pd.DataFrame({'ra': [10 + x * A for x, _ in rows], 'dec': 5.0, **{f'{b}_detected': [b in d for _, d in rows] for b in 'gri'}})


def _ztf(objects):
    """(band tables, objects) from one {band: ra offset in arcsec} per object; an object sits at the mean of its detections."""
    bands = {b: pd.DataFrame({'ra': [10 + o[b] * A for o in objects if b in o], 'dec': 5.0}) for b in 'gri'}
    count = {b: 0 for b in 'gri'}; rows = []
    for o in objects:
        row = {'ra': 10 + np.mean(list(o.values())) * A, 'dec': 5.0}
        for b in 'gri':
            row[f'{b}_idx'] = count[b] if b in o else -1
            count[b] += b in o
        rows.append(row)
    return bands, pd.DataFrame(rows)


def test_match_ps1_gives_a_kept_peak_first_claim_and_still_matches_a_lone_culled_one():
    # PS1 row 0 at the origin: a culled fragment 0.4" away, the kept peak 0.8" away; PS1 row 1 only has a culled
    # detection 0.5" away, which must still match in a later round
    bands, obj = _ztf([{'r': 0.4}, {'r': -0.8}, {'r': 36000.5}])
    ps1 = _ps1([(0.0, 'gri'), (36000.0, 'gri')])
    plain = ft.match_ps1(bands, obj, ps1)
    assert dict(zip(plain.ps1, plain.ztf_obj)) == {0: 0, 1: 2}                 # nearest: the fragment takes PS1 0
    two = ft.match_ps1(bands, obj, ps1, kept=np.array([False, True, False]))
    assert dict(zip(two.ps1, two.ztf_obj)) == {0: 1, 1: 2}                     # the kept peak first; the lone culled one too


def test_match_ps1_takes_each_band_from_the_ps1_row_that_detected_it():
    # one galaxy PS1 lists twice: g in row 0, r and i in row 1, 1.3" apart; ZTF has it once, in between
    bands, obj = _ztf([{'g': 0.0, 'r': 0.0, 'i': 0.0}])
    m = ft.match_ps1(bands, obj, _ps1([(-0.6, 'g'), (0.7, 'ri')])).iloc[0]
    assert (m.g_ps1, m.r_ps1, m.i_ps1, m.ps1) == (0, 1, 1, 1)                  # its PS1 row: the one matched in most bands


def test_match_ps1_does_not_let_a_fragment_block_or_inherit_bands():
    # the same split galaxy, with a ZTF g-only fragment sitting on PS1 row 1 (which holds r and i)
    bands, obj = _ztf([{'g': 0.0, 'r': 0.0, 'i': 0.0}, {'g': 0.7}])
    m = ft.match_ps1(bands, obj, _ps1([(-0.6, 'g'), (0.7, 'ri')])).set_index('ztf_obj')
    assert tuple(m.loc[0, ['g_ps1', 'r_ps1', 'i_ps1']]) == (0, 1, 1)           # the main object still gets r and i
    assert 1 not in m.index                                                    # the fragment has no g detection to match, and takes nothing


def test_match_ps1_leaves_a_band_empty_when_another_object_holds_its_detection():
    # two ZTF objects and one PS1 row detected in g, r, i: the nearer takes all three bands, the other (g, r) gets
    # no PS1 row, so it does not carry detections that belong to its neighbour
    bands, obj = _ztf([{'g': 0.1, 'r': 0.1, 'i': 0.1}, {'g': 1.0, 'r': 1.0}])
    m = ft.match_ps1(bands, obj, _ps1([(0.0, 'gri')])).set_index('ztf_obj')
    assert tuple(m.loc[0, ['g_ps1', 'r_ps1', 'i_ps1']]) == (0, 0, 0) and 1 not in m.index


def test_match_ps1_keeps_two_objects_paired_with_their_own_ps1_rows():
    bands, obj = _ztf([{'g': 0.0, 'r': 0.0}, {'i': 1.7}])
    m = ft.match_ps1(bands, obj, _ps1([(0.1, 'gr'), (1.6, 'i')])).set_index('ztf_obj')
    assert (m.loc[0, 'ps1'], m.loc[1, 'ps1']) == (0, 1) and (m.loc[0, 'g_ps1'], m.loc[1, 'i_ps1']) == (0, 1)
    assert m.loc[0, 'i_ps1'] == 0 and m.loc[1, 'g_ps1'] == 1                   # unmatched bands: each object's own row (forced there)


def test_match_ps1_falls_back_to_a_forced_only_row_and_merge_tables_drops_used_rows_from_the_ps1_only_objects():
    bands, obj = _ztf([{'g': 0.0, 'r': 0.0, 'i': 0.0}, {'r': 3600.0}])
    ps1 = _ps1([(-0.6, 'g'), (0.7, 'ri'), (3600.3, ''), (7200.0, 'gri')])       # row 2: no g, r, i detection; row 3: far from any ZTF object
    m = ft.match_ps1(bands, obj, ps1).set_index('ztf_obj')
    assert (m.loc[1, 'ps1'], tuple(m.loc[1, ['g_ps1', 'r_ps1', 'i_ps1']])) == (2, (2, 2, 2))
    used = set(m.ps1) | set(m[['g_ps1', 'r_ps1', 'i_ps1']].values.ravel())
    assert sorted(set(range(len(ps1))) - used) == [3]                          # only the far row is left to be a PS1-only object


def test_kept_objects_needs_two_bands_unless_the_object_has_only_one():
    obj = pd.DataFrame({'g_idx': [0, 1, 2, -1], 'r_idx': [0, 1, -1, -1], 'i_idx': [0, -1, -1, 0]})
    kept = {'g': np.array([True, True, True]), 'r': np.array([True, False]), 'i': np.array([False])}
    # object 0: kept in g and r of three; 1: in g of two; 2: in its only band; 3: culled in its only band
    assert zk.kept_objects(obj, kept).tolist() == [True, False, True, False]


def test_merge_bands_gives_the_kept_detection_the_band_slot_and_still_attaches_a_lone_culled_one():
    a = 1 / 3600
    g = pd.DataFrame({'ra': [10.0, 20.0], 'dec': [0.0, 0.0], 'snr': [10.0, 10.0]})
    i = pd.DataFrame({'ra': [10.0], 'dec': [0.0], 'snr': [10.0]})
    # r lists the first source twice: a culled row 0.3" from g and i, the kept peak 1.2" away; the second source's r is culled
    r = pd.DataFrame({'ra': [10.0 + 0.3 * a, 10.0 + 1.2 * a, 20.0], 'dec': [0.0, 0.0, 0.0], 'snr': [10.0, 10.0, 10.0]})
    kept = {'g': np.array([True, True]), 'r': np.array([False, True, False]), 'i': np.array([True])}
    o = zo.merge_bands({'g': g, 'r': r, 'i': i}, kept=kept)
    first = o[(o.g_idx == 0)].iloc[0]
    assert (first.r_idx, first.i_idx) == (1, 0)                              # the kept r peak, not the nearer culled one
    assert o[o.g_idx == 1].r_idx.iloc[0] == 2                                # a culled row fills an empty band
    lone = o[o.r_idx == 0].iloc[0]
    assert (lone.g_idx, lone.i_idx) == (-1, -1) and len(o) == 3
    plain = zo.merge_bands({'g': g, 'r': r, 'i': i})                         # without `kept`: the nearer r row
    assert plain[plain.g_idx == 0].r_idx.iloc[0] == 0


def test_kron_pass_seeds_a_ps1_matched_object_in_the_bands_ztf_did_not_detect_it_in(monkeypatch):
    # object 0: detected in g only (S/N 10), matched to PS1; 1: in g only, unmatched; 2: in every band, matched;
    # 3: in g only but at S/N 3, matched -- no confident ZTF detection, so no seeds
    obj = pd.DataFrame({'ra': [1.0, 2.0, 3.0, 4.0], 'dec': 0.0, 'g_idx': [0, 1, 2, 3], 'r_idx': [-1, -1, 0, -1], 'i_idx': [-1, -1, 0, -1],
                        **{f'{b}_{c}': 1 for b in 'gri' for c in ('ccd', 'qid')}})
    snr = {'g': [10.0, 10.0, 10.0, 3.0], 'r': [10.0], 'i': [10.0]}
    bands = {b: pd.DataFrame({'ra': obj.ra.values[obj[f'{b}_idx'] >= 0], 'snr': snr[b], 'ccd': 1, 'qid': 1}) for b in 'gri'}
    images = [(b, 1, 1) for b in 'gri']
    monkeypatch.setattr(zk, '_image_rows', lambda field, bands_, data_dir: (images, {im: np.arange(len(bands[im[0]])) for im in images}))
    seen = {}
    def fake_job(args):                                            # every catalog row Kron 20, every extra position 21
        field, ccd, qid, b, data_dir, seeds, xra, xdec, stars, overwrite = args
        seen[b] = list(xra)
        row = lambda m, n: pd.DataFrame({**{c: np.full(n, m) for c in [*zo.KRON_COLS.values(), *zo.KRON_EXTRA]}, 'zkron_culled': np.zeros(n, bool)})
        return row(20.0, len(seeds)), row(21.0, len(xra))
    monkeypatch.setattr(zk, '_kron_job', fake_job)
    out, seeded = zk.kron_pass(860, bands, obj, pd.DataFrame({'ztf_obj': [0, 2, 3]}), stars=None,
                               kept={b: np.ones(len(bands[b]), bool) for b in 'gri'}, kept_images=[np.ones(len(bands[b]), bool) for b, _, _ in images])
    assert seen == {'g': [], 'r': [1.0], 'i': [1.0]}               # only the matched object with a confident detection, only where it has none
    assert list(seeded['r'].index) == [0] and seeded['r'].zkron.tolist() == [21.0] and len(seeded['g']) == 0
    assert out['r'].zkron.tolist() == [20.0]                       # the detections keep their own Kron
