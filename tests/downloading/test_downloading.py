import numpy as np
import pandas as pd
import pytest

from Downloading import footprint, gaia


def test_healpix_nested_matches_the_pixels_gaia_encodes_in_its_source_ids():
    # (ra, dec, source_id >> 35) of DR4 sources: the level-12 nested pixel Gaia assigns each
    sources = [(46.444965, 4.391208, 101586), (41.849501, 5.949452, 189687), (6.811392, 62.28813, 12530061),
               (294.090448, 18.394745, 53117187), (276.857655, -8.678716, 120962752), (200.96148, -64.550459, 170689198),
               (318.379043, -65.859007, 186299549)]
    ra, dec, pixel = (np.array(column) for column in zip(*sources))
    assert gaia.healpix_nested(12, ra, dec).tolist() == pixel.tolist()


def test_region_codes_are_the_base_cell_then_one_base_4_digit_per_level():
    assert gaia.region_codes(2, np.array([0, 11 * 16 + 3 * 4 + 2])) == ['000', 'B32']
    assert gaia.region_codes(3, np.array([1 * 64 + 3 * 16 + 3 * 4 + 1])) == ['1331']


def test_needed_files_takes_the_cell_of_each_image_at_whatever_depth_esa_tiled_it():
    quadrants = pd.DataFrame({'field': [860], 'ccdid': [1], 'qid': [1], 'ra': [154.0], 'dec': [76.0]})
    files = pd.DataFrame({'path': ['a', 'b', 'c'], 'source_bytes': 1, 'region': ['1331', '13', '000']})
    assert gaia.needed_files(quadrants, files).region.tolist() == ['1331', '13']     # the image's own cell and its parent; not a far one


def test_select_keeps_every_image_of_the_chosen_fields_in_download_order():
    listing = pd.DataFrame({'field': [2, 1, 1, 3], 'ccdid': [1, 2, 1, 1], 'qid': 1, 'filtercode': ['zg', 'zr', 'zg', 'zg'],
                            'nframes': 20, 'maglimit': 22.123, 'ra': 10.123456789, 'dec': 5.0})
    chosen = footprint.select(listing, fields=[1, 2])
    assert chosen[['field', 'ccdid']].values.tolist() == [[1, 1], [1, 2], [2, 1]] and list(chosen.columns) == footprint.COLUMNS
    assert chosen.ra.iloc[0] == 10.12346 and chosen.maglimit.iloc[0] == 22.12


def test_the_footprint_on_disk_has_g_and_r_for_every_field():
    quadrants = footprint.load()
    bands = quadrants.groupby('field').band.agg(set)
    assert all({'g', 'r'} <= b for b in bands) and len(quadrants) == len(quadrants.drop_duplicates(['field', 'ccdid', 'qid', 'band']))


def test_vari_agn_build_keeps_every_source_keyed_by_id_and_prefixed(tmp_path):
    from Downloading import gaia_vari_agn
    (tmp_path / 'vari' / 'region=1').mkdir(parents=True)
    pd.DataFrame({'source_id': [1, 2**62 + 3], **{c: [0.1, 0.2] for c in gaia_vari_agn.VARIABILITY}}).to_parquet(tmp_path / 'vari' / 'region=1' / 'a.parquet')
    slim = gaia_vari_agn.build(str(tmp_path / 'vari'), str(tmp_path / 'slim.parquet'))
    assert slim.gaia_vari_agn_source_id.tolist() == [1, 2**62 + 3]
    assert set(slim.columns) == {'gaia_vari_agn_source_id', *(f'gaia_vari_agn_{c}' for c in gaia_vari_agn.VARIABILITY)}


def test_vari_agn_matches_by_gaia_source_id_in_input_order(tmp_path, monkeypatch):
    from Source_Analysis.catalogs import gaia_vari_agn as cat
    path = tmp_path / 'slim.parquet'
    pd.DataFrame({'gaia_vari_agn_source_id': [5, 2**62 + 3], 'gaia_vari_agn_qso_variability': [0.5, 0.9]}).to_parquet(path)
    monkeypatch.setattr(cat, 'CATALOG_PARQUET', path); cat.load_catalog.cache_clear()
    out = cat.match_ids([2**62 + 3, None, 7, 5])
    cat.load_catalog.cache_clear()
    assert out.gaia_vari_agn_matched.tolist() == [True, False, False, True]
    assert out.gaia_vari_agn_source_id[0] == 2**62 + 3 and out.gaia_vari_agn_qso_variability.tolist()[3] == 0.5
    assert out.gaia_vari_agn_source_id.isna().tolist() == [False, True, True, False]


def test_enrichment_joins_a_keyed_catalog_on_the_table_column_and_warns_without_it(tmp_path, monkeypatch, capsys):
    from astropy.table import MaskedColumn, Table
    from Source_Analysis import enrich_combined_tabs as enrich
    from Source_Analysis.catalogs import gaia_vari_agn as cat
    path = tmp_path / 'slim.parquet'
    pd.DataFrame({'gaia_vari_agn_source_id': [11], 'gaia_vari_agn_qso_variability': [0.5]}).to_parquet(path)
    monkeypatch.setattr(cat, 'CATALOG_PARQUET', path); cat.load_catalog.cache_clear()
    t = Table({'ra': [1.0, 2.0], 'dec': [1.0, 2.0], 'gaia_source_id': MaskedColumn([11, 11], mask=[False, True], dtype=np.int64)})
    out = enrich.crossmatch_columns(t['ra'], t['dec'], catalogs=['gaia_vari_agn'], table=t)
    assert out.gaia_vari_agn_matched.tolist() == [True, False]                          # a masked id never matches
    out = enrich.crossmatch_columns(t['ra'], t['dec'], catalogs=['gaia_vari_agn'], table=Table({'ra': [1.0], 'dec': [1.0]}))
    cat.load_catalog.cache_clear()
    assert out.gaia_vari_agn_matched.tolist() == [False] and 'WARNING: no gaia_source_id' in capsys.readouterr().out


def test_a_catalogues_unprefixed_columns_get_its_prefix_and_never_clobber_the_table(tmp_path, monkeypatch):
    from astropy.table import Table
    from Source_Analysis import enrich_combined_tabs as enrich
    from Source_Analysis.catalogs import gaia_vari_agn as cat
    path = tmp_path / 'slim.parquet'
    pd.DataFrame({'gaia_vari_agn_source_id': [11], 'ra': [99.0], 'dec': [-9.0]}).to_parquet(path)   # an older table with bare positions
    monkeypatch.setattr(cat, 'CATALOG_PARQUET', path); cat.load_catalog.cache_clear()
    t = Table({'ra': [1.0], 'dec': [2.0], 'gaia_source_id': np.array([11])})
    out = enrich.crossmatch_columns(t['ra'], t['dec'], catalogs=['gaia_vari_agn'], table=t)
    cat.load_catalog.cache_clear()
    assert 'ra' not in out.columns and 'dec' not in out.columns
    assert out.gaia_vari_agn_ra.tolist() == [99.0] and out.gaia_vari_agn_dec.tolist() == [-9.0]


def _gaia_rows():
    nan = np.float32(np.nan)
    return pd.DataFrame({'source_id': [1, 2, 3], 'astrometric_params': [95, 2015, 3],
                         'parallax': np.array([1.0, nan, nan], 'float32'), 'parallax_error': np.array([0.1, nan, nan], 'float32'),
                         'parallax_over_error': np.array([10.0, nan, nan], 'float32'), 'pm': np.array([5.0, nan, nan], 'float32'),
                         'pmra': [3.0, np.nan, np.nan], 'pmdec': [4.0, np.nan, np.nan],
                         'pmra_error': np.array([0.1, nan, nan], 'float32'), 'pmdec_error': np.array([0.1, nan, nan], 'float32')})


def _nss_patch(ids):
    return pd.DataFrame({'source_id': ids, 'parallax': 8.0, 'parallax_error': 0.5, 'pmra': 30.0, 'pmra_error': 0.2, 'pmdec': -40.0, 'pmdec_error': 0.3})


def test_the_nss_patch_fills_only_the_sources_gaia_source_left_empty():
    out = gaia.fill_nss(_gaia_rows(), _nss_patch([1, 2]))
    assert out.pmra.tolist()[:2] == [3.0, 30.0] and out.pm[1] == 50.0 and out.parallax_over_error[1] == 16.0
    assert np.isnan(out.pmra[2]) and out.pm.dtype == 'float32'                 # a position-only source stays empty


def test_a_full_solution_still_without_a_proper_motion_raises():
    with pytest.raises(ValueError, match='1 Gaia sources'):
        gaia.fill_nss(_gaia_rows(), _nss_patch([7]))
