import numpy as np
import pandas as pd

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


def test_vari_agn_build_takes_positions_and_g_from_the_mirror_and_prefixes_the_rest(tmp_path):
    from Downloading import gaia_vari_agn
    (tmp_path / 'vari' / 'region=1').mkdir(parents=True); (tmp_path / 'mirror' / 'dataset' / 'region=1').mkdir(parents=True)
    pd.DataFrame({'source_id': [1, 2, 3], **{c: [0.1, 0.2, 0.3] for c in gaia_vari_agn.VARIABILITY}}).to_parquet(tmp_path / 'vari' / 'region=1' / 'a.parquet')
    pd.DataFrame({'source_id': [2, 3, 4], 'ra': [10.0, 11.0, 12.0], 'dec': [5.0, 6.0, 7.0], 'phot_g_mean_mag': [19.0, 20.0, 21.0],
                  'pm': 0.0}).to_parquet(tmp_path / 'mirror' / 'dataset' / 'region=1' / 'b.parquet')
    slim = gaia_vari_agn.build(str(tmp_path / 'vari'), str(tmp_path / 'mirror'), str(tmp_path / 'slim.parquet'))
    assert slim.gaia_vari_agn_source_id.tolist() == [2, 3]                    # 1 is outside the mirror, 4 is no variable AGN
    assert slim.ra.tolist() == [10.0, 11.0] and slim.gaia_vari_agn_g.tolist() == [19.0, 20.0]
    assert set(slim.columns) == {'ra', 'dec', 'gaia_vari_agn_source_id', 'gaia_vari_agn_g', *(f'gaia_vari_agn_{c}' for c in gaia_vari_agn.VARIABILITY)}
