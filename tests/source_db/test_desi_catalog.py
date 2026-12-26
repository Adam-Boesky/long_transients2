"""DESI matching (`Source_Analysis.catalogs.desi`): every science spectrum within the radius, one of them described."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from Source_Analysis.catalogs import desi
from Source_Analysis.catalogs._base import LocalCatalog

BIG = 39627983530492466            # above 2**53, as most TARGETIDs are


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    # At ra 10: one target's primary and non-primary spectra and a second target 1" away; a sky fibre on top.
    # At ra 50: a lone non-primary spectrum.
    rows = pd.DataFrame({
        'ra': [10.0, 10.0, 10.0 + 1 / 3600, 10.0, 50.0], 'dec': 0.0,
        'desi_targetid': [BIG, BIG, 7, 99, 8],
        'desi_spectype': ['GALAXY', 'QSO', 'GALAXY', 'GALAXY', 'STAR'],
        'desi_z': [0.10, 0.50, 0.30, 9.0, 0.0],
        'desi_zwarn': [4, 4, 0, 0, 0],
        'desi_zcat_primary': [False, True, True, True, False],
        'desi_objtype': ['TGT', 'TGT', 'TGT', 'SKY', 'TGT'],
    })
    rows.to_parquet(tmp_path / 'desi.parquet')
    monkeypatch.setattr(desi, '_CATALOG', LocalCatalog(tmp_path / 'desi.parquet', 'desi', desi._CATALOG.row_filter))


def test_every_science_spectrum_is_reported_and_the_primary_one_described(catalog):
    got = desi.cone_search_many([10.0, 50.0, 80.0, np.nan], [0.0, 0.0, 0.0, 0.0], radius_arcsec=1.5)
    assert got.desi_matched.tolist() == [True, True, False, False]
    assert got.desi_n_spectra.tolist() == [3, 1, 0, 0]                                 # the sky fibre is not one
    assert json.loads(got.desi_targetids[0]) == [str(BIG), '7'] and got.desi_targetids[2] is None
    assert json.loads(got.desi_spectypes[0]) == ['GALAXY', 'QSO']
    assert json.loads(got.desi_spectype_z[0]) == {'GALAXY': 0.2, 'QSO': 0.5}
    # QSO rests on a warned spectrum alone; GALAXY has a clean one beside its warned one.
    assert json.loads(got.desi_spectypes_flagged[0]) == ['QSO'] and json.loads(got.desi_spectypes_flagged[1]) == []
    # The primary spectrum at 0", not the non-primary one beside it; with no primary, the nearest.
    assert (got.desi_targetid[0], got.desi_spectype[0], got.desi_sep_arcsec[0]) == (BIG, 'QSO', 0.0)
    assert got.desi_spectype[1] == 'STAR' and pd.isna(got.desi_targetid[2]) and pd.isna(got.desi_z[3])


def test_spectra_within_many_lists_each_spectrum(catalog):
    got = desi.spectra_within_many([10.0, 80.0], [0.0, 0.0], radius_arcsec=1.5)
    assert got.input_index.tolist() == [0, 0, 0] and sorted(got.desi_targetid) == [7, BIG, BIG]
    assert len(desi.cone_search_many([], [], 1.5)) == 0
