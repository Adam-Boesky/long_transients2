"""The SIMBAD detail tier: fetching full records over TAP (stubbed), caching them, and the endpoint that serves them."""
from __future__ import annotations

import json

from Source_Analysis.catalogs import simbad
from tests.conftest import SIMBAD_MAIN_ID, SIMBAD_RECORD, UUIDS


def test_adql_lists_quote_strings_and_leave_integers():
    assert simbad._adql_list(["NAME O'Neil", 'PG 1218+304']) == "'NAME O''Neil', 'PG 1218+304'"
    assert simbad._adql_list([1906457, 2]) == '1906457, 2'


def test_bibcodes_come_from_adopted_values_measurements_and_type_origins():
    rec = {'basic': {'oid': 1, 'rvz_bibcode': 'A', 'coo_bibcode': None}, 'velocities': [{'bibcode': 'B'}],
           'otypes': [{'origin': 'from id X ; bibcode=C'}, {'origin': 'from id Gaia DR2 1'}],
           **{k: [] for k in ('identifiers', 'fluxes', 'sptypes', 'proper_motions', 'parallaxes')}}
    assert simbad._bibcodes(rec) == {'A', 'B', 'C'} and simbad._bibcodes({'not_found': True}) == set()


def test_records_fetch_only_what_the_cache_lacks(tmp_path, monkeypatch):
    calls = []
    def fake_fetch(ids):
        calls.append(list(ids))
        return {i: {'basic': {'main_id': i}} for i in ids}
    monkeypatch.setattr(simbad, 'RECORDS_CACHE', tmp_path / 'cache.parquet')
    monkeypatch.setattr(simbad, '_fetch_records', fake_fetch)
    first = simbad.records(['B', 'A', None, 'A'])
    assert calls == [['A', 'B']] and set(first) == {'A', 'B'} and first['A']['fetched_utc'].endswith('Z')
    second = simbad.records(['A', 'C'])
    assert calls[-1] == ['C'] and set(second) == {'A', 'C'} and second['A'] == first['A']
    simbad.records(['A'], refresh=True)
    assert calls[-1] == ['A']


def test_endpoint_serves_the_stored_record_gzipped(client):
    r = client.get(f'/api/sources/{UUIDS[1]}/simbad', headers={'Accept-Encoding': 'gzip'})
    assert r.status_code == 200
    doc = r.json()
    assert doc['source_uuid'] == UUIDS[1] and doc['main_id'] == SIMBAD_MAIN_ID
    assert doc['record'].pop('fetched_utc').endswith('Z') and doc['record'] == SIMBAD_RECORD


def test_endpoint_decompresses_when_the_client_cannot_gzip(client):
    r = client.get(f'/api/sources/{UUIDS[1]}/simbad', headers={'Accept-Encoding': 'identity'})
    assert r.status_code == 200 and json.loads(r.content)['main_id'] == SIMBAD_MAIN_ID


def test_endpoint_404s_without_a_simbad_match(client):
    assert client.get(f'/api/sources/{UUIDS[0]}/simbad').status_code == 404
