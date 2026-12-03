"""The AGN-DB detail tier: decoding the stored row, and the endpoint that serves it."""
from __future__ import annotations

import gzip
import json
import math

import numpy as np

from Source_Analysis.catalogs import agn
from tests.conftest import AGN_DB_FIELDS, AGN_DB_ID, UUIDS


def test_decode_turns_the_csv_text_back_into_values():
    assert agn.decode('["type2", "generic_agn"]') == ['type2', 'generic_agn']
    assert agn.decode('[0.186, null]') == [0.186, None]
    assert agn.decode('(8, 17, 32)') == [8, 17, 32]                              # the origin column is a Python tuple
    assert agn.decode('(8,)') == [8]
    assert agn.decode('20.66') == 20.66                                          # numbers stored as text
    assert agn.decode('secure') == 'secure' and agn.decode('none') == 'none'     # plain text stays
    assert agn.decode(np.float64(1.5)) == 1.5 and agn.decode(True) is True


def test_decode_drops_missing_values():
    assert agn.decode(None) is None and agn.decode(math.nan) is None


def test_catalog_names_cover_every_id_agn_db_uses():
    assert sorted(int(i) for i in agn.CATALOG_ID_TO_NAME) == list(range(118))


def test_endpoint_serves_the_stored_row_gzipped(client):
    r = client.get(f'/api/sources/{UUIDS[0]}/agn_db', headers={'Accept-Encoding': 'gzip'})
    assert r.status_code == 200
    doc = r.json()                                                               # httpx inflates it
    assert doc == {'source_uuid': UUIDS[0], 'agn_db_id': AGN_DB_ID, 'fields': AGN_DB_FIELDS}


def test_endpoint_decompresses_when_the_client_cannot_gzip(client):
    r = client.get(f'/api/sources/{UUIDS[0]}/agn_db', headers={'Accept-Encoding': 'identity'})
    assert r.status_code == 200 and json.loads(r.content)['agn_db_id'] == AGN_DB_ID


def test_endpoint_404s_without_an_agn_db_match(client):
    assert client.get(f'/api/sources/{UUIDS[1]}/agn_db').status_code == 404
    assert client.get('/api/sources/not-a-uuid/agn_db').status_code == 404
