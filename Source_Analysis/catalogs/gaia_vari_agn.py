"""Gaia DR4 variable AGNs (Carnerero et al. 2026, arXiv:2612.02681): is this a known variable AGN by Gaia's light curve?

The GLEAN2 sample: 1,966,371 sources selected by their G-band variability over 66 months (2014-2020), then cut on
variability, environment and astrometry. About 90% pure by the authors' estimate. A match is a classification, not a
spectroscopic confirmation. Absence says little for a source in a bright host: the selection's RUWE < 1.3,
environment and proper-motion cuts remove many of those.

Matched by identity, not position: an object is this catalogue's source when the filter's Gaia DR4 match
(`gaia_source_id`, `filter_field.annotate_gaia`) is one of its source_ids. `Downloading.gaia_vari_agn` builds the table.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

CATALOG_PARQUET = Path(__file__).resolve().parents[2] / 'Data' / 'catalogs' / 'gaia_vari_agn_slim.parquet'
PREFIX = 'gaia_vari_agn'
KEY = 'gaia_source_id'          # the column of the table being enriched that this catalogue is joined on


@lru_cache(maxsize=1)
def load_catalog() -> pd.DataFrame:
    """The slim table, indexed by source_id. Read-only."""
    return pd.read_parquet(CATALOG_PARQUET).set_index(f'{PREFIX}_source_id', drop=False)


def match_ids(source_ids: Sequence) -> pd.DataFrame:
    """One row per input Gaia DR4 source_id, in input order: `gaia_vari_agn_matched` and the catalogue's columns
    (null without a match; a missing id never matches). The id stays an exact integer (through a float it would round
    to a neighbouring source's)."""
    ids = pd.array(list(source_ids), dtype='Int64')
    cat = load_catalog()
    pos = cat.index.get_indexer(ids.fillna(-1).to_numpy(np.int64))
    found = (pos >= 0) & ~np.asarray(ids.isna(), bool)
    rows = np.where(found, pos, 0)
    out = {f'{PREFIX}_matched': found}
    for col in cat.columns:
        if col == f'{PREFIX}_source_id':
            out[col] = pd.array(np.where(found, ids.fillna(0).to_numpy(np.int64), 0), dtype='Int64')
            out[col][~found] = pd.NA
        else:
            out[col] = pd.Series(cat[col].to_numpy()[rows]).where(found).to_numpy() if len(cat) else np.full(len(ids), np.nan)
    return pd.DataFrame(out)
