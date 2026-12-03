"""Gaia DR4 variable AGNs (Carnerero et al. 2026, arXiv:2612.02681): is this a known variable AGN by Gaia's light curve?

The GLEAN2 sample: 1,966,371 sources selected by their G-band variability over 66 months (2014-2020), then cut on
variability, environment and astrometry. About 90% pure by the authors' estimate. A match is a classification, not a
spectroscopic confirmation. Absence says little for a source in a bright host: the selection's RUWE < 1.3,
environment and proper-motion cuts remove many of those.

The slim table carries positions and G from our Gaia DR4 mirror (`Downloading.gaia_vari_agn` builds it), so it
covers the footprint only. Matching is the shared 1.5" cone; Gaia positions are good to milliarcseconds.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from Source_Analysis.catalogs._base import LocalCatalog

CATALOG_PARQUET = Path(__file__).resolve().parents[2] / 'Data' / 'catalogs' / 'gaia_vari_agn_slim.parquet'
_CATALOG = LocalCatalog(CATALOG_PARQUET, prefix='gaia_vari_agn')


def load_catalog() -> pd.DataFrame:
    """The slim table, cached. Read-only -- see `_base`."""
    return _CATALOG.frame()


def cone_search_many(ra: Sequence[float], dec: Sequence[float], radius_arcsec: float,
                     columns: Optional[list[str]] = None) -> pd.DataFrame:
    """Nearest variable AGN within `radius_arcsec` of each input position."""
    return _CATALOG.match_nearest(ra, dec, radius_arcsec, columns=columns)


def cone_search(ra: float, dec: float, radius_arcsec: float) -> pd.DataFrame:
    """All variable AGNs within `radius_arcsec` of one position, nearest first."""
    return _CATALOG.within(ra, dec, radius_arcsec)
