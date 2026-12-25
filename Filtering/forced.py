"""Forced ZTF photometry of the in_pstarr candidates: which bands are fit (`forced_targets`) and how a fit enters the
table (`apply_forced`). The step itself is `Filtering.filter_field.rejudge_forced`.
"""
from typing import Dict

import numpy as np
import pandas as pd

from Extracting.ps1_stack import BANDS
from Filtering.filters import floor_err, floor_snr, ztf_detected


def forced_targets(src: pd.DataFrame, rows: np.ndarray) -> Dict[str, np.ndarray]:
    """Per band, the `rows` where a forced ZTF fit can test the limit: PS1 compared against the ZTF limit and ZTF
    measured nothing. A point source is then judged on the forced magnitude; an extended object's forced detection
    only drops the band (ZTF has a source there but no Kron). An image without an ePSF has none."""
    return {b: rows & (src[f'{b}_cat'].values == 2) & ~ztf_detected(src, b) & src[f'{b}_ztf_image_built'].values for b in BANDS}


def apply_forced(src: pd.DataFrame, phot: pd.DataFrame) -> pd.DataFrame:
    """Writes each forced fit (`Extracting.psf.forced_ztf`) into the ZTF side of its (row, band) as an ordinary ZTF
    measurement: `{b}_ztf_psf`, error and S/N (with the ERR_FLOOR_MAG floor), flags 0, `{b}_ztf_forced` True. A flux
    <= 0 has no magnitude, so the band is L and the limit stands in."""
    src = src.copy()
    for b in BANDS:
        src[f'{b}_ztf_forced'] = False
        p = phot[(phot.band == b) & np.isfinite(phot.snr)]
        i = src.index.get_indexer(p.index)
        for col, v in ((f'{b}_ztf_psf', p.mag.values), (f'{b}_ztf_psf_err', floor_err(p.mag_err.values)), (f'{b}_ztf_snr', floor_snr(p.snr.values)),
                       (f'{b}_ztf_flags', 0), (f'{b}_ztf_chi', np.nan), (f'{b}_ztf_sharp', np.nan), (f'{b}_ztf_forced', True)):
            src.iloc[i, src.columns.get_loc(col)] = v
    return src


FORCED_COLS = ('flux', 'flux_err', 'snr', 'chi', 'nearest_arcsec', 'corr')     # of `forced_ztf`, stored as `{b}_ztf_forced_<name>`; the magnitude goes in `{b}_ztf_psf` (`apply_forced`)
