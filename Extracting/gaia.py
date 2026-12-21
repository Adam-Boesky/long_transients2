"""The field's Gaia DR4 table, read by the build (the bright stars' masks, `bright_stars`) and by the filter (astrometry
match): the table (`gaia_field`), the box it covers (`field_box`) and positions at an epoch (`gaia_positions`).
"""
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .utils import get_data_path

GAIA_PAD_DEG = 0.4              # the Gaia table reaches this far past the images, for the brightest stars' masks
GAIA_OBS_EPOCH = 2021.0         # epoch of ZTF positions: Gaia is moved here to match a ZTF object or mask a ZTF image


def gaia_path(field_id: int, data_dir: Optional[str] = None) -> str:
    """The field's Gaia DR4 table: `gaia_cache/<field>_gaia_dr4.parquet`."""
    return os.path.join(data_dir or get_data_path(), 'gaia_cache', f'{int(field_id):06d}_gaia_dr4.parquet')


def gaia_field(field_id: int, data_dir: Optional[str] = None, box: Optional[Tuple[float, float, float, float]] = None) -> pd.DataFrame:
    """The field's Gaia DR4 table (`gaia_path`), read by the astrometry match and the bright-star mask. If missing, it
    is cut from the DR4 mirror over `box` = (ra0, ra1, dec0, dec1) and saved; the mirror lives on Cannon
    (`tools/prefetch_gaia.py`)."""
    path = gaia_path(field_id, data_dir)
    if not os.path.exists(path):
        from Downloading import gaia as mirror
        mirror_dir = os.path.join(data_dir or get_data_path(), 'gaia_dr4')
        if box is None or not os.path.isdir(mirror_dir):
            raise FileNotFoundError(f'no Gaia DR4 table for field {field_id}: {path} (cut it where the mirror is with '
                                    f'tools/prefetch_gaia.py, then copy it here)')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tab = mirror.read_box(*box, out=mirror_dir)
        tab.to_parquet(path + '.part'); os.replace(path + '.part', path)
    return pd.read_parquet(path)


def gaia_positions(gaia: pd.DataFrame, epoch) -> Tuple[np.ndarray, np.ndarray]:
    """(ra, dec) of the Gaia sources at `epoch` (Julian year: one for all, or one per source), moved from `ref_epoch` by
    their proper motions; a source without one, or a table without astrometry, stays where it is."""
    if not {'pmra', 'pmdec', 'ref_epoch'} <= set(gaia.columns):
        return gaia.ra.values, gaia.dec.values
    dt = epoch - gaia.ref_epoch.values.astype(float)
    return (gaia.ra.values + np.nan_to_num(gaia.pmra.values.astype(float) * dt) / 3.6e6 / np.cos(np.radians(gaia.dec.values)),
            gaia.dec.values + np.nan_to_num(gaia.pmdec.values.astype(float) * dt) / 3.6e6)


def field_box(src: pd.DataFrame, pad_deg: float = GAIA_PAD_DEG) -> Tuple[float, float, float, float]:
    """(ra0, ra1, dec0, dec1) around the objects, padded by GAIA_PAD_DEG for the brightest stars' masks; a
    field across RA = 0 gives ra0 < 0."""
    ra, dec = src.ra.values, src.dec.values
    if ra.max() - ra.min() > 180:                           # across RA = 0: shift the western half below zero
        ra = np.where(ra > 180, ra - 360, ra)
    return float(ra.min() - pad_deg), float(ra.max() + pad_deg), float(dec.min() - pad_deg), float(dec.max() + pad_deg)
