"""The field's Gaia DR4 table and its bright stars, read by the build (the stars' Kron basins) and by the filter
(astrometry match, star masks): the table (`gaia_field`), positions at an epoch (`gaia_positions`), and the stars
brighter than BRIGHT_STAR_G_MAX with their mask radius and spike lengths.
"""
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .utils import get_data_path

GAIA_PAD_DEG = 0.4              # the Gaia table reaches this far past the images, for the brightest stars' masks
GAIA_OBS_EPOCH = 2021.0         # epoch of ZTF positions: Gaia is moved here to match a ZTF object or mask a ZTF image
# bright-star masks
BRIGHT_STAR_G_MAX = 13.5        # Gaia stars brighter than this are masked (ZTF saturates at ~12.5-13.2 mag)
STAR_R16, STAR_R_GROWTH = 850.0 * 1.4 ** -16, 1.5   # mask radius (arcsec) = STAR_R16 * STAR_R_GROWTH ** (16 - G): 3.90 at G = 16
SPIKE_L16, SPIKE_GROWTH = 12.5, 1.41   # spike length (arcsec) = SPIKE_L16 * SPIKE_GROWTH ** (16 - G)
BLEED_L16, BLEED_GROWTH = 5.6, 1.9   # the same for the bleed trail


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


def bright_stars(field_id: int, data_dir: Optional[str] = None, box: Optional[Tuple[float, float, float, float]] = None,
                 gaia: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Gaia stars with G < BRIGHT_STAR_G_MAX over the field (`ra`, `dec`, `phot_g_mean_mag`), moved to GAIA_OBS_EPOCH by
    their proper motions, where the ZTF images saw them."""
    gaia = gaia_field(field_id, data_dir, box) if gaia is None else gaia
    stars = gaia[gaia.phot_g_mean_mag < BRIGHT_STAR_G_MAX].reset_index(drop=True)
    ra, dec = gaia_positions(stars, GAIA_OBS_EPOCH)
    return pd.DataFrame({'ra': ra, 'dec': dec, 'phot_g_mean_mag': stars.phot_g_mean_mag.values})


def bright_star_radius(g: np.ndarray) -> np.ndarray:
    """Mask radius (arcsec) around a star of Gaia G magnitude `g`: STAR_R16 * STAR_R_GROWTH ** (16 - G), i.e. 3.90 at
    G = 16, 8.7 at 14, 44 at 10."""
    return STAR_R16 * STAR_R_GROWTH ** (16.0 - np.asarray(g, float))


def bright_star_table(field: int, ref: pd.DataFrame, data_dir: Optional[str] = None) -> pd.DataFrame:
    """The field's bright stars (`bright_stars`) with their mask radii: the seeds of the stars' basins (`kron.segment`)."""
    gaia = gaia_field(field, data_dir, box=field_box(ref))
    stars = bright_stars(field, data_dir, gaia=gaia)
    return stars.assign(radius_arcsec=bright_star_radius(stars.phot_g_mean_mag.values))


def spike_length(mag: np.ndarray, bleed: bool = False) -> np.ndarray:
    """Length in arcsec of a bright star's diffraction-spike strips, or of its bleed trail: L16 x growth^(16 - G).
    Measured on field 860's r reference images as where an arm drops below the Kron segmentation threshold, with L16
    raised to cover ~95% of stars (~90% for the trail); Notebooks/star_mask_860, section 4."""
    L16, growth = (BLEED_L16, BLEED_GROWTH) if bleed else (SPIKE_L16, SPIKE_GROWTH)
    return L16 * growth ** (16.0 - np.asarray(mag, float))
