"""The bright stars' masks on the ZTF images: Gaia stars brighter than BRIGHT_STAR_G_MAX (`bright_stars`), each with a
circle (`bright_star_radius`) and eight spike strips along the detector columns (`spike_length`). The build seeds a
Kron basin at each (`bright_star_table`) and stores per object whether it lies in a mask (`annotate_bright_stars`);
the ePSF stars and the filter read that back (`bright_star_masked`).
"""
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .gaia import GAIA_OBS_EPOCH, field_box, gaia_field, gaia_positions
from .utils import chord, sky_xyz
from .ztf_objects import ztf_columns

BRIGHT_STAR_G_MAX = 13.5        # Gaia stars brighter than this are masked (ZTF saturates at ~12.5-13.2 mag)
STAR_R16, STAR_R_GROWTH = 850.0 * 1.4 ** -16, 1.5   # mask radius (arcsec) = STAR_R16 * STAR_R_GROWTH ** (16 - G): 3.90 at G = 16
SPIKE_L16, SPIKE_GROWTH = 12.5, 1.41   # spike length (arcsec) = SPIKE_L16 * SPIKE_GROWTH ** (16 - G)
BLEED_L16, BLEED_GROWTH = 5.6, 1.9   # the same for the bleed trail
SELF_ARCSEC = 1.0               # a mask star this close to an object is the object itself
SPIKE_PA = (0.0, 30.0, 90.0, 150.0, 180.0, 210.0, 270.0, 330.0)   # diffraction-spike angles from the detector columns (deg, through E)
SPIKE_WIDTH_ARCSEC = 4.0        # full width of a spike strip


# ----------------------------------------------------------------------------------------------- the stars

def bright_stars(field_id: int, data_dir: Optional[str] = None, box: Optional[Tuple[float, float, float, float]] = None,
                 gaia: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Gaia stars with G < BRIGHT_STAR_G_MAX over the field (`ra`, `dec`, `phot_g_mean_mag`), moved to GAIA_OBS_EPOCH by
    their proper motions, where the ZTF images saw them."""
    gaia = gaia_field(field_id, data_dir, box) if gaia is None else gaia
    stars = gaia[gaia.phot_g_mean_mag < BRIGHT_STAR_G_MAX].reset_index(drop=True)
    ra, dec = gaia_positions(stars, GAIA_OBS_EPOCH)
    return pd.DataFrame({'ra': ra, 'dec': dec, 'phot_g_mean_mag': stars.phot_g_mean_mag.values})


def bright_star_table(field: int, ref: pd.DataFrame, data_dir: Optional[str] = None) -> pd.DataFrame:
    """The field's bright stars (`bright_stars`) with their mask radii (the seeds of the stars' basins, `kron.segment`)
    and the detector columns' orientation at each (`column_pa`, `bleed_arm`: `ztf_columns`), for their spike strips."""
    gaia = gaia_field(field, data_dir, box=field_box(ref))
    stars = bright_stars(field, data_dir, gaia=gaia)
    column_pa, bleed_arm = ztf_columns(field, stars.ra.values, stars.dec.values, data_dir)
    return stars.assign(radius_arcsec=bright_star_radius(stars.phot_g_mean_mag.values), column_pa=column_pa, bleed_arm=bleed_arm)


# ----------------------------------------------------------------------------------------------- the mask's geometry

def bright_star_radius(g: np.ndarray) -> np.ndarray:
    """Mask radius (arcsec) around a star of Gaia G magnitude `g`: STAR_R16 * STAR_R_GROWTH ** (16 - G), i.e. 3.90 at
    G = 16, 8.7 at 14, 44 at 10."""
    return STAR_R16 * STAR_R_GROWTH ** (16.0 - np.asarray(g, float))


def spike_length(mag: np.ndarray, bleed: bool = False) -> np.ndarray:
    """Length in arcsec of a bright star's diffraction-spike strips, or of its bleed trail: L16 x growth^(16 - G).
    Measured on field 860's r reference images as where an arm drops below the Kron segmentation threshold, with L16
    raised to cover ~95% of stars (~90% for the trail); Notebooks/star_mask_860, section 4."""
    L16, growth = (BLEED_L16, BLEED_GROWTH) if bleed else (SPIKE_L16, SPIKE_GROWTH)
    return L16 * growth ** (16.0 - np.asarray(mag, float))


# ----------------------------------------------------------------------------------------------- the mask per object

def annotate_bright_stars(src: pd.DataFrame, stars: pd.DataFrame, out_to: float = 3.0) -> pd.DataFrame:
    """Adds `bright_star_d_over_R` (distance to the nearest bright star in units of its mask radius; inf beyond `out_to`
    radii) and `in_star_spike` (inside one of a star's eight spike strips, oriented along the detector columns at the
    star, `ztf_columns`; the bleed arm gets its longer length). A star within SELF_ARCSEC is the object itself."""
    from astropy.coordinates import angular_separation, position_angle
    tree = cKDTree(sky_xyz(src.ra.values, src.dec.values))
    G = stars.phot_g_mean_mag.values
    R = bright_star_radius(G); L = spike_length(G); L_bleed = spike_length(G, bleed=True)
    cpa = stars.column_pa.values if 'column_pa' in stars else np.zeros(len(stars))
    bleed_arm = stars.bleed_arm.values if 'bleed_arm' in stars else np.full(len(stars), np.nan)
    best = np.full(len(src), np.inf); spike = np.zeros(len(src), bool)
    reach = chord(np.maximum.reduce([1.1 * out_to * R, 1.05 * L, 1.05 * L_bleed]))
    ra_r, dec_r = np.radians(src.ra.values), np.radians(src.dec.values)
    for (ra0, dec0), r, l, lb, c, arm, hits in zip(stars[['ra', 'dec']].values, R, L, L_bleed, cpa, bleed_arm,
                                                   tree.query_ball_point(sky_xyz(stars.ra.values, stars.dec.values), reach)):
        if not hits:
            continue
        hits = np.asarray(hits)
        lon0, lat0 = np.radians(ra0), np.radians(dec0)                               # exact separation and position angle
        sep = np.degrees(angular_separation(lon0, lat0, ra_r[hits], dec_r[hits])) * 3600
        pa_obj = np.asarray(position_angle(lon0, lat0, ra_r[hits], dec_r[hits]), float)
        dx, dy = sep * np.sin(pa_obj), sep * np.cos(pa_obj)                          # east, north (arcsec)
        own = sep < SELF_ARCSEC
        d = np.where(own, np.inf, sep / r)
        np.minimum.at(best, hits, np.where(d <= out_to, d, np.inf))
        for pa in SPIKE_PA:
            th = np.radians(pa + c)
            along = dx * np.sin(th) + dy * np.cos(th); across = dx * np.cos(th) - dy * np.sin(th)
            trail = pa % 180 == 0 and arm != (pa + 180) % 360                        # a column arm not known to be the side opposite the trail
            spike[hits[~own & (along >= 0) & (along <= (lb if trail else l)) & (np.abs(across) <= SPIKE_WIDTH_ARCSEC / 2)]] = True
    return src.assign(bright_star_d_over_R=best, in_star_spike=spike)


def bright_star_masked(src: pd.DataFrame) -> np.ndarray:
    """Inside a bright star's mask: its circle (`bright_star_d_over_R` < 1) or one of its spike strips (`in_star_spike`),
    as measured on ZTF's images (`annotate_bright_stars`)."""
    return (src.bright_star_d_over_R.values < 1) | src.in_star_spike.values
