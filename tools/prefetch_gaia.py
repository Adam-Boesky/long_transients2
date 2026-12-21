"""Cut every field's Gaia DR4 table, the one Gaia table the filter reads (astrometry match and bright-star mask), from
the DR4 mirror (`Downloading.gaia`): `gaia_cache/<field>_gaia_dr4.parquet` (`Extracting.gaia.gaia_path`). Run it where the
mirror is (Cannon) and copy the tables to wherever the filter runs.

The box is the union of the field's reference-image footprints (the r-band headers, any band where r is missing),
padded by GAIA_PAD_DEG for the brightest stars' masks, the same cut the filter makes when a field has no table
(`Extracting.gaia.gaia_field`). Fields with a table are skipped, so a rerun resumes.

    python tools/prefetch_gaia.py                 # the whole footprint, in manifest order
    python tools/prefetch_gaia.py --fields 345 370
"""
import argparse
import glob
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Downloading import footprint  # noqa: E402
from Extracting.utils import get_data_path  # noqa: E402
from Extracting.ztf_products import product_dir  # noqa: E402
from Extracting.bright_stars import BRIGHT_STAR_G_MAX  # noqa: E402
from Extracting.gaia import GAIA_PAD_DEG, field_box, gaia_field, gaia_path  # noqa: E402


def footprint_corners(field: int, ztf_dir: str) -> pd.DataFrame:
    """The sky corners of every reference image of the field (r band first; every band if r is sparse)."""
    paths = sorted(glob.glob(os.path.join(product_dir(ztf_dir, field), f'ztf_{field:06d}_zr_c??_q?_refimg.fits')))
    if len(paths) < 32:
        paths = sorted(glob.glob(os.path.join(product_dir(ztf_dir, field), f'ztf_{field:06d}_z?_c??_q?_refimg.fits')))
    corners = []
    for p in paths:
        h = fits.getheader(p)
        if 'RADECSYS' in h:
            h.setdefault('RADESYS', h['RADECSYS']); del h['RADECSYS']
        corners.append(WCS(h).calc_footprint(axes=(h['NAXIS1'], h['NAXIS2'])))
    if not corners:
        raise FileNotFoundError(f'field {field}: no reference images under {product_dir(ztf_dir, field)}')
    xy = np.concatenate(corners)
    return pd.DataFrame({'ra': xy[:, 0], 'dec': xy[:, 1]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fields', nargs='*', type=int, help='restrict to these field IDs')
    ap.add_argument('--data-dir', default=None, help='data directory holding ztf_data/ and gaia_cache/')
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    data_dir = a.data_dir or get_data_path()
    cache = os.path.join(data_dir, 'gaia_cache'); os.makedirs(cache, exist_ok=True)
    fields = a.fields or sorted(footprint.load()['field'].unique())
    for field in fields:
        out = gaia_path(field, data_dir)
        if os.path.exists(out):
            continue
        box = field_box(footprint_corners(field, os.path.join(data_dir, 'ztf_data')), pad_deg=GAIA_PAD_DEG)
        tab = gaia_field(field, data_dir, box=box)
        print(f'GAIA_OK field {field}: box {tuple(round(x, 2) for x in box)} -> {len(tab):,} sources, '
              f'{int((tab.phot_g_mean_mag < BRIGHT_STAR_G_MAX).sum()):,} with G < {BRIGHT_STAR_G_MAX:g}', flush=True)
    print('GAIA_DONE', flush=True)


if __name__ == '__main__':
    main()
