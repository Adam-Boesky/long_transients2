"""What the forced ZTF photometry step removes, for one field: the in_pstarr candidates that, measured in ZTF at the PS1
position jointly with their neighbours (`Extracting.psf.forced_ztf`), re-sort and no longer pass.

Reads the saved filter run (Data/fields/<field>/filter/objects.parquet, outcomes 'forced ZTF: ...') and writes
Data/fields/<field>/review/experiments/forced_ztf/:
  removed.csv, kept.csv            per object: catalog after re-sorting, per band PS1 and forced ZTF magnitudes, sigma
  stamps_removed.png, stamps_kept.png   ZTF | PS1 pairs in the band with the highest forced S/N
  fits_removed.png                 the joint fit: data, neighbour models, data - neighbours, residual (61", the site's size)

  python experiments/forced_ztf_examples.py 860
"""
import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.visualization import simple_norm
from scipy.spatial import cKDTree

from experiments.common import B3, Stamps, experiments_dir, stamp_figure
from Extracting import epsf as epsf_mod, psf
from Extracting.ztf_products import refimg_path
from Extracting.images import load_refimg
from Extracting.utils import chord, get_data_path, sky_xyz
from Filtering import filters, forced
from Extracting import ztf_objects as zo
from source_db.cutouts.render import DEFAULT_PERCENT, DEFAULT_STRETCH

STAMP_HALF = 30                                   # 61 px, the site's stamp size


def best_band(r) -> str:
    """The filled band with the highest forced S/N, else r."""
    snr = {b: r[f'{b}_ztf_forced_snr'] for b in B3 if r[f'{b}_ztf_forced'] and np.isfinite(r[f'{b}_ztf_forced_snr'])}
    return max(snr, key=snr.get) if snr else 'r'


def caption(src):
    def cap(i, b):
        r = src.iloc[i]
        per = '  '.join(f"{x} {r[f'{x}_ps1_psf']:.1f}/{r[f'{x}_ztf_psf']:.1f} ({r[f'{x}_sigma']:+.1f})" for x in B3 if r[f'{x}_ztf_forced'])
        return f"PS1/ZTF (σ): {per}\n→ {filters.CATALOG.get(int(r.catalog), 'not comparable')}, nearest ZTF {np.nanmin([r[f'{x}_ztf_forced_nearest_arcsec'] for x in B3]):.1f}″"
    return cap


def psf_stars_saved(src: pd.DataFrame, b: str) -> np.ndarray:
    """`forced.psf_stars` from a saved run: in_both point sources whose band survived the confident checks."""
    confident = {label for label, _ in filters.real_checks(src.iloc[:1], 0, filters.Cuts())}
    alive = ~src[f'{b}_dropped_by'].astype(str).isin(confident).values & (src[f'{b}_cat'].values == 0)
    lo, hi = forced.PSF_STAR_SNR
    return (alive & src.point_source.values & (src.catalog.values == 0) & (src[f'{b}_ztf_snr'].values >= lo) & (src[f'{b}_ztf_snr'].values <= hi)
            & (src[f'{b}_ztf_chi'].values <= forced.PSF_STAR_CHI) & (np.abs(src[f'{b}_ztf_sharp'].values) <= forced.PSF_STAR_SHARP)
            & (src.nearest_other_arcsec.values > forced.PSF_STAR_ISOLATION) & (src[f'{b}_ztf_nan_dist'].values > forced.PSF_STAR_NAN_DIST)
            & ~src[f'{b}_ztf_forced'].values)


def fits_figure(field: int, src: pd.DataFrame, rows: np.ndarray, path: str, n: int):
    """The joint fit of up to n objects: data, neighbour models, data - neighbours, residual."""
    ztf_dir = os.path.join(get_data_path(), 'ztf_data')
    pick = rows[:n]
    fig, axes = plt.subplots(len(pick), 4, figsize=(11, 2.9 * len(pick)), squeeze=False)
    cache = {}
    for a, i in enumerate(pick):
        r = src.iloc[i]; b = best_band(r); key = (b, int(r[f'{b}_ccd']), int(r[f'{b}_qid']))
        if key not in cache:
            quad = psf.Quadrant(load_refimg(refimg_path(ztf_dir, field, key[1], key[2], b), b))
            here = (src[f'{b}_ccd'].values == key[1]) & (src[f'{b}_qid'].values == key[2])
            st = src[here & psf_stars_saved(src, b)]
            epsf = epsf_mod.build_epsf(quad.sub, *quad.to_pixel(st.ra.values, st.dec.values))
            det = src[here & np.isfinite(src[f'{b}_ztf_psf'].values) & ~src[f'{b}_ztf_forced'].values]
            cache[key] = (quad, epsf, det, cKDTree(sky_xyz(det.ra.values, det.dec.values)))
        quad, epsf, det, tree = cache[key]
        n_ = det.iloc[tree.query_ball_point(sky_xyz([r.ps1_ra], [r.ps1_dec])[0], chord(psf.NEIGHBOUR_ARCSEC))]
        tx, ty = quad.to_pixel([r.ps1_ra], [r.ps1_dec]); nx, ny = quad.to_pixel(n_.ra.values, n_.dec.values)
        xs, ys = np.r_[tx, nx], np.r_[ty, ny]
        f, *_ = psf.fit_psf(quad, epsf, xs, ys)
        xi, yi = int(round(xs[0])), int(round(ys[0])); h = STAMP_HALF
        d = quad.sub[yi - h: yi + h + 1, xi - h: xi + h + 1]; yy, xx = np.mgrid[yi - h: yi + h + 1, xi - h: xi + h + 1]
        models = [f[k] * epsf.evaluate(xx, yy, 1.0, xs[k], ys[k]) for k in range(len(xs))]
        neigh = sum(models[1:]) if len(models) > 1 else np.zeros_like(d)
        nm = simple_norm(np.nan_to_num(d), DEFAULT_STRETCH, percent=DEFAULT_PERCENT)
        for j, (img, lab) in enumerate(((d, 'data'), (neigh, 'neighbour models (joint fit)'), (d - neigh, 'data - neighbours'), (d - neigh - models[0], 'residual'))):
            ax = axes[a, j]; ax.imshow(img, origin='lower', cmap='viridis', norm=nm); ax.set_xticks([]); ax.set_yticks([])
            ax.plot(xs[0] - (xi - h), ys[0] - (yi - h), 'r+', ms=12, mew=1.5)
            ax.scatter(xs[1:] - (xi - h), ys[1:] - (yi - h), s=60, facecolors='none', edgecolors='white', lw=1.0)
            if a == 0: ax.set_title(lab, fontsize=10)
        axes[a, 0].set_ylabel(f'{r.ra:.5f} {r.dec:+.5f}  {b}', fontsize=8)
        axes[a, 2].set_xlabel(f"PS1 {r[f'{b}_ps1_psf']:.2f}   forced ZTF {r[f'{b}_ztf_psf']:.2f} ± {r[f'{b}_ztf_psf_err']:.2f} (S/N {r[f'{b}_ztf_forced_snr']:.0f})   σ {r[f'{b}_sigma']:+.1f}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0]); p.add_argument('field', type=int); p.add_argument('--n', type=int, default=20); p.add_argument('--stamps-only', action='store_true')
    a = p.parse_args()
    src = pd.read_parquet(os.path.join(zo.field_dir(a.field), 'filter', 'objects.parquet'))
    out = os.path.join(experiments_dir(a.field), 'forced_ztf'); os.makedirs(out, exist_ok=True)
    outcome = src.outcome.astype(str).values
    removed = np.flatnonzero(np.char.startswith(outcome.astype(str), 'forced ZTF: dropped'))
    kept = np.flatnonzero(outcome == 'forced ZTF: candidate')
    print(f'forced ZTF: {len(removed)} removed, {len(kept)} kept')
    cols = ['ra', 'dec', 'catalog', 'outcome'] + [f'{b}_{c}' for b in B3 for c in ('ps1_psf', 'ztf_psf', 'ztf_psf_err', 'ztf_forced_snr', 'ztf_status', 'sigma')]
    src.iloc[removed][cols].to_csv(os.path.join(out, 'removed.csv')); src.iloc[kept][cols].to_csv(os.path.join(out, 'kept.csv'))
    stamps = Stamps(a.field, src); stamps.ps1_bin_px = 4
    band_of = {int(i): best_band(src.iloc[i]) for i in np.r_[removed, kept]}
    stamp_figure(stamps, src, removed, os.path.join(out, 'stamps_removed.png'), 'removed by forced\nZTF photometry', n=a.n, band_of=band_of, captions=caption(src))
    stamp_figure(stamps, src, kept, os.path.join(out, 'stamps_kept.png'), 'kept after forced\nZTF photometry', n=a.n, band_of=band_of, captions=caption(src))
    if not a.stamps_only:
        fits_figure(a.field, src, removed, os.path.join(out, 'fits_removed.png'), min(a.n, 12))
    print('written', out)


if __name__ == '__main__':
    main()
