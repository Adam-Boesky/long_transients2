"""Kron photometry of a field's ZTF objects, per quadrant and band (`kron_pass`), and the peak culling that decides
which detections seed a basin (`cull_detections`, `kept_objects`). Results are cached per quadrant.
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import kron
from .images import load_refimg
from .ps1_stack import BANDS
from .utils import chord_to_arcsec, get_data_path, sky_xyz
from .ztf_products import refimg_path
from .ztf_objects import (DEDUPE_ARCSEC, KRON_COLS, KRON_EXTRA, MIN_KEPT_BANDS, SEED_SNR_MIN, band_catalog, field_dir,
    quadrant_name)


def bright_star_table(field: int, ref: pd.DataFrame, data_dir: Optional[str] = None) -> pd.DataFrame:
    """The field's bright Gaia stars (the filter's mask stars: `filter_field.bright_stars`) with their mask radii, the
    seeds of the stars' basins (`kron.segment`)."""
    from Filtering import filter_field as ff
    gaia = ff.gaia_field(field, data_dir, box=ff.field_box(ref, pad_deg=ff.GAIA_PAD_DEG))
    stars = ff.bright_stars(field, data_dir, gaia=gaia)
    return stars.assign(radius_arcsec=ff.bright_star_radius(stars.phot_g_mean_mag.values))


def row_images(src: pd.DataFrame, band: str) -> Tuple[np.ndarray, np.ndarray]:
    """(ccd, quadrant) of the band's reference image each row lies on (`{b}_ccd`, `{b}_qid`), as integers; -1 where none."""
    ccd, qid = (np.nan_to_num(src[f'{band}_{c}'].values.astype(float), nan=-1).astype(int) for c in ('ccd', 'qid'))
    return ccd, qid


def images_of(src: pd.DataFrame, band: str) -> list:
    """The band's reference images the table's rows lie on, as sorted (ccd, quadrant) pairs."""
    ccd, qid = row_images(src, band)
    return sorted({(int(c), int(q)) for c, q in zip(ccd[ccd >= 1], qid[ccd >= 1])})


def run_jobs(job, tasks: list, n_jobs: Optional[int] = None) -> list:
    """`job(task)` for every task, in `n_jobs` processes (default: `SLURM_CPUS_PER_TASK`, else 1); the results in order."""
    n_jobs = n_jobs or int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    if n_jobs > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(n_jobs, len(tasks))) as pool:
            return list(pool.map(job, tasks))
    return [job(t) for t in tasks]


def cached_npz(path: str, key: str, build, overwrite: bool = False) -> dict:
    """The arrays of the npz at `path` if it was saved with this `key`; else `build()`'s (a dict of arrays), saved with
    the key (under a temporary name until complete)."""
    if os.path.exists(path) and not overwrite:
        with np.load(path) as z:
            if str(z['key']) == key:
                return {k: z[k] for k in z.files}
    arrays = build()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'wb') as fh:
        np.savez(fh, key=key, **arrays)
    os.replace(path + '.part', path)
    return arrays


def _kron_cache(field, ccd, qid, band, data_dir, kind):
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'{kind}_{quadrant_name(ccd, qid)}_{band}.parquet')


_KRON_RECIPE = np.array([v for k, v in sorted(vars(kron).items()) if k.isupper() and isinstance(v, (int, float))], float)   # every numeric constant of `kron`, for the cache keys


def _digest(*arrays) -> str:
    import hashlib
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _quadrant_rows(cat: pd.DataFrame, band_tab: pd.DataFrame, ccd: int, qid: int) -> np.ndarray:
    """For each row of a quadrant's catalog, its row in the deduplicated band table: itself if kept, else (a duplicate
    dropped in an overlap strip) the kept twin within DEDUPE_ARCSEC; -1 if none."""
    out = np.full(len(cat), -1)
    mine = np.flatnonzero((band_tab.ccd.values == ccd) & (band_tab.qid.values == qid))
    out[band_tab.qrow.values[mine]] = mine
    lost = np.flatnonzero(out < 0)
    if len(lost):
        d, j = cKDTree(sky_xyz(band_tab.ra.values, band_tab.dec.values)).query(sky_xyz(cat.ra.values[lost], cat.dec.values[lost]))
        ok = chord_to_arcsec(d) < DEDUPE_ARCSEC
        out[lost[ok]] = j[ok]
    return out


def _cull_job(args):
    """One quadrant and band: which detections survive psphot's culling (`kron.cull_peaks`), with only the `stars`
    always kept. Cached, keyed by its inputs."""
    field, ccd, qid, band, data_dir, stars, overwrite = args
    path = _kron_cache(field, ccd, qid, band, data_dir, 'cull')
    key = _digest(stars[['ra', 'dec', 'radius_arcsec']].values, _KRON_RECIPE)
    if os.path.exists(path) and not overwrite:
        old = pd.read_parquet(path)
        if 'key' in old and old.key.iloc[0] == key:
            return old.kept.values
    cat = band_catalog(field, ccd, qid, band, data_dir)
    im = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, band))
    fr = kron.prepare(im, cat.ra.values, cat.dec.values, do_segment=False)
    sm, rms = kron.segmentation_image(fr)
    none = np.zeros(len(cat), bool)
    kept = kron.cull_peaks(fr, sm, rms, none, ~none, stars)
    pd.DataFrame({'kept': kept, 'key': key}).to_parquet(path + '.part'); os.replace(path + '.part', path)
    return kept


def _kron_job(args):
    """One quadrant and band: the segmentation (`kron.segment`) seeded at `seeds`, at the extra positions (objects with
    no detection in this image) and at the stars, then Kron photometry and basin area of every detection not absorbed
    into another's basin and of every extra position. A detection below SEED_SNR_MIN gets no basin and no Kron
    (`zkron_culled`). Returns (catalog rows, extra rows); cached, keyed by its inputs."""
    field, ccd, qid, band, data_dir, seeds, extra_ra, extra_dec, stars, overwrite = args
    path = _kron_cache(field, ccd, qid, band, data_dir, 'kron')
    key = _digest(seeds, stars[['ra', 'dec', 'radius_arcsec']].values, extra_ra, extra_dec, np.array([SEED_SNR_MIN]), _KRON_RECIPE)
    if os.path.exists(path) and not overwrite:
        old = pd.read_parquet(path)
        if 'key' in old and old.key.iloc[0] == key and set(KRON_EXTRA) <= set(old.columns):
            n = int(old.n_cat.iloc[0]) if 'n_cat' in old else len(old)
            old = old.drop(columns=['key', 'n_cat'], errors='ignore')
            return old.iloc[:n].reset_index(drop=True), old.iloc[n:].reset_index(drop=True)
    cat = band_catalog(field, ccd, qid, band, data_dir)
    im = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, band))
    n, n_x = len(cat), len(extra_ra)
    snr = np.nan_to_num(cat.snr.values, nan=0.0)
    use = snr >= SEED_SNR_MIN                                                # the detections that are sources at all
    fr = kron.prepare(im, np.r_[cat.ra.values[use], extra_ra], np.r_[cat.dec.values[use], extra_dec],
                      seeds=np.r_[np.asarray(seeds, bool)[use], np.ones(n_x, bool)], stars=stars)
    kron.moment_floor(fr, np.r_[snr[use], np.zeros(n_x)], blended=fr.culled)   # the floor from the detections only
    res = kron.kron_photometry(fr)
    got = pd.DataFrame({col: res[src].values for src, col in KRON_COLS.items()})
    xi, yi = np.round(fr.x).astype(int), np.round(fr.y).astype(int); own = fr.inside & ~got.zkron_culled.values.astype(bool)
    area = np.bincount(fr.segmap.ravel()).astype(float); area[0] = np.nan         # label 0 is no basin
    got['zkron_basin_px'] = np.nan                                                # the basin at the detection's position
    got.loc[own, 'zkron_basin_px'] = area[fr.segmap[yi[own], xi[own]]]
    out = pd.DataFrame(np.nan, index=np.arange(n + n_x), columns=got.columns)  # every catalog row, then every extra position
    at = np.r_[np.flatnonzero(use), n + np.arange(n_x)]
    for c in got.columns:
        out.loc[at, c] = got[c].values.astype(float)
    out['zkron_culled'] = True; out.loc[at, 'zkron_culled'] = got.zkron_culled.values.astype(bool)
    out['zkron_floor_arcsec'] = fr.r_min * im.pixel_scale
    out.assign(key=key, n_cat=n).to_parquet(path + '.part'); os.replace(path + '.part', path)
    return out.iloc[:n].reset_index(drop=True), out.iloc[n:].reset_index(drop=True)


def _image_rows(field: int, bands: Dict[str, pd.DataFrame], data_dir: Optional[str]):
    """The (band, ccd, qid) images and, per image, each catalog row's band-table row (-1 if none)."""
    images = [(b, ccd, qid) for b in BANDS for ccd, qid in sorted(set(zip(bands[b].ccd.values, bands[b].qid.values)))]
    return images, {(b, ccd, qid): _quadrant_rows(band_catalog(field, ccd, qid, b, data_dir), bands[b], ccd, qid) for b, ccd, qid in images}


def _band_rows(bands: Dict[str, pd.DataFrame], images, rows, kept) -> Dict[str, np.ndarray]:
    """Per band, the band-table rows kept on any image that holds them, from `_cull_job`'s result per image."""
    out = {b: np.zeros(len(bands[b]), bool) for b in BANDS}
    for im, k in zip(images, kept):
        q = rows[im]
        out[im[0]][q[k & (q >= 0)]] = True
    return out


def kept_objects(obj: pd.DataFrame, kept: Dict[str, np.ndarray]) -> np.ndarray:
    """True for the objects the culling keeps: the peak survives in at least MIN_KEPT_BANDS bands (in its one band for a
    single-band object). `kept` is per band, by band-table row (`cull_detections`). Feeds `match_ps1`'s first round."""
    idx = np.column_stack([obj[f'{b}_idx'].values for b in BANDS])
    n_kept = sum(((idx[:, k] >= 0) & kept[b][np.clip(idx[:, k], 0, None)]).astype(int) for k, b in enumerate(BANDS))
    return n_kept >= np.minimum(MIN_KEPT_BANDS, np.maximum((idx >= 0).sum(axis=1), 1))


def cull_detections(field: int, bands: Dict[str, pd.DataFrame], stars: pd.DataFrame, data_dir: Optional[str] = None,
                    n_jobs: int = 1, overwrite: bool = False) -> Tuple[Dict[str, np.ndarray], List[np.ndarray]]:
    """Peak culling per quadrant and band, with only `stars` as fixed seeds: a detection is kept if it is its own peak,
    culled if it sits on a brighter one's light. Returns, per band, the band-table rows kept, and the same per image
    over its catalog rows (the order of `_image_rows`)."""
    images, rows = _image_rows(field, bands, data_dir)
    kept = _pool_map(n_jobs)(_cull_job, [(field, ccd, qid, b, data_dir, stars, overwrite) for b, ccd, qid in images])
    return _band_rows(bands, images, rows, kept), kept


def kron_pass(field: int, bands: Dict[str, pd.DataFrame], obj: pd.DataFrame, matches: pd.DataFrame, stars: pd.DataFrame,
              kept: Dict[str, np.ndarray], kept_images: List[np.ndarray], data_dir: Optional[str] = None, n_jobs: int = 1,
              overwrite: bool = False) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Kron photometry (KRON_COLS, KRON_EXTRA) for the band tables. Each image is segmented with seeds at the stars and
    at every detection of an object that matches PS1 or that the culling keeps (`kept_objects`); every other
    detection is culled (`zkron_culled`). Each image's own catalog seeds it (`kept_images` for rows with no object).

    An object matched to PS1 with a detection at S/N >= SEED_SNR_MIN is also seeded in each band image that covers it
    but holds no detection of it. Returns (band tables with the Kron columns, per band the seeded objects' Kron rows
    indexed by object row)."""
    seed_obj = kept_objects(obj, kept); seed_obj[matches.ztf_obj.values] = True
    images, rows = _image_rows(field, bands, data_dir)
    row_obj = {}
    for b in BANDS:                                                          # band-table row -> object
        ro = np.full(len(bands[b]), -1); has = obj[f'{b}_idx'].values >= 0
        ro[obj[f'{b}_idx'].values[has]] = np.flatnonzero(has); row_obj[b] = ro
    objs = [np.where(rows[im] >= 0, row_obj[im[0]][np.clip(rows[im], 0, None)], -1) for im in images]   # per image, each catalog row's object
    seeds = [np.where(o >= 0, seed_obj[np.clip(o, 0, None)], k) for o, k in zip(objs, kept_images)]
    matched = np.zeros(len(obj), bool); matched[matches.ztf_obj.values] = True
    confident = np.zeros(len(obj), bool)                                    # a detection at S/N >= SEED_SNR_MIN in some band
    for b in BANDS:
        i = obj[f'{b}_idx'].values; has = i >= 0
        confident[has] |= np.nan_to_num(bands[b].snr.values[i[has]], nan=0.0) >= SEED_SNR_MIN
    matched &= confident
    extra = [np.flatnonzero(matched & (obj[f'{b}_idx'].values < 0) & (obj[f'{b}_ccd'].values == ccd) & (obj[f'{b}_qid'].values == qid))
             for b, ccd, qid in images]                                     # per image, the matched objects it covers but did not detect
    res = _pool_map(n_jobs)(_kron_job, [(field, ccd, qid, b, data_dir, s, obj.ra.values[e], obj.dec.values[e], stars, overwrite)
                                        for (b, ccd, qid), s, e in zip(images, seeds, extra)])
    out, seeded = {}, {}
    for b in BANDS:
        tab = bands[b].copy()
        cols = {c: np.full(len(tab), np.nan) for c in [*KRON_COLS.values(), *KRON_EXTRA]}
        cols['zkron_culled'] = np.zeros(len(tab), bool)
        xs = []
        for (bb, ccd, qid), (r, x), e in zip(images, res, extra):
            if bb != b:
                continue
            q = rows[(b, ccd, qid)]
            own = np.flatnonzero((q >= 0) & (tab.ccd.values[np.clip(q, 0, None)] == ccd) & (tab.qid.values[np.clip(q, 0, None)] == qid))
            for c in cols:                                                   # only the rows this image kept in the band table
                cols[c][q[own]] = r[c].values[own]
            xs.append(x.set_axis(pd.Index(e, name='obj')))
        for c, v in cols.items():
            tab[c] = v
        tab['zkron_flag'] = np.nan_to_num(tab['zkron_flag'], nan=-1).astype(int)
        out[b] = tab
        seeded[b] = pd.concat(xs) if xs else pd.DataFrame(columns=list(cols)).rename_axis('obj')
    return out, seeded


def _pool_map(n_jobs: int):
    def run(fn, jobs):
        if n_jobs > 1:
            from multiprocessing import get_context
            with get_context('fork').Pool(n_jobs, maxtasksperchild=1) as pool:
                return pool.map(fn, jobs, chunksize=1)
        return [fn(j) for j in jobs]
    return run
