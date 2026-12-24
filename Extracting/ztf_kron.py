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
from .utils import _digest, chord_to_arcsec, get_data_path, sky_xyz
from .ztf_products import refimg_path
from .ztf_objects import (DEDUPE_ARCSEC, KRON_COLS, KRON_EXTRA, MIN_KEPT_BANDS, SEED_SNR_MIN, band_catalog, field_dir,
    quadrant_name)


def _kron_cache(field, ccd, qid, band, data_dir, kind):
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'{kind}_{quadrant_name(ccd, qid)}_{band}.parquet')


_KRON_RECIPE = np.array([v for k, v in sorted(vars(kron).items()) if k.isupper() and isinstance(v, (int, float))], float)   # every numeric constant of `kron`, for the cache keys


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
    """One quadrant and band: the segmentation (`kron.segment`) seeded at `seeds`, at the undetected objects' positions
    (objects with no detection in this image) and at the stars, then Kron photometry and basin area of every detection
    not absorbed into another's basin and of every undetected object. A detection below SEED_SNR_MIN gets no basin and
    no Kron (`kron_flag` FLAG_NOT_ATTEMPTED). Returns (catalog rows, undetected objects' rows); cached, keyed by its inputs."""
    field, ccd, qid, band, data_dir, seeds, undetected_ra, undetected_dec, stars, overwrite = args
    path = _kron_cache(field, ccd, qid, band, data_dir, 'kron')
    key = _digest(seeds, stars[['ra', 'dec', 'radius_arcsec']].values, undetected_ra, undetected_dec, np.array([SEED_SNR_MIN]), _KRON_RECIPE)
    if os.path.exists(path) and not overwrite:
        old = pd.read_parquet(path)
        if 'key' in old and old.key.iloc[0] == key and set(KRON_EXTRA) <= set(old.columns):
            n = int(old.n_cat.iloc[0]) if 'n_cat' in old else len(old)
            old = old.drop(columns=['key', 'n_cat'], errors='ignore')
            return old.iloc[:n].reset_index(drop=True), old.iloc[n:].reset_index(drop=True)
    cat = band_catalog(field, ccd, qid, band, data_dir)
    im = load_refimg(refimg_path(os.path.join(data_dir or get_data_path(), 'ztf_data'), field, ccd, qid, band))
    n, n_undetected = len(cat), len(undetected_ra)
    snr = np.nan_to_num(cat.snr.values, nan=0.0)
    is_source = snr >= SEED_SNR_MIN                                                # the detections that are sources at all
    fr = kron.prepare(im, np.r_[cat.ra.values[is_source], undetected_ra], np.r_[cat.dec.values[is_source], undetected_dec],
                      seeds=np.r_[np.asarray(seeds, bool)[is_source], np.ones(n_undetected, bool)], stars=stars)
    kron.moment_floor(fr, np.r_[snr[is_source], np.zeros(n_undetected)], blended=fr.culled)   # the floor from the detections only
    phot = kron.kron_photometry(fr)
    measured = pd.DataFrame({col: phot[src].values for src, col in KRON_COLS.items()})
    xi, yi = np.round(fr.x).astype(int), np.round(fr.y).astype(int); own = fr.inside & ~phot['culled'].values.astype(bool)
    area = np.bincount(fr.segmap.ravel()).astype(float); area[0] = np.nan         # label 0 is no basin
    measured['kron_basin_px'] = np.nan                                                 # the basin at the detection's position
    measured.loc[own, 'kron_basin_px'] = area[fr.segmap[yi[own], xi[own]]]
    out = pd.DataFrame(np.nan, index=np.arange(n + n_undetected), columns=measured.columns)  # every catalog row, then every undetected object
    measured_rows = np.r_[np.flatnonzero(is_source), n + np.arange(n_undetected)]
    for c in measured.columns:
        out.loc[measured_rows, c] = measured[c].values.astype(float)
    out['kron_flag'] = out['kron_flag'].fillna(kron.FLAG_NOT_ATTEMPTED).astype(np.int32)   # the rows left out: below SEED_SNR_MIN
    out['kron_floor_arcsec'] = fr.r_min * im.pixel_scale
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


def kept_objects(ztf: pd.DataFrame, kept: Dict[str, np.ndarray]) -> np.ndarray:
    """True for the objects the culling keeps: the peak survives in at least MIN_KEPT_BANDS bands (in its one band for a
    single-band object). `kept` is per band, by band-table row (`cull_detections`). Feeds `match_ps1`'s first round."""
    idx = np.column_stack([ztf[f'{b}_idx'].values for b in BANDS])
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


def kron_pass(field: int, bands: Dict[str, pd.DataFrame], ztf: pd.DataFrame, matches: pd.DataFrame, stars: pd.DataFrame,
              kept: Dict[str, np.ndarray], kept_images: List[np.ndarray], data_dir: Optional[str] = None, n_jobs: int = 1,
              overwrite: bool = False) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Kron photometry (KRON_COLS, KRON_EXTRA) for the band tables. Each image is segmented with seeds at the stars and
    at every detection of an object that matches PS1 or that the culling keeps (`kept_objects`); every other
    detection is absorbed (`kron_flag` FLAG_ABSORBED). Each image's own catalog seeds it (`kept_images` for rows with no object).

    An object matched to PS1 with a detection at S/N >= SEED_SNR_MIN is also seeded in each band image that covers it
    but holds no detection of it. Returns (band tables with the Kron columns, per band the seeded objects' Kron rows
    indexed by object row)."""
    object_is_seed = kept_objects(ztf, kept); object_is_seed[matches.ztf_obj.values] = True
    images, band_rows = _image_rows(field, bands, data_dir)
    object_of_row = {}
    for b in BANDS:                                                          # band-table row -> object
        idx = ztf[f'{b}_idx'].values; has = idx >= 0
        object_of_row[b] = np.full(len(bands[b]), -1); object_of_row[b][idx[has]] = np.flatnonzero(has)
    image_objects = [np.where(band_rows[im] >= 0, object_of_row[im[0]][np.clip(band_rows[im], 0, None)], -1) for im in images]   # per image, each catalog row's object
    seeds = [np.where(o >= 0, object_is_seed[np.clip(o, 0, None)], k) for o, k in zip(image_objects, kept_images)]
    matched = np.zeros(len(ztf), bool); matched[matches.ztf_obj.values] = True
    confident = np.zeros(len(ztf), bool)                                    # a detection at S/N >= SEED_SNR_MIN in some band
    for b in BANDS:
        idx = ztf[f'{b}_idx'].values; has = idx >= 0
        confident[has] |= np.nan_to_num(bands[b].snr.values[idx[has]], nan=0.0) >= SEED_SNR_MIN
    matched &= confident
    undetected = [np.flatnonzero(matched & (ztf[f'{b}_idx'].values < 0) & (ztf[f'{b}_ccd'].values == ccd) & (ztf[f'{b}_qid'].values == qid))
                  for b, ccd, qid in images]                                # per image, the matched objects it covers but did not detect
    results = _pool_map(n_jobs)(_kron_job, [(field, ccd, qid, b, data_dir, seed_rows, ztf.ra.values[objects], ztf.dec.values[objects], stars, overwrite)
                                            for (b, ccd, qid), seed_rows, objects in zip(images, seeds, undetected)])
    out, seeded = {}, {}
    for b in BANDS:
        band_tab = bands[b].copy()
        cols = {c: np.full(len(band_tab), np.nan) for c in [*KRON_COLS.values(), *KRON_EXTRA]}
        seeded_parts = []
        for (image_band, ccd, qid), (cat_kron, undetected_kron), objects in zip(images, results, undetected):
            if image_band != b:
                continue
            band_row = band_rows[(b, ccd, qid)]
            at = np.clip(band_row, 0, None)
            mine = np.flatnonzero((band_row >= 0) & (band_tab.ccd.values[at] == ccd) & (band_tab.qid.values[at] == qid))
            for c in cols:                                                   # only the rows this image kept in the band table
                cols[c][band_row[mine]] = cat_kron[c].values[mine]
            seeded_parts.append(undetected_kron.set_axis(pd.Index(objects, name='obj')))
        for c, v in cols.items():
            band_tab[c] = v
        if band_tab['kron_flag'].isna().any():                               # every row belongs to one image, which fills it
            raise ValueError(f"{int(band_tab['kron_flag'].isna().sum())} {b} detections got no Kron result from their image")
        band_tab['kron_flag'] = band_tab['kron_flag'].astype(np.int32)
        out[b] = band_tab
        seeded[b] = pd.concat(seeded_parts) if seeded_parts else pd.DataFrame(columns=list(cols)).rename_axis('obj')
    return out, seeded


def _pool_map(n_jobs: int):
    def run(fn, jobs):
        if n_jobs > 1:
            from multiprocessing import get_context
            with get_context('fork').Pool(n_jobs, maxtasksperchild=1) as pool:
                return pool.map(fn, jobs, chunksize=1)
        return [fn(j) for j in jobs]
    return run
