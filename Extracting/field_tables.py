"""Per-field source tables from the per-quadrant ZTF reference products and the PS1 catalog.

Order, per field:
  1. per band: each quadrant's DAOPhot catalog (`refpsfcat`), concatenated over the quadrants, then deduplicated in
     the overlap strips (the 3200 px reference images are larger than the 3072 x 3080 px quadrants, so neighbouring
     images overlap by ~1-2');
  2. the bands merged into objects (`merge_bands`), the detections psphot's culling keeps with no PS1 seeds first
     (`cull_detections`: a real peak, not one on a brighter object's light), then the culled ones into the bands
     those objects lack: every band pair matched by mutual nearest neighbour at MATCH_ARCSEC, the pairs
     linked into objects (no band order), each object at the S/N-weighted mean position of its detections;
  3. the PS1 stack catalog (`ps1_stack`: our mirror of MAST's stack table, cleaned to one row per object) for the
     partitions under the field, restricted to objects inside some reference image; from the untrimmed partitions, PS1's
     coverage and stack frames around every ZTF and PS1 object (`ps1_neighbourhood`);
  4. objects matched to PS1 by mutual nearest neighbour at MATCH_ARCSEC (`match_ps1`), in two rounds: first only the
     objects that culling keeps (`kept_objects`), then the rest with the PS1 objects left over, so a fragment slightly
     closer to a PS1 object than its real peak cannot take the match (and a faint peak culled only for want of a seed
     still matches);
  4b. our Kron photometry (`kron_pass`), per quadrant and band, with psphot-style deblending: every bright Gaia star
     seeds a basin, and so does an object, in every band where ZTF detected it, if it matches PS1 or the culling of
     step 2 keeps it (`kept_objects`: its peak kept in at least MIN_KEPT_BANDS bands, or in its one band), and only a
     detection at PSF S/N >= SEED_SNR_MIN; the other detections get no Kron (`zkron_culled`). An object matched to PS1
     with a detection at S/N >= SEED_SNR_MIN also seeds a basin, and gets a Kron at its position, in each band image
     that covers it but holds no detection of it (`{b}_ztf_kron_seeded` on merged);
  5. the merged table (`merge_tables`): every ZTF object with its match, then every unmatched PS1 object.
Every step works on one homogeneous table; nothing downstream needs to know about quadrants. A table holds only its
own data and the row indices of the tables it was made from, never anything about tables made from it.
"""
import argparse
import glob
import os
import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from . import kron, ps1_stack
from .ps1_stack import BANDS
from .images import load_refimg
from .utils import chord, chord_to_arcsec, get_data_path, sky_xyz
from .ztf_products import product_dir, refimg_path

MATCH_ARCSEC = 1.5                 # band-to-band and ZTF-PS1 match radius. At 1" a source whose centroid differs by 1-1.5" between bands (elongated galaxies) or between the surveys stayed two objects: 30 of field 860's 56 isolation-free in_ztf candidates
DEDUPE_ARCSEC = 1.0                # two rows of one band this close, in overlapping images, are one detection
SEED_SNR_MIN = 5.0                 # a DAOPhot detection below this PSF S/N gets no Kron basin, and seeds none elsewhere (psphot's last detection pass: S/N >= 5)
MIN_KEPT_BANDS = 2                 # an object is kept by the culling if its peak survives in this many bands (psphotStack forces only sources detected in >= 2 filters); on field 860 a peak surviving in one of several bands is mostly a streak, spike or galaxy fragment
REF_SIZE_PX = 3200                 # reference-image side (Explanatory Supplement section 7.2)
CLEAN_PX = 5                       # a position this far from a masked pixel counts as clean when choosing among covering images
DIST_STEP_PX = 0.25                # the cached distance-to-mask map is uint8 in these steps, rounded up, so `d > n` for whole n is exact
DIST_CAP_PX = 255 * DIST_STEP_PX   # ... and capped here (63.75 px; the filter asks about 5 px)
PS1_COVERAGE_ARCMIN = 1.0          # PS1's band-b stack reaches a position if it measured some object in b this close (the old pipeline's 1' rule)
NFRAMES_NEIGHBOURS, NFRAMES_MAX_ARCSEC = 5, 60.0   # PS1 stack frames at a position: median nFrames of its nearest PS1 objects
M5_SNR = (4.5, 5.5)                # the catalog's 5-sigma depth: median mag of sources with S/N in this window (Masci et al. 2019; the
                                   # reference pipeline's own MAGLIM medians over 3.0-5.5 and lands ~0.35 mag fainter)
DEPTH_COLS = ('maglim_header', 'gpctsig', 'medpunc', 'mag_5sigma')   # per image: header MAGLIM, GPCTSIG, MEDPUNC, and the catalog's 5-sigma depth
PSF_COLS = {'ra': 'ra', 'dec': 'dec', 'xpos': 'x', 'ypos': 'y', 'mag': 'mag', 'sigmag': 'magerr', 'snr': 'snr', 'chi': 'chi', 'sharp': 'sharp', 'flags': 'flags'}
KRON_COLS = {'mag': 'zkron', 'magerr': 'zkron_err', 'r1': 'zkron_r1', 'r_ap': 'zkron_rap', 'sky_radius': 'zkron_sky', 'flag': 'zkron_flag', 'masked_frac': 'zkron_masked',
             'culled': 'zkron_culled'}
KRON_EXTRA = ('zkron_floor_arcsec', 'zkron_basin_px')   # per detection, beside the photometry: the Kron moment floor and its segmentation basin's area (pixels)


def field_dir(field: int, data_dir: Optional[str] = None) -> str:
    return os.path.join(data_dir or get_data_path(), 'fields', f'{int(field):06d}')


def quadrant_name(ccd: int, qid: int) -> str:
    return f'c{int(ccd):02d}_q{int(qid)}'


def has_quadrant_band(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> bool:
    """Whether the reference image and its DAOPhot catalog exist for this quadrant in this band."""
    ztf_dir = os.path.join(data_dir or get_data_path(), 'ztf_data')
    return all(os.path.exists(refimg_path(ztf_dir, field, ccd, qid, band, p)) for p in ('refimg', 'refpsfcat'))


def field_quadrants(field: int, data_dir: Optional[str] = None, band: str = 'r') -> list:
    """The (ccd, qid) of every quadrant with a reference image and DAOPhot catalog in `band` (r: the band whose
    footprint the PS1 step uses)."""
    ztf_dir = os.path.join(data_dir or get_data_path(), 'ztf_data')
    found = []
    for path in sorted(glob.glob(os.path.join(product_dir(ztf_dir, field), f'ztf_{int(field):06d}_z{band}_c??_q?_refimg.fits'))):
        name = os.path.basename(path)
        ccd, qid = int(name.split('_c')[1][:2]), int(name.split('_q')[1][0])
        if has_quadrant_band(field, ccd, qid, band, data_dir):
            found.append((ccd, qid))
    return found


# ----------------------------------------------------------------------------------------------- matching helpers

def mutual_nearest(ra1, dec1, ra2, dec2, radius_arcsec: float = MATCH_ARCSEC) -> Tuple[np.ndarray, np.ndarray]:
    """For each row of set 1, the index of its nearest row in set 2 within the radius if that row's nearest in set 1
    is it (else -1), and the separation in arcsec."""
    ra1, dec1, ra2, dec2 = (np.asarray(v, float) for v in (ra1, dec1, ra2, dec2))
    idx = np.full(len(ra1), -1); sep = np.full(len(ra1), np.nan)
    if len(ra1) == 0 or len(ra2) == 0:
        return idx, sep
    p1, p2 = sky_xyz(ra1, dec1), sky_xyz(ra2, dec2)
    d12, j12 = cKDTree(p2).query(p1, distance_upper_bound=chord(radius_arcsec))
    d21, j21 = cKDTree(p1).query(p2, distance_upper_bound=chord(radius_arcsec))
    ok = np.isfinite(d12)
    ok[ok] &= j21[j12[ok]] == np.flatnonzero(ok)
    idx[ok] = j12[ok]
    sep[ok] = np.degrees(2.0 * np.arcsin(d12[ok] / 2.0)) * 3600.0
    return idx, sep


# ----------------------------------------------------------------------------------------------- per band, per quadrant

def band_catalog(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None, overwrite: bool = False) -> pd.DataFrame:
    """One quadrant's DAOPhot catalog in one band (`qrow`: the refpsfcat row), cached under the field directory. Kron
    photometry is added later (`kron_pass`): its deblending needs the PS1 match."""
    data_dir = data_dir or get_data_path()
    out_dir = os.path.join(field_dir(field, data_dir), 'quadrants')
    path = os.path.join(out_dir, f'ztf_{quadrant_name(ccd, qid)}_{band}.parquet')
    if os.path.exists(path) and not overwrite:
        cat = pd.read_parquet(path).drop(columns=[*KRON_COLS.values(), *KRON_EXTRA], errors='ignore')
        if 'qrow' not in cat:
            cat['qrow'] = np.arange(len(cat))
        if 'sky' not in cat or any(c not in cat for c in DEPTH_COLS):   # a cache from before these columns: add them, keep the rest
            im = load_refimg(refimg_path(os.path.join(data_dir, 'ztf_data'), field, ccd, qid, band))
            if 'sky' not in cat:
                cat['sky'] = residual_sky(im, cat.x.values, cat.y.values)
            for c, v in image_depth(im.header, cat.mag.values, cat.snr.values).items():
                cat[c] = v
            cat.to_parquet(path + '.part'); os.replace(path + '.part', path)
        return cat
    ztf_dir = os.path.join(data_dir, 'ztf_data')
    with fits.open(refimg_path(ztf_dir, field, ccd, qid, band, 'refpsfcat')) as hdul:
        raw = Table(hdul[1].data)
        magzp = float(hdul[0].header['MAGZP'])
        hdul_nmatches = hdul[0].header.get('NMATCHES')
    cat = pd.DataFrame({new: np.asarray(raw[old], float) for old, new in PSF_COLS.items()})
    cat['flags'] = cat['flags'].astype(int)
    cat['mag'] += magzp                                   # refpsfcat magnitudes are instrumental; MAGZP calibrates them (Supplement section 7.3)
    cat['magzp'] = magzp
    cat['ccd'], cat['qid'] = int(ccd), int(qid)
    cat['qrow'] = np.arange(len(cat))
    im = load_refimg(refimg_path(ztf_dir, field, ccd, qid, band))
    if abs(im.zero_point - magzp) > 1e-6 or im.header.get('NMATCHES') != hdul_nmatches:   # the deep references are rebuilt on a rolling basis
        raise RuntimeError(f'{refimg_path(ztf_dir, field, ccd, qid, band, "refpsfcat")}: catalog and image come from different reference builds '
                           f'(MAGZP {magzp} vs {im.zero_point}, NMATCHES {hdul_nmatches} vs {im.header.get("NMATCHES")})')
    xi, yi = np.clip(np.round(cat.x.values - 1).astype(int), 0, im.shape[1] - 1), np.clip(np.round(cat.y.values - 1).astype(int), 0, im.shape[0] - 1)
    dist = distance_transform_edt(~im.bad)                                      # distance to the nearest masked pixel
    cat['nan_dist_px'] = dist[yi, xi]
    _save_mask(mask_path(field, ccd, qid, band, data_dir), im.bad, dist)        # the coverage pass reads it instead of recomputing
    cat['sky'] = residual_sky(im, cat.x.values, cat.y.values)
    for c, v in image_depth(im.header, cat.mag.values, cat.snr.values).items():
        cat[c] = v
    os.makedirs(out_dir, exist_ok=True)
    cat.to_parquet(path)
    return cat


def residual_sky(im, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Residual sky at each (1-based) pixel position, Jy/arcsec^2 (PS1's `sky` units): the background model
    (`kron.background`, a 64" sep mesh) there minus its median over the image's unmasked pixels, the constant fiducial
    level ZTF adds to every reference. Large-scale excess light (halos, bright-star wings, scattered light) shows up
    as a positive value; structure smaller than the mesh does not."""
    back = kron.background(im).back()
    ref = float(np.median(back[~im.bad]))
    xi = np.clip(np.round(np.asarray(x) - 1).astype(int), 0, im.shape[1] - 1)
    yi = np.clip(np.round(np.asarray(y) - 1).astype(int), 0, im.shape[0] - 1)
    jy_per_dn = 3631.0 * 10 ** (-0.4 * im.zero_point)
    return ((back[yi, xi] - ref) * jy_per_dn / im.pixel_scale ** 2).astype(np.float32)


# ----------------------------------------------------------------------------------------------- per band, per field

def dedupe_band(cat: pd.DataFrame, radius_arcsec: float = DEDUPE_ARCSEC) -> pd.DataFrame:
    """Drop the duplicate of every source that appears in two quadrants' overlap strips: of a mutual-nearest pair from
    different quadrants within the radius, keep the row farther from its image edge. Repeats for corner triples."""
    cat = cat.reset_index(drop=True)
    keep = np.ones(len(cat), bool)
    for _ in range(3):
        rows = np.flatnonzero(keep)
        sub = cat.iloc[rows]
        edge = np.minimum.reduce([sub.x.values, sub.y.values, REF_SIZE_PX - sub.x.values, REF_SIZE_PX - sub.y.values])   # px to the image edge
        p = sky_xyz(sub.ra.values, sub.dec.values)
        tree = cKDTree(p)
        pairs = tree.query_pairs(chord(radius_arcsec), output_type='ndarray')
        if len(pairs) == 0:
            break
        q = (sub.ccd.values * 10 + sub.qid.values)
        pairs = pairs[q[pairs[:, 0]] != q[pairs[:, 1]]]
        if len(pairs) == 0:
            break
        # mutual nearest only: keep each pair whose members are each other's closest cross-quadrant neighbour
        d = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
        order = np.argsort(d)
        seen = np.zeros(len(sub), bool); drop = []
        for a, b in pairs[order]:
            if seen[a] or seen[b]:
                continue
            seen[a] = seen[b] = True
            drop.append(b if edge[a] >= edge[b] else a)
        keep[rows[np.array(drop)]] = False
    out = cat[keep].reset_index(drop=True)
    out['n_duplicates_dropped'] = int((~keep).sum())
    return out


def _band_catalog_job(args):
    field, ccd, qid, band, data_dir, kw = args
    return band_catalog(field, ccd, qid, band, data_dir, **kw)


def field_band(field: int, quadrants: Iterable[Tuple[int, int]], band: str, data_dir: Optional[str] = None, n_jobs: int = 1, **kw) -> pd.DataFrame:
    """The deduplicated per-band catalog of a field; the per-quadrant catalogs are built in `n_jobs` processes.
    Quadrants without this band's products (bands do not share a footprint) are skipped."""
    jobs = [(field, ccd, qid, band, data_dir, kw) for ccd, qid in quadrants if has_quadrant_band(field, ccd, qid, band, data_dir)]
    if not jobs:
        raise FileNotFoundError(f'field {field}: no quadrant has {band}-band products')
    if n_jobs > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(n_jobs) as pool:
            cats = pool.map(_band_catalog_job, jobs)
    else:
        cats = [_band_catalog_job(j) for j in jobs]
    return dedupe_band(pd.concat(cats, ignore_index=True))


# ----------------------------------------------------------------------------------------------- objects

def _link_bands(ra, dec, band, nodes, radius_arcsec: float) -> Tuple[int, np.ndarray]:
    """(number of groups, group of each of `nodes`): the nodes of every pair of bands matched by mutual nearest neighbour
    within the radius, the pairs the edges of a graph whose connected components are the groups; a component that holds
    two nodes of one band (possible in a blend, through a third band) loses its longest edge until none does."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(nodes); codes = np.unique(band[nodes])
    of = [np.flatnonzero(band[nodes] == c) for c in codes]                 # positions in `nodes`, per band
    edges = []                                                             # (node, node, separation) over every band pair
    for i, a in enumerate(of):
        for b in of[i + 1:]:
            j, sep = mutual_nearest(ra[nodes[a]], dec[nodes[a]], ra[nodes[b]], dec[nodes[b]], radius_arcsec)
            k = np.flatnonzero(j >= 0)
            edges.append(np.c_[a[k], b[j[k]], sep[k]])
    e = np.concatenate(edges) if edges else np.zeros((0, 3))
    while True:
        g = coo_matrix((np.ones(len(e)), (e[:, 0].astype(int), e[:, 1].astype(int))), shape=(n, n))
        n_obj, comp = connected_components(g, directed=False)
        two = pd.DataFrame({'comp': comp, 'band': band[nodes]}).duplicated().values   # a second row of some band in its component
        bad = np.unique(comp[two])
        if len(bad) == 0:
            return n_obj, comp
        ec = comp[e[:, 0].astype(int)]
        drop = pd.Series(e[:, 2]).groupby(ec).idxmax().loc[bad].values         # the longest edge of each bad component
        e = np.delete(e, drop, axis=0)


def _mean_position(ra, dec, w, comp, n_obj) -> Tuple[np.ndarray, np.ndarray]:
    """The weighted mean position of each group of points."""
    sums = np.zeros((n_obj, 3)); np.add.at(sums, comp, sky_xyz(ra, dec) * w[:, None])
    sums /= np.linalg.norm(sums, axis=1)[:, None]
    return (np.degrees(np.arctan2(sums[:, 1], sums[:, 0])) + 360) % 360, np.degrees(np.arcsin(np.clip(sums[:, 2], -1, 1)))


def merge_bands(cats: Dict[str, pd.DataFrame], radius_arcsec: float = MATCH_ARCSEC,
                kept: Optional[Dict[str, np.ndarray]] = None) -> pd.DataFrame:
    """ZTF objects from the band tables, independent of any band order (`_link_bands`), at most one row per band each.
    With `kept` (per band, the rows that survive psphot's culling: `cull_detections`), in two rounds, as PS1 associates
    only the peaks its culling kept: the kept rows are linked first; then a culled row joins the object within the
    radius that has no row of its band yet (mutual nearest), and the culled rows left over are linked among themselves.
    So where one band lists a source twice, the peak the culling kept is the one the object holds. An object's position
    is the S/N-weighted mean of its detections (PS1's convention for its objects). Columns: ra, dec, and per band
    `{b}_idx` (row in the band table, -1 if absent) and `{b}_sep` (the row's separation from the object position,
    arcsec); the photometry stays in the band tables."""
    present = [b for b in BANDS if b in cats]
    offset = {}; n = 0
    for b in present:
        offset[b] = n; n += len(cats[b])
    ra = np.concatenate([cats[b].ra.values for b in present]); dec = np.concatenate([cats[b].dec.values for b in present])
    snr = np.concatenate([cats[b].snr.values for b in present]); band = np.concatenate([np.full(len(cats[b]), k) for k, b in enumerate(present)])
    w = np.where(np.isfinite(snr) & (snr > 0), snr, 1.0)
    if kept is None:
        n_obj, comp = _link_bands(ra, dec, band, np.arange(n), radius_arcsec)
    else:
        keep = np.concatenate([np.asarray(kept[b], bool) for b in present])
        first = np.flatnonzero(keep); comp = np.full(n, -1)
        n_obj, comp[first] = _link_bands(ra, dec, band, first, radius_arcsec)
        o_ra, o_dec = _mean_position(ra[first], dec[first], w[first], comp[first], n_obj)
        for k in range(len(present)):                                      # culled rows fill the objects' empty bands
            has = np.zeros(n_obj, bool); has[comp[first[band[first] == k]]] = True
            free = np.flatnonzero(~has); cul = np.flatnonzero(~keep & (band == k))
            j, _ = mutual_nearest(ra[cul], dec[cul], o_ra[free], o_dec[free], radius_arcsec)
            comp[cul[j >= 0]] = free[j[j >= 0]]
        rest = np.flatnonzero(comp < 0)
        n_rest, c = _link_bands(ra, dec, band, rest, radius_arcsec)
        comp[rest] = n_obj + c; n_obj += n_rest
    # one row per object, members by band
    obj_ra, obj_dec = _mean_position(ra, dec, w, comp, n_obj)
    obj = pd.DataFrame({'ra': obj_ra, 'dec': obj_dec})
    for k, b in enumerate(present):
        rows = np.flatnonzero(band == k)
        idx = np.full(n_obj, -1); idx[comp[rows]] = rows - offset[b]
        obj[f'{b}_idx'] = idx
        has = idx >= 0
        member = cats[b].iloc[np.clip(idx, 0, None)]
        sep = np.degrees(2 * np.arcsin(np.linalg.norm(sky_xyz(member.ra.values, member.dec.values) - sky_xyz(obj_ra, obj_dec), axis=1) / 2)) * 3600
        obj[f'{b}_sep'] = np.where(has, sep, np.nan)
    for b in BANDS:
        if b not in cats:
            obj[f'{b}_idx'], obj[f'{b}_sep'] = -1, np.nan
    return obj


def mask_path(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> str:
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'mask_{quadrant_name(ccd, qid)}_{band}.npz')


def _pack_dist(dist: np.ndarray) -> np.ndarray:
    """A distance map in DIST_STEP_PX steps, rounded up and capped at DIST_CAP_PX, as uint8: ceil keeps every
    `distance > n` for whole-pixel n (NAN_RADIUS_PX, CLEAN_PX) exactly as the unquantised map would decide it."""
    return np.minimum(np.ceil(dist / DIST_STEP_PX), 255).astype(np.uint8)


def _unpack_dist(packed: np.ndarray) -> np.ndarray:
    return packed.astype(np.float32) * DIST_STEP_PX


def _save_mask(path: str, bad: np.ndarray, dist: np.ndarray) -> None:
    """The bit-packed bad-pixel mask and its distance-to-mask map (`_pack_dist`)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + '.part', bad=np.packbits(bad), shape=np.array(bad.shape), dist_q=_pack_dist(dist))
    os.replace(path + '.part.npz', path)


def quadrant_mask(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None):
    """(bad-pixel mask, distance of every pixel to the nearest masked one in px, in DIST_STEP_PX steps rounded up and
    capped at DIST_CAP_PX, WCS) of one quadrant's reference image in one band, as the loader defines bad (NaN, thin
    coverage). `band_catalog` caches both beside the field tables, so the coverage pass neither reloads the FITS
    files nor recomputes the distance transform; a cache from before the map carried it is completed here."""
    from astropy.wcs import WCS
    data_dir = data_dir or get_data_path()
    path = mask_path(field, ccd, qid, band, data_dir)
    ztf_dir = os.path.join(data_dir, 'ztf_data')
    if not has_quadrant_band(field, ccd, qid, band, data_dir):                 # band not imaged here: all bad, r-band WCS
        bad, dist, wcs = quadrant_mask(field, ccd, qid, 'r', data_dir)
        return np.ones_like(bad), np.zeros_like(dist), wcs
    if os.path.exists(path):
        z = np.load(path)
        shape = tuple(z['shape'])
        bad = np.unpackbits(z['bad'], count=shape[0] * shape[1]).reshape(shape).astype(bool)
        if 'dist_q' in z:
            dist = _unpack_dist(z['dist_q'])
        else:
            dist = distance_transform_edt(~bad); _save_mask(path, bad, dist); dist = _unpack_dist(_pack_dist(dist))
        header = fits.getheader(refimg_path(ztf_dir, field, ccd, qid, band))
        if 'RADECSYS' in header:
            header.setdefault('RADESYS', header['RADECSYS']); del header['RADECSYS']
        return bad, dist, WCS(header)
    im = load_refimg(refimg_path(ztf_dir, field, ccd, qid, band))
    dist = distance_transform_edt(~im.bad)
    _save_mask(path, im.bad, dist)
    return im.bad, _unpack_dist(_pack_dist(dist)), im.wcs


def _near_image(wcs, shape: Tuple[int, int], ra: np.ndarray, dec: np.ndarray, pad_deg: float = 0.02) -> np.ndarray:
    """Indices of the positions inside an image's sky box (a cheap prefilter before projecting)."""
    fp = wcs.calc_footprint(axes=(shape[1], shape[0]))                  # image corners, deg
    ra0, ra1, dec0, dec1 = fp[:, 0].min() - pad_deg, fp[:, 0].max() + pad_deg, fp[:, 1].min() - pad_deg, fp[:, 1].max() + pad_deg
    near = (dec >= dec0) & (dec <= dec1)
    if ra1 - ra0 <= 180:                                                 # a footprint across RA = 0 gets no RA prefilter
        near &= (ra >= ra0) & (ra <= ra1)
    return np.flatnonzero(near)


def _pixels(wcs, shape: Tuple[int, int], ra: np.ndarray, dec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(inside the image, nearest column, nearest row) for each position."""
    ny, nx = shape
    x, y = wcs.world_to_pixel_values(ra, dec)
    inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    return inside, np.clip(np.round(x).astype(int), 0, nx - 1), np.clip(np.round(y).astype(int), 0, ny - 1)


def catalog_m5(mag: np.ndarray, snr: np.ndarray, window: Tuple[float, float] = M5_SNR) -> float:
    """The catalog's 5-sigma depth: median calibrated magnitude of the sources with S/N in `window`; NaN without any."""
    lo, hi = window
    sel = (snr >= lo) & (snr <= hi) & np.isfinite(mag)
    return float(np.median(mag[sel])) if sel.any() else np.nan


def image_depth(header, mag: np.ndarray, snr: np.ndarray) -> Dict[str, float]:
    """What a reference image says about its own depth (DEPTH_COLS): the header's MAGLIM, GPCTSIG (robust pixel scatter)
    and MEDPUNC (median of the pipeline's pixel uncertainties), and `catalog_m5` of its calibrated catalog. NaN where
    missing. The filter turns these into the band's limit at any completeness."""
    key = lambda k: float(header[k]) if k in header else np.nan
    return {'maglim_header': key('MAGLIM'), 'gpctsig': key('GPCTSIG'), 'medpunc': key('MEDPUNC'), 'mag_5sigma': catalog_m5(mag, snr)}


def quadrant_depth(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> Dict[str, float]:
    """`image_depth` of one quadrant's reference image from its header and catalog; all NaN where the band has no image."""
    data_dir = data_dir or get_data_path()
    if not has_quadrant_band(field, ccd, qid, band, data_dir):
        return {c: np.nan for c in DEPTH_COLS}
    ztf_dir = os.path.join(data_dir, 'ztf_data')
    with fits.open(refimg_path(ztf_dir, field, ccd, qid, band, 'refpsfcat')) as hdul:
        mag = np.asarray(hdul[1].data['mag'], float) + float(hdul[0].header['MAGZP'])
        snr = np.asarray(hdul[1].data['snr'], float)
    return image_depth(fits.getheader(refimg_path(ztf_dir, field, ccd, qid, band)), mag, snr)


def _coverage_in_quadrant(args):
    """For the positions inside one quadrant-band image: (indices, on a valid pixel, distance to the nearest masked pixel
    in px, the image's `quadrant_depth`)."""
    field, ccd, qid, band, data_dir, ra, dec = args
    bad, dist, wcs = quadrant_mask(field, ccd, qid, band, data_dir)
    idx = _near_image(wcs, bad.shape, ra, dec)
    inside, xi, yi = _pixels(wcs, bad.shape, ra[idx], dec[idx])
    idx, xi, yi = idx[inside], xi[inside], yi[inside]
    return idx, ~bad[yi, xi], dist[yi, xi].astype(float), quadrant_depth(field, ccd, qid, band, data_dir)


def ztf_coverage(ra: np.ndarray, dec: np.ndarray, field: int, quadrants: Iterable[Tuple[int, int]], data_dir: Optional[str] = None,
                 n_jobs: int = 1) -> pd.DataFrame:
    """What ZTF has at each position, per band, from the one covering image chosen in this order: the position on a
    valid pixel, then at least CLEAN_PX from a masked pixel, then the deepest MAGLIM. Columns `{b}_covered` (some
    image has it on a valid pixel), `{b}_ccd`, `{b}_qid` (that image; -1 if none covers it), `{b}_nan_dist_px` (the
    distance to the nearest masked pixel in it, in DIST_STEP_PX steps rounded up, capped at DIST_CAP_PX; 0 if none covers it) and `{b}_maglim_header`, `{b}_gpctsig`, `{b}_medpunc`,
    `{b}_mag_5sigma` (its `quadrant_depth`; NaN if none), plus `on_image`: inside some image of some band at all. Quadrant-bands
    run in `n_jobs` processes."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    quadrants = list(quadrants)
    jobs = [(field, ccd, qid, b, data_dir, ra, dec) for b in BANDS for ccd, qid in quadrants]
    if n_jobs > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(n_jobs) as pool:
            hits = pool.map(_coverage_in_quadrant, jobs)
    else:
        hits = [_coverage_in_quadrant(j) for j in jobs]
    n = len(ra)
    out = {'on_image': np.zeros(n, bool)}
    for b in BANDS:
        score = np.full(n, -np.inf)
        ccd, qid = np.full(n, -1, np.int16), np.full(n, -1, np.int8)
        covered, dist, depth = np.zeros(n, bool), np.zeros(n), {c: np.full(n, np.nan) for c in DEPTH_COLS}
        for job, (idx, valid, d, dep) in zip(jobs, hits):
            if job[3] != b or len(idx) == 0:
                continue
            out['on_image'][idx] = True
            sc = valid * 1e4 + (valid & (d > CLEAN_PX)) * 1e2 + np.where(valid, np.nan_to_num(dep['maglim_header'], nan=0.0), d)   # covered > clean > deeper
            better = sc > score[idx]
            take = idx[better]
            score[take], ccd[take], qid[take] = sc[better], job[1], job[2]
            covered[take], dist[take] = valid[better], d[better]
            for c in DEPTH_COLS:
                depth[c][take] = dep[c]
        out.update({f'{b}_covered': covered, f'{b}_ccd': np.where(covered, ccd, -1).astype(np.int16), f'{b}_qid': np.where(covered, qid, -1).astype(np.int8),
                    f'{b}_nan_dist_px': np.where(covered, dist, 0.0).astype(np.float32),
                    **{f'{b}_{c}': np.where(covered, depth[c], np.nan).astype(np.float32) for c in DEPTH_COLS}})
    return pd.DataFrame(out)


def object_coverage(obj: pd.DataFrame, field: int, quadrants: Iterable[Tuple[int, int]], data_dir: Optional[str] = None,
                    n_jobs: int = 1) -> pd.DataFrame:
    """The ZTF objects with `ztf_coverage` at their positions: for a band without a detection this is where its limit
    comes from; a band without a detection is a non-detection only where `{b}_covered`."""
    cov = ztf_coverage(obj.ra.values, obj.dec.values, field, quadrants, data_dir, n_jobs)
    return pd.concat([obj.reset_index(drop=True), cov.drop(columns='on_image')], axis=1)


# ----------------------------------------------------------------------------------------------- PS1

def _quadrant_sky_grid(field: int, ccd: int, qid: int, data_dir: Optional[str], step_px: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Positions every `step_px` pixels across one quadrant's reference image (r band; the bands share a footprint)."""
    bad, _, wcs = quadrant_mask(field, ccd, qid, 'r', data_dir)
    yy, xx = np.mgrid[0:bad.shape[0]:step_px, 0:bad.shape[1]:step_px]
    ra, dec = wcs.pixel_to_world_values(xx.ravel(), yy.ravel())
    return np.asarray(ra), np.asarray(dec)


def ps1_neighbourhood(ra: np.ndarray, dec: np.ndarray, ps1: pd.DataFrame) -> pd.DataFrame:
    """What PS1's catalog says about its own coverage at each position, per band: `{b}_ps1_covered` (some PS1 object
    measured in b within PS1_COVERAGE_ARCMIN: the band's stack reaches the position) and `{b}_ps1_nframes_local` (the
    median `{b}nFrames` of the NFRAMES_NEIGHBOURS nearest PS1 objects with at least one frame, within
    NFRAMES_MAX_ARCSEC; NaN without any). `ps1` should be the untrimmed partition catalog, so positions near a field's
    edge see their neighbours outside it."""
    pos = sky_xyz(ra, dec)
    out = {}
    for b in BANDS:
        flux, err, frames = ps1[f'{b}PSFFlux'].values, ps1[f'{b}PSFFluxErr'].values, ps1_stack.count(ps1[f'{b}nFrames'].values)
        meas = np.isfinite(flux) & (err > 0)
        p = sky_xyz(ps1.ra.values, ps1.dec.values)
        out[f'{b}_ps1_covered'] = (np.isfinite(cKDTree(p[meas]).query(pos, k=1, distance_upper_bound=chord(PS1_COVERAGE_ARCMIN * 60))[0])
                                   if meas.any() else np.zeros(len(pos), bool))
        ok = frames >= 1
        local = np.full(len(pos), np.nan)
        if ok.any():
            k = min(NFRAMES_NEIGHBOURS, int(ok.sum()))
            d, i = cKDTree(p[ok]).query(pos, k=k, distance_upper_bound=chord(NFRAMES_MAX_ARCSEC))
            d, i = d.reshape(len(pos), -1), i.reshape(len(pos), -1)
            vals = np.where(np.isfinite(d), frames[ok][np.clip(i, 0, ok.sum() - 1)], np.nan)
            with warnings.catch_warnings():                                     # a position with no neighbour is an all-NaN row
                warnings.simplefilter('ignore', RuntimeWarning)
                local = np.nanmedian(vals, axis=1)
        out[f'{b}_ps1_nframes_local'] = local.astype(np.float32)
    return pd.DataFrame(out)


def ps1_partitions(field: int, quadrants: Iterable[Tuple[int, int]], data_dir: Optional[str] = None, stack: Optional[str] = None) -> pd.DataFrame:
    """The cleaned stack catalog of every PS1 partition under the field's reference images (`ps1_stack.objects`),
    untrimmed."""
    grid = [_quadrant_sky_grid(field, ccd, qid, data_dir) for ccd, qid in quadrants]
    return ps1_stack.objects(np.concatenate([g[0] for g in grid]), np.concatenate([g[1] for g in grid]), stack).reset_index(drop=True)


def ps1_field(field: int, quadrants: Iterable[Tuple[int, int]], data_dir: Optional[str] = None,
              stack: Optional[str] = None, n_jobs: int = 1, full: Optional[pd.DataFrame] = None,
              cov: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The field's PS1 objects: the cleaned stack catalog of every partition under its reference images
    (`ps1_partitions`, or `full`), restricted to objects inside some image, with `ztf_coverage` at their positions
    (what ZTF has there, per band; `cov` where the caller already swept the images for them) and `{b}_nframes_local`
    (`ps1_neighbourhood`; their own `{b}nFrames` where they have one). Objects on masked pixels (saturated stars)
    stay, so they can still serve as counterparts. Returns (the field's objects, the untrimmed partition catalog, for
    the neighbourhood of the ZTF objects)."""
    quadrants = list(quadrants)
    if full is None:
        full = ps1_partitions(field, quadrants, data_dir, stack)
    if cov is None:
        cov = ztf_coverage(full.ra.to_numpy(), full.dec.to_numpy(), field, quadrants, data_dir, n_jobs)
    near = ps1_neighbourhood(full.ra.to_numpy(), full.dec.to_numpy(), full)
    near = near[[f'{b}_ps1_nframes_local' for b in BANDS]].rename(columns=lambda c: c.replace('_ps1_', '_'))
    cat = pd.concat([full, cov.drop(columns='on_image'), near], axis=1)
    return cat[cov.on_image.values].sort_values('PanSTARR_ID').reset_index(drop=True), full


# ----------------------------------------------------------------------------------------------- merged table

def _julian_year(mjd: np.ndarray) -> np.ndarray:
    return 2000.0 + (np.asarray(mjd, float) - 51544.5) / 365.25


PS1_ENTRY_COLS = ('ra', 'dec', 'objid', 'qualityFlag', 'nStackDetections', 'nDetections', 'n_primary_rows', 'epoch')   # a PS1 row's own columns, carried as ps1_{c} and {b}_ps1_{c}


def merge_tables(bands: Dict[str, pd.DataFrame], obj: pd.DataFrame, ps1: pd.DataFrame, matches: pd.DataFrame,
                 kept: np.ndarray, seeded: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
    """One row per object: every ZTF object (with its PS1 match, if any) followed by every PS1 object no ZTF object draws on, both
    surveys' values side by side as measured or catalogued (no error floor; the filter applies it). Per band, the ZTF
    values come from the detection's row in `ztf_{b}`, and the image the band is judged in (`{b}_ccd`, `{b}_qid`,
    `{b}_ztf_nan_dist`, `{b}_ztf_maglim_header`, `{b}_ztf_gpctsig`, `{b}_ztf_medpunc`, `{b}_ztf_mag_5sigma`) is the detection's own, else
    the covering image `ztf_coverage` chose. Where the object has no detection in b but `kron_pass` seeded its
    position there (`seeded`), the Kron columns are that measurement and `{b}_ztf_kron_seeded` is True. The
    PS1 values of band b come from the PS1 row `match_ps1` gave that band (`{b}_ps1_idx`), and so do that row's own
    identity and quality (`{b}_ps1_objid`, `{b}_ps1_ra`, ...: PS1_ENTRY_COLS per band), so every band says which PS1
    entry it is; the object-level PS1 columns are the same from the object's PS1 row, `ps1_idx`. A PS1 row that is some
    object's row or supplies one of its bands is not a PS1-only object. -1 / NaN / 0 where a survey has nothing; where a PS1
    row has no value, its integer columns (flags, counts) keep PS1's MISSING, read through `ps1_stack.flag_set` /
    `ps1_stack.count`. `ztf_own_peak`: the ZTF
    object matches PS1 or the culling kept it (`kept`, from `kept_objects`); `ps1_epoch`: the Julian year of the PS1
    position, the mean of the g, r, i stack epochs (else of its single-epoch detections); the others are peaks on a brighter object's
    light, kept as rows so the filter can say what became of them. Columns: docs/object_columns.md."""
    obj_ps1 = np.full(len(obj), -1); obj_ps1[matches.ztf_obj.values] = matches.ps1.values
    sep = np.full(len(obj), np.nan); sep[matches.ztf_obj.values] = matches.sep_arcsec.values
    used = np.zeros(len(ps1), bool); used[matches.ps1.values] = True
    for b in BANDS:
        used[matches[f'{b}_ps1'].values[matches[f'{b}_ps1'].values >= 0]] = True
    ps1_only = np.flatnonzero(~used)
    n_z, n_p = len(obj), len(ps1_only)
    ps1_idx = np.concatenate([obj_ps1, ps1_only])
    has_ps1 = ps1_idx >= 0
    pi = np.where(has_ps1, ps1_idx, 0)
    from_ps1 = lambda values, fill: np.where(has_ps1, values[pi], fill)
    entry = {                                                             # what a PS1 row says about itself: (values, fill), per object and per band
        'ra': (ps1.ra.values, np.nan), 'dec': (ps1.dec.values, np.nan),
        'objid': (ps1.PanSTARR_ID.values.astype(np.int64), -1),
        'qualityFlag': (ps1.qualityFlag.fillna(0).values.astype(np.int64), 0),
        'nStackDetections': (ps1.nStackDetections.fillna(0).values.astype(np.int16), 0),
        'nDetections': (ps1.nDetections.fillna(0).values.astype(np.int32), 0),   # single-exposure detections, all PS1 filters
        'n_primary_rows': (ps1.n_primary_rows.fillna(0).values.astype(np.int16), 0),
        'epoch': (_julian_year(ps1[[f'{b}Epoch' for b in BANDS]].mean(axis=1).fillna(ps1.epochMean).values).astype(np.float32), np.float32(np.nan)),
    }
    assert tuple(entry) == PS1_ENTRY_COLS
    cols = {
        'ra': np.concatenate([obj.ra.values, ps1.ra.values[ps1_only]]),
        'dec': np.concatenate([obj.dec.values, ps1.dec.values[ps1_only]]),
        'ztf_idx': np.concatenate([np.arange(n_z), np.full(n_p, -1)]),
        'ps1_idx': ps1_idx,
        'match_sep_arcsec': np.concatenate([sep, np.full(n_p, np.nan)]).astype(np.float32),
        'ztf_own_peak': np.concatenate([kept | (obj_ps1 >= 0), np.ones(n_p, bool)]),
        **{f'ps1_{c}': from_ps1(values, fill) for c, (values, fill) in entry.items()},
    }
    nan_p = np.full(n_p, np.nan)
    for b in BANDS:
        cat = bands[b]; zi = obj[f'{b}_idx'].values; det = zi >= 0
        take = lambda col: np.concatenate([np.where(det, cat[col].values[np.clip(zi, 0, None)], np.nan), nan_p])
        sk = {c: np.full(n_z, np.nan) for c in ('zkron', 'zkron_err', 'zkron_masked', 'zkron_rap', 'zkron_basin_px')}   # the seeded Kron, by object
        if seeded is not None and len(seeded.get(b, ())):
            for c in sk:
                sk[c][seeded[b].index.values] = seeded[b][c].values.astype(float)
        kron_col = lambda col: np.concatenate([np.where(det, cat[col].values[np.clip(zi, 0, None)], sk[col]), nan_p])
        image = lambda col, obj_col, dtype: np.concatenate([
            np.where(det, cat[col].values[np.clip(zi, 0, None)], obj[obj_col].values), ps1[obj_col].values[ps1_only]]).astype(dtype)
        cols.update({
            f'{b}_ccd': image('ccd', f'{b}_ccd', np.int16), f'{b}_qid': image('qid', f'{b}_qid', np.int8),
            f'{b}_ztf_covered': np.concatenate([obj[f'{b}_covered'].values, ps1[f'{b}_covered'].values[ps1_only]]),
            f'{b}_ztf_nan_dist': image('nan_dist_px', f'{b}_nan_dist_px', np.float32),
            **{f'{b}_ztf_{c}': image(c, f'{b}_{c}', np.float32) for c in DEPTH_COLS},
            f'{b}_ztf_psf': take('mag'), f'{b}_ztf_psf_err': take('magerr'), f'{b}_ztf_snr': take('snr'),
            f'{b}_ztf_sharp': take('sharp').astype(np.float32), f'{b}_ztf_chi': take('chi').astype(np.float32),
            f'{b}_ztf_sky': take('sky').astype(np.float32),
            f'{b}_ztf_flags': np.nan_to_num(take('flags'), nan=0).astype(np.int16),
            f'{b}_ztf_kron': kron_col('zkron'), f'{b}_ztf_kron_err': kron_col('zkron_err'),
            f'{b}_ztf_kron_masked': kron_col('zkron_masked').astype(np.float32), f'{b}_ztf_kron_rap': kron_col('zkron_rap').astype(np.float32),
            f'{b}_ztf_basin_px': kron_col('zkron_basin_px').astype(np.float32),
            f'{b}_ztf_kron_seeded': np.concatenate([~det & np.isfinite(sk['zkron']), np.zeros(n_p, bool)]),
        })
        band_ps1 = np.full(n_z, -1); band_ps1[matches.ztf_obj.values] = matches[f'{b}_ps1'].values
        pb = np.concatenate([band_ps1, ps1_only])                         # the PS1 row band b comes from; a PS1-only object: its own
        from_ps1 = lambda values, fill, pb=pb: np.where(pb >= 0, values[np.clip(pb, 0, None)], fill)
        cols[f'{b}_ps1_idx'] = pb
        cols.update({f'{b}_ps1_{c}': from_ps1(values, fill) for c, (values, fill) in entry.items()})
        cols[f'{b}_ps1_nDetections_band'] = from_ps1(ps1[f'n{b}'].fillna(0).values.astype(np.int32), 0)   # that entry's single-exposure detections in band b
        cols[f'{b}_ps1_detected'] = from_ps1(ps1[f'{b}_detected'].values.astype(bool), False)
        for c in ('n_stack_det', 'n_single'):                              # that entry's detections in b, over all its rows and objIDs
            cols[f'{b}_ps1_{c}'] = from_ps1(ps1[f'{b}_{c}'].values.astype(np.int32), 0)
        for kind, col in (('psf_err', 'PSFMagErr'), ('kron_err', 'KronMagErr')):     # PS1 writes 1/(S/N): as magnitude errors, like ZTF's
            cols[f'{b}_ps1_{kind}'] = from_ps1(ps1_stack.mag_err(ps1[f'{b}{col}'].values), np.nan)
        for kind, col in (('psf', 'PSFMag'), ('kron', 'KronMag'),
                          ('flux', 'PSFFlux'), ('flux_err', 'PSFFluxErr'), ('kron_rad', 'KronRad'), ('psfQfPerfect', 'psfQfPerfect'), ('psfChiSq', 'psfChiSq'), ('sky', 'sky')):
            cols[f'{b}_ps1_{kind}'] = from_ps1(ps1[f'{b}{col}'].values, np.nan)
        for col in ('infoFlag', 'infoFlag2', 'infoFlag3'):                        # infoFlag3: STACK_PRIMARY, STACK_PHOT_SRC of the band's row
            cols[f'{b}_ps1_{col}'] = from_ps1(ps1[f'{b}{col}'].fillna(0).values.astype(np.int64), 0)
        cols[f'{b}_ps1_projcell'] = from_ps1(ps1[f'{b}_projcell'].fillna(-1).values.astype(np.int32), -1)
        cols[f'{b}_ps1_skycell'] = from_ps1(ps1[f'{b}_skycell'].fillna(-1).values.astype(np.int16), -1)
        cols[f'{b}_ps1_nFrames'] = from_ps1(ps1[f'{b}nFrames'].values.astype(float), np.nan).astype(np.float32)
        cols[f'{b}_ps1_nframes_local'] = np.concatenate([obj[f'{b}_ps1_nframes_local'].values, ps1[f'{b}_nframes_local'].values[ps1_only]]).astype(np.float32)
        cols[f'{b}_ps1_covered'] = np.concatenate([obj[f'{b}_ps1_covered'].values, np.ones(n_p, bool)])   # a PS1 object: PS1 reaches it
    cols['nearest_other_arcsec'] = nearest_other(pd.DataFrame({c: cols[c] for c in ('ra', 'dec', 'ztf_idx', 'ps1_idx', 'ps1_ra', 'ps1_dec')}))
    return pd.DataFrame(cols, copy=False)


NEAREST_MAX_ARCSEC = 60.0       # nearest_other_arcsec is NaN beyond this


def nearest_other(merged: pd.DataFrame, max_arcsec: float = NEAREST_MAX_ARCSEC) -> np.ndarray:
    """Exact angular distance (arcsec, float32) from each row of `merged` to the nearest other catalogued source: every
    ZTF object at its position and every PS1 object at its own position, matched or not, before any filtering; the
    row's own ZTF and PS1 entries are skipped. NaN beyond `max_arcsec`."""
    ztf_rows, ps1_rows = np.flatnonzero(merged.ztf_idx.values >= 0), np.flatnonzero(merged.ps1_idx.values >= 0)
    owner = np.r_[ztf_rows, ps1_rows]                                     # the row each entry belongs to
    entries = np.r_[sky_xyz(merged.ra.values[ztf_rows], merged.dec.values[ztf_rows]),
                    sky_xyz(merged.ps1_ra.values[ps1_rows], merged.ps1_dec.values[ps1_rows])]
    d, k = cKDTree(entries).query(sky_xyz(merged.ra.values, merged.dec.values), k=3, distance_upper_bound=chord(max_arcsec))
    own = owner[np.clip(k, 0, len(owner) - 1)] == np.arange(len(merged))[:, None]   # at most two entries are the row's own
    nearest = np.where(own | ~np.isfinite(d), np.inf, d).min(axis=1)
    return np.where(np.isfinite(nearest), chord_to_arcsec(np.where(np.isfinite(nearest), nearest, 0.0)), np.nan).astype(np.float32)


def _match_rounds(ra, dec, rounds, pra, pdec, radius_arcsec: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbours within the radius, in rounds: each group of rows (`rounds`) in turn against the PS1
    rows no earlier round took. (the PS1 row matched to each row, -1 if none; the separation in arcsec)."""
    idx = np.full(len(ra), -1); sep = np.full(len(ra), np.nan); taken = np.zeros(len(pra), bool)
    for rows in rounds:
        free = np.flatnonzero(~taken)
        j, s = mutual_nearest(ra[rows], dec[rows], pra[free], pdec[free], radius_arcsec)
        k = np.flatnonzero(j >= 0)
        idx[rows[k]] = free[j[k]]; sep[rows[k]] = s[k]; taken[free[j[k]]] = True
    return idx, sep


def match_ps1(bands: Dict[str, pd.DataFrame], obj: pd.DataFrame, ps1: pd.DataFrame, radius_arcsec: float = MATCH_ARCSEC,
              kept: Optional[np.ndarray] = None) -> pd.DataFrame:
    """The ZTF-PS1 match, band by band, one row per matched ZTF object: `ztf_obj` (row in the ZTF objects table), `ps1`
    (the object's PS1 row), `sep_arcsec`, and `{b}_ps1` (the PS1 row its band b values come from, -1 if none).

    PS1 detects per band and can list one source as several entries with different bands in each, so a PS1 entry is
    not matched whole. In each band the ZTF objects are matched to the PS1 rows DETECTED in that band (not forced),
    mutual nearest within the radius, measured from the object's own detection in the band (its position where it has
    none). Objects with a detection in the band go first, then those without; within each, the objects the culling kept
    (`kept`, from `kept_objects`) go first. The object's PS1 row is the one it matched in the most bands (the nearest on
    a tie). A band it matched nothing in takes that row's values (a forced measurement, as a rule), unless the row's
    detection there is matched to another ZTF object: then the band has no PS1 values, so a fragment does not inherit
    the main object's detections. An object matched in no band falls back to the PS1 rows with no g, r, i detection
    (forced only), matched as objects. The two source tables are left as they are."""
    n = len(obj); kept = np.ones(n, bool) if kept is None else np.asarray(kept, bool)
    detected = {b: ps1[f'{b}_detected'].values.astype(bool) for b in BANDS}
    row = np.full((n, len(BANDS)), -1); sep = np.full((n, len(BANDS)), np.nan)
    for k, b in enumerate(BANDS):
        zi = obj[f'{b}_idx'].values; has = zi >= 0
        ra, dec = obj.ra.values.copy(), obj.dec.values.copy()
        ra[has], dec[has] = bands[b].ra.values[zi[has]], bands[b].dec.values[zi[has]]
        det = np.flatnonzero(detected[b])
        rounds = [np.flatnonzero(m) for m in (has & kept, has & ~kept, ~has & kept, ~has & ~kept)]
        j, sep[:, k] = _match_rounds(ra, dec, rounds, ps1.ra.values[det], ps1.dec.values[det], radius_arcsec)
        row[j >= 0, k] = det[j[j >= 0]]
    n_same = (row[:, :, None] == row[:, None, :]).sum(axis=2) * (row >= 0)        # bands matched to the same PS1 row
    best = np.argmax(n_same - np.nan_to_num(sep, nan=radius_arcsec) / (2 * radius_arcsec), axis=1)
    main, main_sep = row[np.arange(n), best].copy(), sep[np.arange(n), best].copy()   # -1 where no band matched
    forced_only = np.flatnonzero(~np.logical_or.reduce(list(detected.values())))
    none = main < 0
    j, s = _match_rounds(obj.ra.values, obj.dec.values, [np.flatnonzero(none & kept), np.flatnonzero(none & ~kept)],
                         ps1.ra.values[forced_only], ps1.dec.values[forced_only], radius_arcsec)
    main[j >= 0] = forced_only[j[j >= 0]]; main_sep[j >= 0] = s[j >= 0]
    for k in range(len(BANDS)):                                # an unmatched band: the object's PS1 row, if no other object holds its detection
        matched = row[:, k] >= 0
        holder = np.full(len(ps1), -1); holder[row[matched, k]] = np.flatnonzero(matched)
        free = (main >= 0) & ~matched & (holder[np.clip(main, 0, None)] < 0)
        row[free, k] = main[free]
    z = np.flatnonzero(main >= 0)
    return pd.DataFrame({'ztf_obj': z, 'ps1': main[z], 'sep_arcsec': main_sep[z], **{f'{b}_ps1': row[z, k] for k, b in enumerate(BANDS)}})


# ----------------------------------------------------------------------------------------------- Kron

def bright_star_table(field: int, ref: pd.DataFrame, data_dir: Optional[str] = None) -> pd.DataFrame:
    """The field's bright Gaia stars (the filter's mask stars: `filter_field.bright_stars`) with their mask radii, the
    seeds of the stars' basins (`kron.segment`)."""
    from Source_Analysis import filter_field as ff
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
    key = _digest(stars[['ra', 'dec', 'radius_arcsec']].values)
    if os.path.exists(path) and not overwrite:
        old = pd.read_parquet(path)
        if old.attrs.get('key') == key or ('key' in old and old.key.iloc[0] == key):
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
    """One quadrant and band: the segmentation seeded at `seeds`, at the extra positions (`extra_ra`, `extra_dec`: objects
    with no detection in this image) and at the stars (`kron.segment`), then Kron photometry of every detection it does
    not absorb into another's basin and of every extra position, and each one's basin area. A detection below
    SEED_SNR_MIN is left out altogether, as psphot would never have made it a source: no basin, no Kron (`zkron_culled`),
    its light left to whatever basin it lies in. Returns (the catalog's rows, the extra positions' rows). Cached, keyed
    by its inputs."""
    field, ccd, qid, band, data_dir, seeds, extra_ra, extra_dec, stars, overwrite = args
    path = _kron_cache(field, ccd, qid, band, data_dir, 'kron')
    key = _digest(seeds, stars[['ra', 'dec', 'radius_arcsec']].values, extra_ra, extra_dec, np.array([SEED_SNR_MIN]))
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
    area = np.bincount(fr.segmap.ravel()); got['zkron_basin_px'] = np.nan         # the basin at the detection's position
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
    """psphot's culling of every detection, per quadrant and band, with only the `stars` as fixed seeds (no objects, no
    PS1 match yet): kept if it is its own peak, culled if it sits on a brighter one's light. Returns, per band, True for
    the band-table rows kept, and the same per image over its catalog rows (the order of `_image_rows`)."""
    images, rows = _image_rows(field, bands, data_dir)
    kept = _pool_map(n_jobs)(_cull_job, [(field, ccd, qid, b, data_dir, stars, overwrite) for b, ccd, qid in images])
    return _band_rows(bands, images, rows, kept), kept


def kron_pass(field: int, bands: Dict[str, pd.DataFrame], obj: pd.DataFrame, matches: pd.DataFrame, stars: pd.DataFrame,
              kept: Dict[str, np.ndarray], kept_images: List[np.ndarray], data_dir: Optional[str] = None, n_jobs: int = 1,
              overwrite: bool = False) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Kron photometry (KRON_COLS, KRON_EXTRA) on the band tables: on each reference image, the segmentation
    (`kron.segment`) seeded at every detection of an object that matches PS1 or that the culling keeps (`kept_objects`
    of `kept`, from `cull_detections`), and at the stars' cores; every other detection is culled (absorbed into the
    basin it lies in: `zkron_culled`, no Kron). Each image's own catalog seeds it, duplicates in the overlap strips
    included (`kept_images` for a row with no object); the band tables take the row they kept. A detection below
    SEED_SNR_MIN gets no basin (`_kron_job`). An object matched to PS1 (`matches`) with a detection at S/N >=
    SEED_SNR_MIN also seeds a basin at its position in each band image that covers it (`{b}_ccd`, `{b}_qid`) but
    holds no detection of it: PS1 says a source is there and ZTF confidently detected it in another band, so its light
    in this band is measured rather than left inside a neighbour's basin. Returns (the band tables with the Kron columns, per
    band the seeded objects' Kron rows indexed by object row)."""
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


# ----------------------------------------------------------------------------------------------- driver

def build_field(field: int, quadrants: Sequence[Tuple[int, int]], data_dir: Optional[str] = None, overwrite: bool = False, n_jobs: int = 1):
    """Steps 1 to 5 for one field. Writes ztf_<b>.parquet, ztf.parquet, ps1.parquet and merged.parquet under the field
    directory and returns (bands, ztf, ps1, merged). The Kron pass reads the field's Gaia table (`filter_field.gaia_field`). Each table holds only its own data plus the row indices of the
    tables it was made from (`{b}_idx` on ztf, `ztf_idx` / `ps1_idx` on merged)."""
    out = field_dir(field, data_dir)
    os.makedirs(out, exist_ok=True)
    bands = {b: field_band(field, quadrants, b, data_dir, n_jobs=n_jobs, overwrite=overwrite) for b in BANDS}
    stars = bright_star_table(field, pd.concat([bands[b][['ra', 'dec']] for b in BANDS]), data_dir)
    kept, kept_images = cull_detections(field, bands, stars, data_dir, n_jobs=n_jobs, overwrite=overwrite)
    obj = merge_bands(bands, kept=kept)
    full = ps1_partitions(field, quadrants, data_dir)
    cov = ztf_coverage(np.r_[obj.ra.values, full.ra.values], np.r_[obj.dec.values, full.dec.values], field, quadrants, data_dir, n_jobs)   # one sweep over the images for both
    obj = pd.concat([obj.reset_index(drop=True), cov.iloc[:len(obj)].drop(columns='on_image').reset_index(drop=True)], axis=1)
    ps1, ps1_full = ps1_field(field, quadrants, data_dir, n_jobs=n_jobs, full=full, cov=cov.iloc[len(obj):].reset_index(drop=True))
    obj = pd.concat([obj, ps1_neighbourhood(obj.ra.values, obj.dec.values, ps1_full)], axis=1)   # what PS1 has at each ZTF object
    kept_obj = kept_objects(obj, kept)
    matches = match_ps1(bands, obj, ps1, kept=kept_obj)
    bands, seeded = kron_pass(field, bands, obj, matches, stars, kept, kept_images, data_dir, n_jobs=n_jobs, overwrite=overwrite)
    for b, cat in bands.items():
        cat.to_parquet(os.path.join(out, f'ztf_{b}.parquet'))
    merged = merge_tables(bands, obj, ps1, matches, kept_obj, seeded)
    obj.to_parquet(os.path.join(out, 'ztf.parquet'))
    ps1.to_parquet(os.path.join(out, 'ps1.parquet'))
    merged.to_parquet(os.path.join(out, 'merged.parquet'))
    for stale in ('ztf_objects.parquet', 'matches.parquet'):                           # the layout before merged.parquet
        if os.path.exists(os.path.join(out, stale)):
            os.remove(os.path.join(out, stale))
    return bands, obj, ps1, merged


if __name__ == '__main__':                                 # python -m Extracting.field_tables 860 --n-jobs 8
    ap = argparse.ArgumentParser(description='Build one field\'s source tables from its reference products and the PS1 mirror.')
    ap.add_argument('field', type=int)
    ap.add_argument('--n-jobs', type=int, default=1)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--data-dir', default=None)
    a = ap.parse_args()
    quads = field_quadrants(a.field, a.data_dir)
    print(f'field {a.field}: {len(quads)} quadrants', flush=True)
    bands, obj, ps1, merged = build_field(a.field, quads, a.data_dir, overwrite=a.overwrite, n_jobs=a.n_jobs)
    print(f'done: ' + ', '.join(f'{b} {len(c):,}' for b, c in bands.items()) + f'; ZTF objects {len(obj):,}; PS1 {len(ps1):,}; '
          f'matched {int(((merged.ztf_idx >= 0) & (merged.ps1_idx >= 0)).sum()):,}; merged rows {len(merged):,}', flush=True)
