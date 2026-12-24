"""The ZTF side of a field's tables: per-quadrant DAOPhot catalogs, merged across quadrants (`field_band`) and bands
(`merge_bands`) into objects, and each reference image's mask, depth and coverage. Built by
`Extracting.field_tables.build_field`.
"""
import glob
import os
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from . import kron
from .images import load_refimg
from .ps1_stack import BANDS
from .utils import at, chord, get_data_path, sky_xyz
from .ztf_products import product_dir, refimg_path

MATCH_ARCSEC = 1.5                 # band-to-band and ZTF-PS1 match radius; 1" split sources whose centroids differ by 1-1.5"
DEDUPE_ARCSEC = 1.0                # two rows of one band this close, in overlapping images, are one detection
SEED_SNR_MIN = 5.0                 # below this PSF S/N a detection gets no Kron basin and seeds none (psphot: S/N >= 5)
MIN_KEPT_BANDS = 2                 # the culling keeps an object whose peak survives in this many bands (psphotStack: >= 2)
REF_SIZE_PX = 3200                 # reference-image side (Explanatory Supplement section 7.2)
CLEAN_PX = 5                       # a position this far from a masked pixel counts as clean when choosing among covering images
DIST_STEP_PX = 0.25                # the cached distance-to-mask map is uint8 in these steps, rounded up, so `d > n` for whole n is exact
DIST_CAP_PX = 255 * DIST_STEP_PX   # ... and capped here (63.75 px; the filter asks about 5 px)
M5_SNR = (4.5, 5.5)                # the catalog's 5-sigma depth: median mag of sources with S/N in this window (Masci et al. 2019; the
                                   # reference pipeline's own MAGLIM medians over 3.0-5.5 and lands ~0.35 mag fainter)
DEPTH_COLS = ('maglim_header', 'gpctsig', 'medpunc', 'mag_5sigma')   # per image: header MAGLIM, GPCTSIG, MEDPUNC, and the catalog's 5-sigma depth
PSF_COLS = {'ra': 'ra', 'dec': 'dec', 'xpos': 'x', 'ypos': 'y', 'mag': 'mag', 'sigmag': 'magerr', 'snr': 'snr', 'chi': 'chi', 'sharp': 'sharp', 'flags': 'flags'}
KRON_COLS = {'mag': 'kron_mag', 'magerr': 'kron_magerr', 'r1': 'kron_radius_arcsec', 'r_ap': 'kron_aperture_arcsec', 'sky_radius': 'kron_sky_radius_arcsec',
             'masked_frac': 'kron_masked_frac', 'flag': 'kron_flag'}   # `kron.kron_photometry`'s columns -> the band tables'
KRON_EXTRA = ('kron_floor_arcsec', 'kron_basin_px')   # per detection: the Kron moment floor and its basin's area (px)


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
    """Residual sky at each (1-based) pixel position, Jy/arcsec^2: the background model (`kron.background`) minus its
    median over the unmasked pixels. Positive on large-scale excess light (halos, bright-star wings)."""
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


def empty_band() -> pd.DataFrame:
    """A band catalog with no rows, in `band_catalog`'s columns."""
    dtypes = {**{c: float for c in (*PSF_COLS.values(), 'magzp', 'nan_dist_px', *DEPTH_COLS)},
              'flags': int, 'ccd': int, 'qid': int, 'qrow': int, 'sky': np.float32, 'n_duplicates_dropped': int}
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in dtypes.items()})


def field_band(field: int, quadrants: Iterable[Tuple[int, int]], band: str, data_dir: Optional[str] = None, n_jobs: int = 1, **kw) -> pd.DataFrame:
    """The deduplicated per-band catalog of a field; the per-quadrant catalogs are built in `n_jobs` processes.
    Quadrants without this band's products (bands do not share a footprint) are skipped; with none, the catalog is empty."""
    jobs = [(field, ccd, qid, band, data_dir, kw) for ccd, qid in quadrants if has_quadrant_band(field, ccd, qid, band, data_dir)]
    if not jobs:                                           # ZTF has no reference in this band anywhere in the field
        return empty_band()
    if n_jobs > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(n_jobs) as pool:
            cats = pool.map(_band_catalog_job, jobs)
    else:
        cats = [_band_catalog_job(j) for j in jobs]
    return dedupe_band(pd.concat(cats, ignore_index=True))


# ----------------------------------------------------------------------------------------------- objects, masks, depth and coverage

def _link_bands(ra, dec, band, nodes, radius_arcsec: float) -> Tuple[int, np.ndarray]:
    """(number of groups, group of each node). Mutual-nearest pairs between bands within the radius are the edges of a
    graph whose connected components are the groups; a component with two nodes of one band loses its longest edge
    until none does."""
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
    """ZTF objects from the band tables, at most one row per band each, independent of band order (`_link_bands`). With
    `kept` (the rows the culling keeps, from `cull_detections`): kept rows are linked first, then a culled row joins
    the object within the radius that lacks its band, then the leftover culled rows are linked among themselves.

    Position: S/N-weighted mean of the detections. Columns: ra, dec, `{b}_idx` (band-table row, -1 if absent),
    `{b}_sep` (arcsec from the object position)."""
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
        member = sky_xyz(at(cats[b].ra.values, idx), at(cats[b].dec.values, idx))
        sep = np.degrees(2 * np.arcsin(np.linalg.norm(member - sky_xyz(obj_ra, obj_dec), axis=1) / 2)) * 3600
        obj[f'{b}_sep'] = np.where(has, sep, np.nan)
    for b in BANDS:
        if b not in cats:
            obj[f'{b}_idx'], obj[f'{b}_sep'] = -1, np.nan
    return obj


def mask_path(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None) -> str:
    return os.path.join(field_dir(field, data_dir), 'quadrants', f'mask_{quadrant_name(ccd, qid)}_{band}.npz')


def _pack_dist(dist: np.ndarray) -> np.ndarray:
    """A distance map in DIST_STEP_PX steps, rounded up and capped at DIST_CAP_PX, as uint8: ceil keeps every
    `distance > n` for whole-pixel n (`Cuts.nan_radius_px`, CLEAN_PX) exactly as the unquantised map would decide it."""
    return np.minimum(np.ceil(dist / DIST_STEP_PX), 255).astype(np.uint8)


def _unpack_dist(packed: np.ndarray) -> np.ndarray:
    return packed.astype(np.float32) * DIST_STEP_PX


def _save_mask(path: str, bad: np.ndarray, dist: np.ndarray) -> None:
    """The bit-packed bad-pixel mask and its distance-to-mask map (`_pack_dist`)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + '.part', bad=np.packbits(bad), shape=np.array(bad.shape), dist_q=_pack_dist(dist))
    os.replace(path + '.part.npz', path)


def quadrant_mask(field: int, ccd: int, qid: int, band: str, data_dir: Optional[str] = None):
    """(bad-pixel mask, distance to the nearest masked pixel, WCS) of one reference image. The distance is in px, in
    DIST_STEP_PX steps rounded up, capped at DIST_CAP_PX. Cached by `band_catalog`; a cache without the distance map
    is completed here."""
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
    """An image's depth measures (DEPTH_COLS): the header's MAGLIM, GPCTSIG and MEDPUNC, and `catalog_m5` of its
    catalog. NaN where missing."""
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
    """What ZTF has at each position, per band, from the one covering image chosen by: on a valid pixel, then at least
    CLEAN_PX from a masked pixel, then the deepest MAGLIM.

    Columns: `{b}_covered`, `{b}_ccd`, `{b}_qid` (-1 if none), `{b}_nan_dist_px` (0 if none), the DEPTH_COLS as
    `{b}_<col>` (NaN if none), and `on_image` (inside some image of any band)."""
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


def _quadrant_sky_grid(field: int, ccd: int, qid: int, data_dir: Optional[str], step_px: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Positions every `step_px` pixels across one quadrant's reference image, its last row and column included (r
    band: the band whose footprint the PS1 step uses)."""
    bad, _, wcs = quadrant_mask(field, ccd, qid, 'r', data_dir)
    yy, xx = np.meshgrid(np.r_[0:bad.shape[0] - 1:step_px, bad.shape[0] - 1], np.r_[0:bad.shape[1] - 1:step_px, bad.shape[1] - 1], indexing='ij')
    ra, dec = wcs.pixel_to_world_values(xx.ravel(), yy.ravel())
    return np.asarray(ra), np.asarray(dec)


def detector_orientation(field_id: int, ra: np.ndarray, dec: np.ndarray, data_dir: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(column_pa, bleed_arm) at each position, from the reference quadrant it lies deepest inside. `column_pa`:
    position angle (deg, N through E) of the detector columns. `bleed_arm`: the SPIKE_PA arm a bleed trail runs along
    (0 on quadrants 1-2, 180 on 3-4). Raises without reference images."""
    from astropy.coordinates import position_angle
    from astropy.io import fits
    from astropy.wcs import WCS
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    files = {}
    for path in sorted(glob.glob(os.path.join(data_dir or get_data_path(), 'ztf_data', f'field{int(field_id):06d}', '*_refimg.fits'))):
        files.setdefault(tuple(os.path.basename(path).split('_')[3:5]), path)        # one band per (ccd, quadrant)
    if not files:
        raise FileNotFoundError(f'field {field_id}: no ZTF reference images to orient the spike strips')
    if not len(ra):
        return np.zeros(0), np.zeros(0)
    wcs = [WCS(fits.getheader(p)) for p in files.values()]
    bleed = np.array([0.0 if quadrant in ('q1', 'q2') else 180.0 for _, quadrant in files])
    depth = np.empty((len(wcs), len(ra)))
    for k, w in enumerate(wcs):
        x, y = w.world_to_pixel_values(ra, dec); ny, nx = w.array_shape
        depth[k] = np.minimum.reduce([x, y, nx - 1 - x, ny - 1 - y])
    which = np.argmax(depth, axis=0)
    out = np.zeros(len(ra))
    for k in np.unique(which):
        i = which == k
        x, y = wcs[k].world_to_pixel_values(ra[i], dec[i])
        ra1, dec1 = wcs[k].pixel_to_world_values(x, y + 50)
        out[i] = np.degrees(np.asarray(position_angle(np.radians(ra[i]), np.radians(dec[i]), np.radians(ra1), np.radians(dec1)), float))
    return (out + 180) % 360 - 180, bleed[which]
