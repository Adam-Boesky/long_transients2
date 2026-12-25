"""Mirror the part of Gaia DR4 `gaia_source` that covers the footprint, from ESA's bulk-download Parquet files.

Only COLUMNS are kept. One output file per source file, under <data>/gaia_dr4/:

    dataset/region=<code>/GaiaSource_<code>_*.parquet     the rows, tiled as ESA tiles them
    manifest.csv                                          what has been mirrored: path, region, rows, bytes

ESA tiles the table by nested HEALPix cells of varying depth: a region's code is its base cell as one hex digit
(0-B) followed by one base-4 digit per level. A file is mirrored if its cell comes within REACH_DEG of the centre of a
footprint image. A file on disk that already holds every one of COLUMNS is skipped, so a rerun resumes; one mirrored
before a column was added to COLUMNS gets only the new columns fetched and appended.

    python -m Downloading.gaia                    # mirror the whole footprint
    python -m Downloading.gaia --fields 860       # only the files these fields need
    python -m Downloading.gaia --status           # how much is needed, how much is on disk
    python -m Downloading.gaia --nss              # fetch nss_patch.parquet (once; `read_box` needs it)

DR4's `gaia_source` has no parallax or proper motion for ~3.5 million binaries (a bug in its generation: ESA's DR4
known issues, "Missing proper motion and parallax for nearly 3 million binary sources"); the values are in the
non-single-star tables. `fetch_nss_patch` saves them as <data>/gaia_dr4/nss_patch.parquet and `read_box` fills them in.
"""
import argparse
import csv
import glob
import io
import os
import sys
import time
import urllib.request
from typing import List, Optional

import numpy as np
import pandas as pd
import requests

from Downloading import footprint
from Extracting.utils import get_data_path

BULK = 'https://gaia-dr4.eu-1.cdn77-storage.com/Gaia/gdr4/GaiaSource/'
COLUMNS = ['source_id', 'ra', 'dec', 'ref_epoch', 'parallax', 'parallax_error', 'parallax_over_error',
           'pm', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'pmra_pmdec_corr', 'astrometric_params', 'ruwe', 'astrometric_excess_noise',
           'visibility_periods_used', 'unreliable_astrometry', 'unreliable_g_photometry', 'blended',
           'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag',
           'classprob_dsc_combmod_quasar', 'classprob_dsc_combmod_galaxy', 'classprob_dsc_combmod_star']
REACH_DEG = 0.85                # from an image centre: half a quadrant's diagonal (~0.45) plus the bright-star pad (0.4)
BOX_PAD_DEG = 0.4               # the build's pad, in RA and Dec degrees, around a field's objects (Extracting.gaia.GAIA_PAD_DEG)
SAMPLE_DEG = 0.1                # sampling step within that reach; the smallest region cell is ~0.9 deg across
MANIFEST_COLUMNS = ['path', 'region', 'rows', 'source_bytes', 'bytes']
RETRY_WAITS_S = (30, 120, 600, 1800)    # a failed file is tried again after each of these; ESA's server answers 503 in bursts
BLOCK_BYTES = 8 * 2 ** 20       # a remote file is read in ranges of this size
TAP = 'https://gea.esac.esa.int/tap-server/tap/'
NSS_COLUMNS = ['parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec', 'pmdec_error']
# (table, its solution types whose astrometry gaia_source lacks, RA slices: an anonymous job returns at most 3 million rows)
NSS_TABLES = [('nss_acceleration_astro', ('JerkColour',), 4), ('nss_two_body_orbit', ('OrbitalPoorlyConstrained', 'AstroSpectroSB2'), 1)]


def out_dir() -> str:
    return os.path.join(get_data_path(), 'gaia_dr4')


def healpix_nested(order: int, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Nested HEALPix pixel index at `order` for positions in degrees (Gorski et al. 2005, section 4.1)."""
    nside = 1 << order
    z = np.sin(np.radians(dec)); phi = (np.radians(ra) / (np.pi / 2)) % 4.0      # phi in units of pi/2
    face, ix, iy = (np.zeros(len(z), np.int64) for _ in range(3))
    equatorial = np.abs(z) <= 2.0 / 3.0
    jp = np.floor(nside * (0.5 + phi[equatorial]) - nside * z[equatorial] * 0.75).astype(np.int64)
    jm = np.floor(nside * (0.5 + phi[equatorial]) + nside * z[equatorial] * 0.75).astype(np.int64)
    fp, fm = jp // nside, jm // nside
    face[equatorial] = np.where(fp == fm, (fp & 3) | 4, np.where(fp < fm, fp & 3, (fm & 3) + 8))
    ix[equatorial], iy[equatorial] = jm & (nside - 1), nside - (jp & (nside - 1)) - 1
    polar = ~equatorial
    quadrant = np.minimum(3, np.floor(phi[polar]).astype(np.int64)); t = phi[polar] - quadrant
    width = nside * np.sqrt(3.0 * (1.0 - np.abs(z[polar])))
    jp = np.minimum(np.floor(t * width).astype(np.int64), nside - 1)
    jm = np.minimum(np.floor((1.0 - t) * width).astype(np.int64), nside - 1)
    north = z[polar] >= 0
    face[polar] = np.where(north, quadrant, quadrant + 8)
    ix[polar], iy[polar] = np.where(north, nside - jm - 1, jp), np.where(north, nside - jp - 1, jm)
    pixel = np.zeros(len(z), np.int64)
    for bit in range(order):                                                      # interleave the bits of ix and iy
        pixel |= ((ix >> bit) & 1) << (2 * bit) | ((iy >> bit) & 1) << (2 * bit + 1)
    return face * nside * nside + pixel


def region_codes(order: int, pixel: np.ndarray) -> List[str]:
    """ESA's region names for nested pixels at `order`."""
    base, rest = pixel // 4 ** order, pixel % 4 ** order
    return ['0123456789AB'[b] + ''.join(str((r >> (2 * (order - 1 - level))) & 3) for level in range(order))
            for b, r in zip(base, rest)]


def source_files() -> pd.DataFrame:
    """ESA's file list: path under BULK, bytes, region code."""
    text = urllib.request.urlopen(BULK + '_data_file_sizes.txt', timeout=120).read().decode()
    files = pd.read_csv(io.StringIO(text), sep='\t', header=None, names=['path', 'source_bytes'])
    files['path'] = files.path.str.replace('./', '', n=1, regex=False)
    files['region'] = files.path.str.extract(r'region=([0-9A-Z]+)')
    return files


def covering_regions(ra: np.ndarray, dec: np.ndarray, regions) -> set:
    """The region codes, out of `regions`, whose cells contain any of the positions (sample them at SAMPLE_DEG)."""
    regions = set(regions); hit = set()
    for order in sorted({len(code) - 1 for code in regions}):
        hit.update(code for code in region_codes(order, np.unique(healpix_nested(order, ra, dec))) if code in regions)
    return hit


def box_samples(ra0: float, ra1: float, dec0: float, dec1: float) -> tuple:
    """Positions every SAMPLE_DEG over a sky box (ra0 < 0 for a box across RA = 0)."""
    ra, dec = [], []
    for d in np.clip(np.arange(dec0, dec1 + SAMPLE_DEG, SAMPLE_DEG), -90, 90):
        step = SAMPLE_DEG / max(np.cos(np.radians(d)), 0.02)
        row = np.append(np.arange(ra0, ra1, step), ra1)
        ra.append(row % 360); dec.append(np.full(len(row), d))
    return np.concatenate(ra), np.concatenate(dec)


def field_box_samples(centres: pd.DataFrame) -> tuple:
    """Positions over each field's padded RA/Dec bounding box, the box the build reads (`Extracting.gaia.field_box`):
    at the footprint's edge its corners reach regions no image is near."""
    ra, dec = [], []
    for _, c in centres.reset_index().groupby('field'):
        r = np.where(c.ra > 180, c.ra - 360, c.ra) if c.ra.max() - c.ra.min() > 180 else c.ra.values   # across RA = 0
        d0, d1 = max(c.dec.min() - REACH_DEG, -90), min(c.dec.max() + REACH_DEG, 90)
        pad = BOX_PAD_DEG + REACH_DEG / max(np.cos(np.radians(max(abs(d0), abs(d1)))), 0.02)   # generous: an image's corner, then the pad
        a, d = box_samples(r.min() - pad, r.max() + pad, d0, d1)
        ra.append(a); dec.append(d)
    return np.concatenate(ra), np.concatenate(dec)


def needed_files(quadrants: pd.DataFrame, files: pd.DataFrame) -> pd.DataFrame:
    """The source files whose region comes within REACH_DEG of a footprint image's centre, or into a field's box
    (`field_box_samples`)."""
    centres = quadrants.groupby(['field', 'ccdid', 'qid'])[['ra', 'dec']].mean()
    offsets = np.arange(-REACH_DEG, REACH_DEG + SAMPLE_DEG / 2, SAMPLE_DEG)
    dec = np.clip(centres.dec.values[:, None, None] + offsets[None, :, None], -90, 90)
    ra = centres.ra.values[:, None, None] + offsets[None, None, :] / np.maximum(np.cos(np.radians(dec)), 0.02)
    box_ra, box_dec = field_box_samples(centres)
    ra, dec = np.r_[(ra % 360).ravel(), box_ra], np.r_[np.broadcast_to(dec, ra.shape).ravel(), box_dec]
    return files[files.region.isin(covering_regions(ra, dec, files.region))].reset_index(drop=True)


def read_box(ra0: float, ra1: float, dec0: float, dec1: float, out: Optional[str] = None) -> pd.DataFrame:
    """Every mirrored source in a sky box (ra0 < 0 for a box across RA = 0), all COLUMNS. Raises if a region the box
    needs is not on disk, so a partial mirror never passes for a complete one."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    out = out or out_dir()
    present = {os.path.basename(d).split('=', 1)[1]: d for d in glob.glob(os.path.join(out, 'dataset', 'region=*'))}
    if not present:
        raise FileNotFoundError(f'no Gaia DR4 mirror under {out} (python -m Downloading.gaia)')
    # ESA's regions partition the sky: a position lies in the region whose code is a prefix of its finest-depth cell.
    lengths = sorted({len(c) for c in present})
    ra, dec = box_samples(ra0, ra1, dec0, dec1)
    hit = set()
    for cell in set(region_codes(lengths[-1] - 1, healpix_nested(lengths[-1] - 1, ra, dec))):
        region = next((cell[:n] for n in lengths if cell[:n] in present), None)
        if region is None:
            raise FileNotFoundError(f'the Gaia DR4 mirror under {out} lacks part of the box '
                                    f'{ra0:.2f}-{ra1:.2f}, {dec0:.2f}-{dec1:.2f} (cell {cell})')
        hit.add(region)
    files = sorted(f for code in hit for f in glob.glob(os.path.join(present[code], '*.parquet')))
    in_ra = (pc.field('ra') >= ra0 + 360) | (pc.field('ra') <= ra1) if ra0 < 0 else (pc.field('ra') >= ra0) & (pc.field('ra') <= ra1)
    table = ds.dataset(files, format='parquet').to_table(columns=COLUMNS, filter=in_ra & (pc.field('dec') >= dec0) & (pc.field('dec') <= dec1))
    return fill_nss(table.to_pandas(), pd.read_parquet(nss_patch_path(out)))


def nss_patch_path(out: str) -> str:
    return os.path.join(out, 'nss_patch.parquet')


def fill_nss(tab: pd.DataFrame, patch: pd.DataFrame) -> pd.DataFrame:
    """`tab` with the parallax and proper motion gaia_source lacks filled in from `patch` (`fetch_nss_patch`), by
    source_id. Raises if a source with more than a position (astrometric_params != 3) is still without them."""
    empty = tab.pmra.isna().values & tab.source_id.isin(patch.source_id).values
    rows = patch.set_index('source_id').loc[tab.source_id.values[empty]]
    for col in NSS_COLUMNS:
        tab.loc[empty, col] = rows[col].values.astype(tab[col].dtype)
    tab.loc[empty, 'pm'] = np.hypot(rows.pmra.values, rows.pmdec.values).astype(tab.pm.dtype)
    tab.loc[empty, 'parallax_over_error'] = (rows.parallax.values / rows.parallax_error.values).astype(tab.parallax_over_error.dtype)
    left = int((tab.pmra.isna() & (tab.astrometric_params != 3)).sum())
    if left:
        raise ValueError(f'{left} Gaia sources with a full astrometric solution have no proper motion after the NSS patch')
    return tab


def tap_csv(query: str) -> pd.DataFrame:
    """The result of an ADQL query on ESA's Gaia archive, run as an asynchronous job."""
    job = requests.post(TAP + 'async', data={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'PHASE': 'RUN', 'MAXREC': 3000000, 'QUERY': query}, timeout=120).url
    while (phase := requests.get(job + '/phase', timeout=120).text.strip()) in ('PENDING', 'QUEUED', 'EXECUTING'):
        time.sleep(10)
    if phase != 'COMPLETED':
        raise RuntimeError(f'Gaia archive job {job} ended {phase}: {query}')
    return pd.read_csv(io.BytesIO(requests.get(job + '/results/result', timeout=3600).content))


def fetch_nss_patch(out: str) -> pd.DataFrame:
    """Download the astrometry of every source in NSS_TABLES and save it (`nss_patch_path`): source_id and NSS_COLUMNS."""
    parts = []
    for table, types, slices in NSS_TABLES:
        where = ' or '.join(f"solution_type = '{t}'" for t in types)
        expected = int(tap_csv(f'select count(*) as n from gaiadr4.{table} where {where}').n[0])
        edges = np.linspace(0, 360, slices + 1)
        got = [tap_csv(f"select source_id, {', '.join(NSS_COLUMNS)} from gaiadr4.{table} where ({where}) and ra >= {a} and ra < {b}")
               for a, b in zip(edges[:-1], edges[1:])]
        if sum(map(len, got)) != expected:
            raise RuntimeError(f'{table}: {sum(map(len, got))} rows downloaded, the archive counts {expected}')
        print(f'{table}: {expected:,} rows', flush=True)
        parts += got
    patch = pd.concat(parts, ignore_index=True)
    if patch.source_id.duplicated().any() or patch[NSS_COLUMNS].isna().any().any():
        raise RuntimeError('the NSS patch has a repeated source or an empty value')
    patch.to_parquet(nss_patch_path(out) + '.part'); os.replace(nss_patch_path(out) + '.part', nss_patch_path(out))
    return patch


class RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a file behind a URL, fetched in ranges of BLOCK_BYTES as they are asked for: what
    lets Parquet read a few columns of a remote file without downloading the rest."""

    def __init__(self, session: requests.Session, url: str):
        self.session, self.url, self.position, self.blocks = session, url, 0, {}
        head = session.head(url, timeout=60); head.raise_for_status()
        self.size = int(head.headers['Content-Length'])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        return self.position

    def block(self, index: int) -> bytes:
        if index not in self.blocks:
            first = index * BLOCK_BYTES; last = min(first + BLOCK_BYTES, self.size) - 1
            reply = self.session.get(self.url, headers={'Range': f'bytes={first}-{last}'}, timeout=300); reply.raise_for_status()
            self.blocks = {index: reply.content}                                  # reads move forward: keep only the latest
        return self.blocks[index]

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.position + size, self.size)
        parts = []
        while self.position < end:
            index, start = divmod(self.position, BLOCK_BYTES)
            piece = self.block(index)[start:start + end - self.position]
            parts.append(piece); self.position += len(piece)
        return b''.join(parts)


def local_path(out: str, path: str) -> str:
    """Where a source file's mirror lives: <out>/dataset/region=<code>/<name>."""
    return os.path.join(out, 'dataset', path.split('/')[1], os.path.basename(path))


def missing_columns(out: str, path: str) -> List[str]:
    """The COLUMNS a source file's mirror does not hold yet (all of them if there is no mirror)."""
    import pyarrow.parquet as pq
    target = local_path(out, path)
    have = set(pq.read_schema(target).names) if os.path.exists(target) else set()
    return [c for c in COLUMNS if c not in have]


def mirror_file(session: requests.Session, path: str, out: str) -> tuple:
    """Fetch the COLUMNS one source file's mirror lacks and write the mirror with all COLUMNS; (rows, bytes written).
    The row count is checked against the source's, and against the mirror's when columns are appended to it."""
    import pyarrow.parquet as pq
    target = local_path(out, path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    wanted = missing_columns(out, path)
    source = pq.ParquetFile(RemoteFile(session, BULK + path))
    fetched = source.read(columns=wanted)
    if fetched.num_rows != source.metadata.num_rows:
        raise IOError(f'{path}: read {fetched.num_rows} of {source.metadata.num_rows} rows')
    table = fetched
    if len(wanted) < len(COLUMNS):                                                # append to the columns already mirrored
        table = pq.read_table(target)
        if table.num_rows != fetched.num_rows:
            raise IOError(f'{path}: the mirror has {table.num_rows} rows, the source {fetched.num_rows}')
        for name in wanted:
            table = table.append_column(name, fetched[name])
    pq.write_table(table.select(COLUMNS), target + '.part', compression='zstd')
    os.replace(target + '.part', target)
    return table.num_rows, os.path.getsize(target)


def mirrored(out: str) -> pd.DataFrame:
    """The manifest: one row per file mirrored, the latest if a file was mirrored again."""
    path = os.path.join(out, 'manifest.csv')
    if not os.path.exists(path):
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.read_csv(path).drop_duplicates('path', keep='last')


def mirror_patiently(session: requests.Session, path: str, out: str) -> Optional[tuple]:
    """`mirror_file`, tried again after each of RETRY_WAITS_S; None if it still fails."""
    for wait in (*RETRY_WAITS_S, None):
        try:
            return mirror_file(session, path, out)
        except Exception as error:
            print(f'failed {path}: {error}' + (f'; again in {wait} s' if wait else '; giving up on it for this run'), flush=True)
            if wait is None:
                return None
            time.sleep(wait)


def mirror(files: pd.DataFrame, out: str) -> int:
    """Mirror the files whose mirror lacks any of COLUMNS; returns how many could not be fetched (a rerun takes those up)."""
    os.makedirs(out, exist_ok=True)
    manifest = os.path.join(out, 'manifest.csv'); new_manifest = not os.path.exists(manifest)
    todo = files[[bool(missing_columns(out, p)) for p in files.path]]
    session = requests.Session(); start = time.time(); failed = 0
    with open(manifest, 'a', newline='') as handle:
        writer = csv.writer(handle)
        if new_manifest:
            writer.writerow(MANIFEST_COLUMNS)
        for count, row in enumerate(todo.itertuples(), 1):
            result = mirror_patiently(session, row.path, out)
            if result is None:
                failed += 1
            else:
                writer.writerow([row.path, row.region, *result[:1], row.source_bytes, result[1]]); handle.flush()
            if count % 20 == 0 or count == len(todo):
                print(f'{count}/{len(todo)} files, {failed} failed, {(time.time() - start) / 60:.1f} min', flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fields', nargs='*', type=int, help='only the files these fields need')
    parser.add_argument('--status', action='store_true', help='report and exit')
    parser.add_argument('--nss', action='store_true', help='fetch the NSS astrometry patch and exit')
    args = parser.parse_args()
    if args.nss:
        os.makedirs(out_dir(), exist_ok=True)
        fetch_nss_patch(out_dir())
        return
    files = needed_files(footprint.load(args.fields), source_files())
    complete = sum(not missing_columns(out_dir(), p) for p in files.path)
    print(f'{len(files)} files needed ({files.source_bytes.sum() / 1e9:.0f} GB at the source); '
          f'{complete} complete (all {len(COLUMNS)} columns) in {out_dir()}', flush=True)
    if not args.status and mirror(files, out_dir()):
        sys.exit(1)                                                               # some files are still missing: run again


if __name__ == '__main__':
    main()
