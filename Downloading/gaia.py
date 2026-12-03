"""Mirror the part of Gaia DR4 `gaia_source` that covers the footprint, from ESA's bulk-download Parquet files.

Only COLUMNS are kept. One output file per source file, under <data>/gaia_dr4/:

    dataset/region=<code>/GaiaSource_<code>_*.parquet     the rows, tiled as ESA tiles them
    manifest.csv                                          what has been mirrored: path, region, rows, bytes

ESA tiles the table by nested HEALPix cells of varying depth: a region's code is its base cell as one hex digit
(0-B) followed by one base-4 digit per level. A file is mirrored if its cell comes within REACH_DEG of the centre of a
footprint image. Files already in the manifest are skipped, so a rerun resumes.

    python -m Downloading.gaia                    # mirror the whole footprint
    python -m Downloading.gaia --fields 860       # only the files these fields need
    python -m Downloading.gaia --status           # how much is needed, how much is on disk
"""
import argparse
import csv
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
           'pm', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'astrometric_params', 'ruwe', 'astrometric_excess_noise',
           'visibility_periods_used', 'unreliable_astrometry', 'unreliable_g_photometry', 'blended',
           'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag',
           'classprob_dsc_combmod_quasar', 'classprob_dsc_combmod_galaxy', 'classprob_dsc_combmod_star']
REACH_DEG = 0.85                # from an image centre: half a quadrant's diagonal (~0.45) plus the bright-star pad (0.4)
SAMPLE_DEG = 0.1                # sampling step within that reach; the smallest region cell is ~0.9 deg across
RETRY_WAITS_S = (30, 120, 600, 1800)    # a failed file is tried again after each of these; ESA's server answers 503 in bursts
BLOCK_BYTES = 8 * 2 ** 20       # a remote file is read in ranges of this size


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


def needed_files(quadrants: pd.DataFrame, files: pd.DataFrame) -> pd.DataFrame:
    """The source files whose region comes within REACH_DEG of a footprint image's centre."""
    centres = quadrants.groupby(['field', 'ccdid', 'qid'])[['ra', 'dec']].mean()
    offsets = np.arange(-REACH_DEG, REACH_DEG + SAMPLE_DEG / 2, SAMPLE_DEG)
    dec = np.clip(centres.dec.values[:, None, None] + offsets[None, :, None], -90, 90)
    ra = centres.ra.values[:, None, None] + offsets[None, None, :] / np.maximum(np.cos(np.radians(dec)), 0.02)
    ra, dec = (ra % 360).ravel(), np.broadcast_to(dec, ra.shape).ravel()
    regions = set(files.region); wanted = set()
    for order in sorted({len(code) - 1 for code in regions}):
        cells = np.unique(healpix_nested(order, ra, dec))
        wanted.update(code for code in region_codes(order, cells) if code in regions)
    return files[files.region.isin(wanted)].reset_index(drop=True)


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


def mirror_file(session: requests.Session, path: str, out: str) -> tuple:
    """Copy COLUMNS of one source file into `out`; (rows, bytes written). The row count is checked against the source's."""
    import pyarrow.parquet as pq
    target = os.path.join(out, 'dataset', path.split('/')[1], os.path.basename(path))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    source = pq.ParquetFile(RemoteFile(session, BULK + path))
    table = source.read(columns=COLUMNS)
    if table.num_rows != source.metadata.num_rows:
        raise IOError(f'{path}: read {table.num_rows} of {source.metadata.num_rows} rows')
    pq.write_table(table, target + '.part', compression='zstd')
    os.replace(target + '.part', target)
    return table.num_rows, os.path.getsize(target)


def mirrored(out: str) -> pd.DataFrame:
    path = os.path.join(out, 'manifest.csv')
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=['path', 'region', 'rows', 'source_bytes', 'bytes'])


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
    """Mirror the files not yet in the manifest; returns how many could not be fetched (a rerun takes those up)."""
    os.makedirs(out, exist_ok=True)
    done = mirrored(out)
    todo = files[~files.path.isin(done.path)]
    session = requests.Session(); start = time.time(); failed = 0
    with open(os.path.join(out, 'manifest.csv'), 'a', newline='') as handle:
        writer = csv.writer(handle)
        if done.empty:
            writer.writerow(done.columns)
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
    args = parser.parse_args()
    files = needed_files(footprint.load(args.fields), source_files())
    done = mirrored(out_dir()); have = files.path.isin(done.path)
    print(f'{len(files)} files needed ({files.source_bytes.sum() / 1e9:.0f} GB at the source, all columns); '
          f'{have.sum()} mirrored ({done[done.path.isin(files.path)].bytes.sum() / 1e9:.1f} GB on disk) in {out_dir()}', flush=True)
    if not args.status and mirror(files, out_dir()):
        sys.exit(1)                                                               # some files are still missing: run again


if __name__ == '__main__':
    main()
