"""Small helpers shared by the extraction, the filter and the site: data paths, credentials, FITS checks, the
image flux <-> AB magnitude conversion and ECSV/HDF5 table loading."""
import os
import pathlib
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from astropy.table import MaskedColumn, Table


def at(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """`values[idx]`, with idx < 0 (masked by every caller) read as row 0; zeros from an empty `values`."""
    return values[np.clip(idx, 0, None)] if len(values) else np.zeros(len(idx), values.dtype)


def sky_xyz(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Unit vectors (N, 3) of positions in degrees, as astropy's `SkyCoord.cartesian`: KD-trees on these give exact
    angular neighbours at any declination."""
    r, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]


def chord(arcsec):
    """The unit-vector (chord) distance of an angle in arcsec, for `sky_xyz` trees."""
    return 2.0 * np.sin(np.radians(np.asarray(arcsec, float) / 3600.0) / 2.0)


def chord_to_arcsec(c):
    """The angle in arcsec of a chord distance between `sky_xyz` unit vectors."""
    return np.degrees(2.0 * np.arcsin(np.clip(np.asarray(c, float), 0.0, 2.0) / 2.0)) * 3600.0


def get_credentials(fname: str) -> Union[Tuple[str, str], str]:
    """Retrieves credentials from a specified file in my ~/vault/directory."""
    key_location = os.path.join(pathlib.Path.home(), f'vault/{fname}')
    return np.genfromtxt(key_location, dtype = 'str')

def img_flux_to_ab_mag(flux: np.ndarray, zero_point: Union[float, np.ndarray], fluxerr: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Convert image flux to AB magnitude.

    Parameters:
    flux (np.ndarray): The flux values of the image.
    zero_point (float or np.ndarray): The zero point for the magnitude calculation; one value, or one per flux.
    fluxerr (Optional[np.ndarray]): The flux error values of the image, by default None.

    Returns:
        1. The AB magnitudes corresponding to the input fluxes.
        2. If `fluxerr` is provided, the AB magnitude error.
    """
    mag = np.full_like(flux, np.nan, dtype=np.float64)
    positive_flux = flux > 0
    mag[positive_flux] = -2.5 * np.log10(flux[positive_flux]) + np.broadcast_to(zero_point, np.shape(flux))[positive_flux]

    if fluxerr is not None:
        magerr = np.full_like(flux, np.nan, dtype=np.float64)
        magerr[positive_flux] = 2.5 * fluxerr[positive_flux] / (np.log(10) * flux[positive_flux])
        return mag, magerr

    return mag

def on_cluster() -> bool:
    """Check if the code is running on the cluster."""
    return os.path.exists('/n/home04')

def get_data_path() -> str:
    """Get the path to the data directory."""
    if on_cluster():
        return '/n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2'
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Data')  # <repo>/Data

# Columns that are logically integers but may arrive as nullable floats (None/NaN fill).
# These must be cast to masked int64 before writing to avoid float rounding of large IDs.
_INT64_COLUMNS = frozenset({'PSTARR_PanSTARR_ID', 'PanSTARR_ID', 'qualityFlag', 'primaryDetection'})

def prepare_table_for_write(table: Table) -> Table:
    """Return a copy of *table* with columns cast for safe serialization.

    Two fixes are applied:
    - Byte-string columns (dtype kind 'S' or object-of-bytes) are converted to str
      so ECSV writers don't choke on them.
    - Columns in ``_INT64_COLUMNS`` that arrived as nullable floats (None / NaN fill)
      are cast to masked int64, preserving integer precision for large IDs like
      PanSTARRS objIDs that would otherwise be rounded.
    """
    table = table.copy()
    for colname in table.colnames:
        col = table[colname]
        # Convert integer ID columns
        if colname in _INT64_COLUMNS:
            data = np.array(col)
            mask = np.array([v is None or (isinstance(v, float) and np.isnan(v)) for v in data])
            values = np.array(
                [v if not (v is None or (isinstance(v, float) and np.isnan(v))) else -1 for v in data],
                dtype=np.int64,
            )
            table[colname] = MaskedColumn(values, mask=mask)
        # Bytes or any remaining object dtype -> str (HDF5 has no object equivalent)
        elif col.dtype.kind == 'S' or col.dtype.kind == 'O':
            table[colname] = col.astype(str)
    return table

def load_ecsv(fpath: str, careful_load: bool = True) -> Table:
    """Load a ecsv file as an astropy table. If you want speed and are okay with roundoff, careful_load can be False."""
    # If the file is a hdf5 file, load it directly
    if fpath.endswith('.hdf5'):
        return Table.read(fpath, path='data')

    # Try getting the hdf5 version if it exists
    if fpath.endswith('.ecsv'):
        hdf5_version_fpath = f'{fpath[:-5]}.hdf5'
        if os.path.exists(hdf5_version_fpath):
            print(f'hdf5 version of {fpath.split("/")[-1]} found, loading instead of ecsv...')
            return Table.read(hdf5_version_fpath, path='data')

    if careful_load:
        return Table.read(fpath, format='ascii.ecsv')
    return Table.from_pandas(pd.read_csv(fpath, comment='#', delimiter=' '))


# ----------------------------------------------------------------------------------------------- tables

def attach_columns(src: pd.DataFrame, cols: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Add many columns in one concat (column-by-column inserts fragment a frame of millions of rows)."""
    old = [c for c in cols if c in src.columns]
    if old:
        src = src.drop(columns=old)
    return pd.concat([src, pd.DataFrame(cols, index=src.index, copy=False)], axis=1, copy=False)


# ----------------------------------------------------------------------------------------------- per-image jobs and caches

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


def _digest(*arrays) -> str:
    import hashlib
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
