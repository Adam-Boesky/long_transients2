"""The survey footprint: every ZTF deep reference image we use, one row per (field, CCD, quadrant, band).

A field is in the footprint if it is on ZTF's main grid, its centre is at least GALACTIC_B_MIN degrees from the
Galactic plane and north of DEC_MIN (PS1's southern limit), and IRSA has a deep reference image of it. Every deep reference image of such a field is listed
(`quadrants.csv`), and every download in this package follows that list.

    python -m Downloading.footprint            # rebuild quadrants.csv from IRSA's current listing; says what changed
    python -m Downloading.footprint --fields   # print the footprint's fields, for a job array
"""
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

IRSA_DEEP_SEARCH = 'https://irsa.ipac.caltech.edu/ibe/search/ztf/products/deep'
QUADRANTS = Path(__file__).with_name('quadrants.csv')
COLUMNS = ['field', 'ccdid', 'qid', 'filtercode', 'nframes', 'maglimit', 'ra', 'dec']   # ra, dec: the image centre (deg)
GALACTIC_B_MIN = 15.0           # deg: a field's centre is at least this far from the Galactic plane
DEC_MIN = -30.0                 # deg: a field's centre is north of this, where PS1 has data


def irsa_deep_listing() -> pd.DataFrame:
    """Every deep reference image IRSA serves (COLUMNS), all fields."""
    url = f'{IRSA_DEEP_SEARCH}?WHERE=field>0&ct=csv&COLUMNS={",".join(COLUMNS)}'
    return pd.read_csv(url)


def eligible_fields(b_min: float = GALACTIC_B_MIN, dec_min: float = DEC_MIN) -> np.ndarray:
    """ZTF main-grid fields whose centre has |b| >= b_min and Dec > dec_min."""
    import ztffields
    return np.asarray(ztffields.get_fieldid(galb_range=[[-90, -b_min], [b_min, 90]], dec_range=[dec_min, 90], grid='main'))


def select(listing: pd.DataFrame, fields: Iterable[int]) -> pd.DataFrame:
    """The listing's images of the given fields, in the order the downloads walk them (a field completes together)."""
    q = listing[listing.field.isin(list(fields))].sort_values(['field', 'ccdid', 'qid', 'filtercode'])
    return q.round({'maglimit': 2, 'ra': 5, 'dec': 5}).reset_index(drop=True)[COLUMNS]


def load(fields: Optional[Iterable[int]] = None) -> pd.DataFrame:
    """The footprint (COLUMNS plus `band`: g, r or i), optionally only some fields."""
    q = pd.read_csv(QUADRANTS)
    q['band'] = q.filtercode.str[1]
    return q[q.field.isin(list(fields))].reset_index(drop=True) if fields is not None else q


def summary(q: pd.DataFrame) -> str:
    bands = q.groupby('field').filtercode.agg(lambda codes: ''.join(sorted({c[1] for c in codes})))
    return f'{q.field.nunique()} fields, {len(q):,} images; fields by bands: {bands.value_counts().to_dict()}'


def main():
    import sys
    if sys.argv[1:] == ['--fields']:
        print(*sorted(load().field.unique()))
        return
    new = select(irsa_deep_listing(), eligible_fields())
    print('footprint:', summary(new))
    if QUADRANTS.exists():
        key = ['field', 'ccdid', 'qid', 'filtercode']
        old = pd.read_csv(QUADRANTS)
        both = old[key].merge(new[key], how='outer', indicator=True)
        print(f'against the list on disk ({summary(old)}): {(both._merge == "right_only").sum():,} images added, '
              f'{(both._merge == "left_only").sum():,} removed; '
              f'{len(set(new.field) - set(old.field))} fields added, {len(set(old.field) - set(new.field))} removed')
    new.to_csv(QUADRANTS, index=False)
    print(f'wrote {QUADRANTS}')


if __name__ == '__main__':
    main()
