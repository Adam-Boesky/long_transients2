"""Where every band and every object leaves the filter (`Tally`). The filters themselves are in `Filtering.filters`;
`Filtering.filter_field.filter_prepared` applies them.
"""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from Extracting.ps1_stack import BANDS
from Extracting.utils import attach_columns
from Filtering.filters import CATALOG, GROUPS, Step

KEPT = 'kept'                                       # `{b}_dropped_by` of a band no step dropped


class Tally:
    """Where every band and every object leaves the filter. Steps are applied in order (`apply`): a band that fails
    one is dropped for good, and an object leaves once fewer than two of its bands remain, taking them with it."""

    def __init__(self, n: int):
        self.catalog: Optional[np.ndarray] = None                            # each object's catalog, set once they are sorted (`assign_catalogs`)
        self.steps: List[dict] = []                                          # per applied step: its catalog, group, label and what it leaves
        self.bands = {b: np.ones(n, bool) for b in BANDS}                    # the bands still in
        self.band_step = {b: np.full(n, -1, np.int16) for b in BANDS}        # the step that dropped each band (-1: still in)
        self.object_step = np.full(n, -1, np.int16)                          # the step at which each object left (-1: still in)

    def apply(self, steps: List[Step], catalog: Optional[int] = None) -> None:
        """Apply `steps` in order to every object, or with `catalog` to that catalog's objects only."""
        rows = np.ones(len(self.object_step), bool) if catalog is None else self.catalog == catalog
        for step in steps:
            assert step.group in GROUPS, step.group
            k = len(self.steps)
            for b in BANDS:
                self.bands[b] &= ~rows | (step.passes[b] if isinstance(step.passes, dict) else step.passes)
            objects = sum(self.bands[b].astype(int) for b in BANDS) >= 2
            for b in BANDS:
                self.bands[b] &= objects
                self.band_step[b][(self.band_step[b] < 0) & ~self.bands[b]] = k
            self.object_step[(self.object_step < 0) & ~objects] = k
            self.steps.append({'catalog': CATALOG.get(catalog, 'all'), 'group': step.group, 'step': step.label,
                               'objects': int((objects & rows).sum()), **{b: int((self.bands[b] & rows).sum()) for b in BANDS}})

    def table(self) -> pd.DataFrame:
        """The objects and the bands of each kind left after every step: the shared steps ('all'), then each catalog's,
        in the order applied."""
        t = pd.DataFrame(self.steps, columns=['catalog', 'group', 'step', 'objects', *BANDS])
        order = {name: i for i, name in enumerate(['all', *CATALOG.values()])}
        return t.iloc[np.argsort(t.catalog.map(order).values, kind='stable')].reset_index(drop=True)

    def annotate(self, src: pd.DataFrame) -> pd.DataFrame:
        """Adds each object's record: `{b}_dropped_by`, the step that dropped the band (KEPT if none), and `outcome`:
        'candidate' if the object is still in, else 'dropped: <the step at which it left>'."""
        labels = np.array([s['step'] for s in self.steps] + [KEPT], dtype=object)       # KEPT last: where -1 indexes
        cols = {f'{b}_dropped_by': pd.Categorical(labels[self.band_step[b]]) for b in BANDS}
        cols['outcome'] = pd.Categorical(np.where(self.object_step < 0, 'candidate', 'dropped: ' + labels[self.object_step]))
        return attach_columns(src, cols)

    def candidates(self, src: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """The objects still in, per catalog name, with `n_big_dmag_bands`: how many of their bands are."""
        n_bands = sum(self.bands[b].astype(int) for b in BANDS)
        still_in = self.object_step < 0
        return {name: src[still_in & (self.catalog == c)].assign(catalog=name, n_big_dmag_bands=n_bands[still_in & (self.catalog == c)])
                for c, name in CATALOG.items()}
