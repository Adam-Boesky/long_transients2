"""One class per source, pooled from every catalogue's verdict.

Ported from `Notebooks/demographics.ipynb` ("Unified Classification") so the
website and the paper figure cannot drift apart: the notebook should import
`unified_classes` from here rather than keep its own copy.

Five catalogues vote and `_reconcile` picks one group. Only a catalogue's own
verdict is a vote: a colour cut is not one, so WISE does not vote (the site has a
separate W1 - W2 filter for that). With no votes a source is `X-Ray` if eROSITA
detected it, else `Unclassified` if some catalogue saw it and `Unmatched` if none did.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

#: The groups, in the notebook's wedge order. `X-Ray` is an eROSITA source no catalogue has typed.
GROUPS = ('AGN', 'Galaxy', 'Transient', 'Star', 'X-Ray', 'Multiple Classes',
          'Unclassified', 'Unmatched')

# Spectroscopic classes that map onto a group; anything else says nothing.
# QSO_BAL comes from SDSS's visual-inspection VAC, which sdss_class prefers.
_SPEC = {'QSO': 'AGN', 'QSO_BAL': 'AGN', 'GALAXY': 'Galaxy', 'STAR': 'Star'}
_SPEC_CATALOGS = ('SDSS', 'DESI')
# TNS types that name the host rather than a transient.
_TNS_AGN = {'AGN', 'QSO'}
_AGN_TYPES = {'generic_agn', 'type1', 'type2', 'blazar'}
_AGN_DB_LABELS = {'star': 'Star', 'galaxy': 'Galaxy'}
# "some catalogue saw it", which separates Unclassified from Unmatched.
_MATCH_COLS = ('tns_matched', 'agn_db_matched', 'sdss_matched',
               'desi_matched', 'simbad_matched')

#: Read when present; a release built without the eROSITA cross-match has no X-Ray group.
XRAY_COLUMN = 'erosita_matched'

#: Every column the vote reads.
INPUT_COLUMNS = (
    'tns_matched', 'tns_designation', 'tns_type',
    'agn_db_matched', 'agn_db_best_class_all',
    'sdss_matched', 'sdss_classes', 'desi_matched', 'desi_spectypes',
    'simbad_matched', 'simbad_otype_path', 'simbad_is_candidate',
)


def _s(col) -> np.ndarray:
    return np.asarray(pd.Series(col).fillna('').astype(str))


def _b(col) -> np.ndarray:
    return np.asarray(pd.Series(col).fillna(False).astype(bool))


def simbad_group(path: str) -> str:
    """The group a SIMBAD otype path ('G > AGN > QSO', '* > SN*') belongs to."""
    levels = [p.strip() for p in path.split('>')]
    if 'AGN' in levels:
        return 'AGN'
    if levels[0] == 'G':
        return 'Galaxy'
    if 'SN*' in levels or levels[0] == 'ev':
        return 'Transient'
    if levels[0] == '*':
        return 'Star'
    return ''


def agn_db_groups(entry: str) -> set[str]:
    """What AGN-DB's per-catalogue class list votes for.

    'unknown' and 'lens_system' state no class, so neither votes.
    """
    claims = (set(json.loads(entry)) if entry.startswith('[')
              else ({entry} if entry else set()))
    out = set()
    for c in claims:
        if c in _AGN_TYPES:
            out.add('AGN')
        elif c in _AGN_DB_LABELS:
            out.add(_AGN_DB_LABELS[c])
    return out


def _reconcile(votes: dict[str, set[str]]) -> str:
    """One group from one source's {catalogue: groups}, or '' if nobody voted.

    In order: a Transient wins, because a transient at an AGN or in a galaxy
    is the interesting part. Spectra outrank a generic 'star' -- SIMBAD's
    plain Star is often an unresolved point source and AGN-DB's a flag. AGN
    beats Galaxy, because SDSS/DESI call any AGN without broad lines GALAXY,
    unless the spectra themselves disagree, which is a real conflict.
    """
    groups = set().union(*votes.values()) if votes else set()
    spec = set().union(*(votes.get(c, set()) for c in _SPEC_CATALOGS)) if votes else set()
    if 'Transient' in groups:
        return 'Transient'
    if spec and 'Star' not in spec:
        groups.discard('Star')
    if {'AGN', 'Galaxy'} <= groups and not {'AGN', 'Galaxy'} <= spec:
        groups.discard('Galaxy')
    if not groups:
        return ''
    return next(iter(groups)) if len(groups) == 1 else 'Multiple Classes'


def unified_classes(data) -> np.ndarray:
    """One group per row, as an array of strings. Never empty: see GROUPS."""
    n = len(data[next(iter(INPUT_COLUMNS))])
    votes: list[dict[str, set[str]]] = [{} for _ in range(n)]

    def vote(i: int, catalog: str, group: str) -> None:
        votes[i].setdefault(catalog, set()).add(group)

    # TNS: a designation means somebody reported a transient here, unless TNS
    # typed it as an AGN or QSO, which names what is there.
    tns_type = _s(data['tns_type'])
    for i in np.flatnonzero(_s(data['tns_designation']) != ''):
        vote(i, 'TNS', 'AGN' if tns_type[i] in _TNS_AGN else 'Transient')

    # Each contributing catalogue votes separately, so a source can disagree
    # with itself.
    agn_cls = _s(data['agn_db_best_class_all'])
    for i in np.flatnonzero(_b(data['agn_db_matched'])):
        for g in agn_db_groups(agn_cls[i]):
            vote(i, 'AGN-DB', g)

    # SDSS and DESI hold every class their spectra of the source give (a JSON
    # list), so spectra that disagree each vote. A spectrum with a redshift
    # warning votes like any other; the site marks those classes instead.
    for catalog, prefix, column in (('SDSS', 'sdss', 'sdss_classes'), ('DESI', 'desi', 'desi_spectypes')):
        classes = _s(data[column])
        for i in np.flatnonzero(_b(data[f'{prefix}_matched'])):
            for c in (json.loads(classes[i]) if classes[i] else []):
                if c in _SPEC:
                    vote(i, catalog, _SPEC[c])

    # Candidates ('AG?', 'Q?') do not vote.
    path = _s(data['simbad_otype_path'])
    candidate = _b(data['simbad_is_candidate'])
    for i in np.flatnonzero(_b(data['simbad_matched']) & ~candidate):
        if group := simbad_group(path[i]):
            vote(i, 'SIMBAD', group)

    seen = np.logical_or.reduce([_b(data[c]) for c in _MATCH_COLS])
    xray = _b(data[XRAY_COLUMN]) if XRAY_COLUMN in data else np.zeros(n, dtype=bool)
    return np.array([_reconcile(v) or ('X-Ray' if x else 'Unclassified' if s else 'Unmatched')
                     for v, x, s in zip(votes, xray, seen)], dtype=object)
