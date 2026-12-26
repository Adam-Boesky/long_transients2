"""Pre-render a catalog's postage stamps into the on-disk cache, in the background.

One job per catalog (in_both, in_ztf, in_pstarr), started and stopped from the
Management page. A job walks every (source, survey, band) the catalog has a stamp
for, skips the ones already on disk, and renders the rest at the default stretch
through the same single-flight cache the page uses (`render.cached_or_render`), as
background work so a page being read keeps its share of the upstream slots.

A failed download never ends a job: each fetch is retried by `fetch` as it is for the
page, and a stamp that still fails is counted (`failed`, `objects_failed`) and left
for the next run. Progress is reported in objects: one is cached when every stamp it
has is on disk. Outside a run that count comes from a scan of the cache (`coverage`).

State lives in this process only: a restart forgets a job, and starting it again
picks up where the cache left off.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from api.db import connect_science
from source_db.cutouts import fetch, render

CATALOGS = {'in_both': '0', 'in_ztf': '1', 'in_pstarr': '2'}   # catalog -> sources.catalog_tier
WORKERS = {'ztf': 2, 'panstarrs': 4}                        # per survey, so one slow or failing service cannot hold up the other;
                                                             # ztf matches the background share of the IRSA slots (`fetch`)

STOP_GRACE_S = 5.0                                           # how long a stop waits for fetches in flight

Stamp = tuple[str, float, float, str, str, str]                # source_uuid, ra, dec, survey, band, origin


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    catalog: str
    state: str = 'running'                                     # running | done | stopped; reported as 'stopping' once asked to stop
    total: int = 0
    cached: int = 0                                            # already on disk
    rendered: int = 0
    unavailable: int = 0                                       # the survey has no image there
    failed: int = 0
    last_error: Optional[str] = None
    objects_total: Optional[int] = None                        # None until counted
    objects_cached: Optional[int] = None                       # every stamp on disk
    objects_failed: int = 0                                    # at least one stamp's download failed
    started_at: str = field(default_factory=_now)
    finished_at: Optional[str] = None
    stop: threading.Event = field(default_factory=threading.Event, repr=False)

    def summary(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in ('catalog', 'state', 'total', 'cached', 'rendered', 'unavailable', 'failed',
                                              'last_error', 'objects_total', 'objects_cached', 'objects_failed',
                                              'started_at', 'finished_at')}
        if self.state == 'running' and self.stop.is_set():
            out['state'] = 'stopping'                          # fetches already in flight are finishing
        return out


_jobs: dict[str, Job] = {}
_coverage: dict[str, Optional[tuple[int, int]]] = {}           # catalog -> (objects, objects cached); None while scanning
_lock = threading.Lock()


def stamps(sci: sqlite3.Connection, catalog: str) -> list[Stamp]:
    """Every stamp the catalog's sources have."""
    return [tuple(r) for r in sci.execute(
        'SELECT s.source_uuid, s.ra, s.dec, c.survey, c.band, c.origin FROM sources s JOIN cutout_sources c USING (source_uuid) '
        'WHERE CAST(s.catalog_tier AS TEXT) = ? AND s.ra IS NOT NULL AND s.dec IS NOT NULL ORDER BY s.rowid',
        (CATALOGS[catalog],))]


def _path(stamp: Stamp) -> Path:
    """Where the stamp's default rendering is cached."""
    from api.routers.cutouts import _parse_origin              # imported late: that module imports this one
    uuid, ra, dec, survey, band, origin = stamp
    return render.cache_path(uuid, survey, band, render.DEFAULT_STRETCH, render.DEFAULT_PERCENT,
                             render.source_fingerprint(ra, dec, _parse_origin(survey, origin)))


def cache_one(stamp: Stamp) -> str:
    """Put one stamp in the cache: 'cached' if it was there, 'rendered', or 'unavailable'."""
    from api.routers.cutouts import _parse_origin, _render_cutout   # the page's own renderer
    uuid, ra, dec, survey, band, origin = stamp
    origin = _parse_origin(survey, origin)
    path = _path(stamp)
    if path.exists():
        return 'cached'
    with fetch.priority(background=True):
        png = render.cached_or_render(path, lambda: _render_cutout(survey, band, ra, dec, origin,
                                                                   render.DEFAULT_STRETCH, render.DEFAULT_PERCENT))
    return 'unavailable' if png is None else 'rendered'


def _scan(catalog: str, science_path: Path) -> None:
    """Count the catalog's objects and how many have every stamp on disk, into `_coverage`."""
    sci = connect_science(science_path)
    try:
        todo = stamps(sci, catalog)
    finally:
        sci.close()
    missing = {s[0] for s in todo if not _path(s).exists()}
    n = len({s[0] for s in todo})
    with _lock:
        _coverage[catalog] = (n, n - len(missing))


def _rescan(catalog: str, science_path: Path) -> None:
    threading.Thread(target=_scan, args=(catalog, science_path), name=f'stamp-scan-{catalog}', daemon=True).start()


def _work(job: Job, todo: Iterator[Stamp], todo_lock: threading.Lock, left: Counter, failed: set) -> None:
    while not job.stop.is_set():
        with todo_lock:
            stamp = next(todo, None)
        if stamp is None:
            return
        try:
            outcome = cache_one(stamp)
        except Exception as e:                                  # one bad stamp must not end the job
            outcome, error = 'failed', f'{stamp[3]} {stamp[4]} of {stamp[0]}: {e}'
        uuid = stamp[0]
        with _lock:
            setattr(job, outcome, getattr(job, outcome) + 1)
            if outcome == 'failed':
                job.last_error = error[:300]
                failed.add(uuid)
            left[uuid] -= outcome != 'failed'                   # a failed stamp is still missing
            if left[uuid] == 0:
                job.objects_cached += 1
            job.objects_failed = len(failed)


def _run(job: Job, science_path: Path) -> None:
    sci = connect_science(science_path)
    try:
        todo = stamps(sci, job.catalog)
    finally:
        sci.close()
    # Only the stamps not on disk are fetched, so the counts start from what the cache already holds.
    missing = [s for s in todo if not _path(s).exists()]
    left, failed = Counter(s[0] for s in missing), set()      # stamps each object still lacks; objects with a failed one
    objects = len({s[0] for s in todo})
    with _lock:
        job.total, job.cached = len(todo), len(todo) - len(missing)
        job.objects_total, job.objects_cached = objects, objects - len(left)
    workers = []
    for survey, n in WORKERS.items():
        it, todo_lock = iter([s for s in missing if s[3] == survey]), threading.Lock()
        workers += [threading.Thread(target=_work, args=(job, it, todo_lock, left, failed),
                                     name=f'stamp-cache-{job.catalog}-{survey}', daemon=True) for _ in range(n)]
    for w in workers:
        w.start()
    while any(w.is_alive() for w in workers) and not job.stop.wait(0.2):
        pass
    # Stopped: give the fetches in flight a moment, then report the stop without them. A stalled
    # service can hold one for a minute; it still finishes and caches on its own thread.
    deadline = time.monotonic() + STOP_GRACE_S
    for w in workers:
        w.join(max(0.0, deadline - time.monotonic()))
    _scan(job.catalog, science_path)                            # the count shown once the run is over
    with _lock:
        job.state = 'stopped' if job.stop.is_set() else 'done'
        job.finished_at = _now()


def start(catalog: str, science_path: Path) -> None:
    """Start the catalog's job unless it is already running."""
    with _lock:
        job = _jobs.get(catalog)
        if job is not None and job.state == 'running':
            return
        job = _jobs[catalog] = Job(catalog)
        job.objects_total, job.objects_cached = _coverage.get(catalog) or (None, None)   # until the run has listed its stamps
    threading.Thread(target=_run, args=(job, science_path), name=f'stamp-cache-{catalog}', daemon=True).start()


def stop(catalog: str) -> None:
    """Ask the catalog's job to stop: no new stamp is started, and it reports 'stopped' once the
    fetches in flight end or STOP_GRACE_S has passed."""
    with _lock:
        job = _jobs.get(catalog)
    if job is not None:
        job.stop.set()


def status(science_path: Path) -> list[dict[str, Any]]:
    """One entry per catalog, in CATALOGS order; `state` is 'idle' where no job has run. A running job
    reports its own object counts; otherwise `objects_total` / `objects_cached` are the cache scan's,
    None until the first scan (started here) has finished."""
    out = []
    with _lock:
        for c in CATALOGS:
            entry = _jobs[c].summary() if c in _jobs else {'catalog': c, 'state': 'idle'}
            if entry['state'] not in ('running', 'stopping'):
                if c not in _coverage:
                    _coverage[c] = None
                    _rescan(c, science_path)
                entry['objects_total'], entry['objects_cached'] = _coverage[c] or (None, None)
            out.append(entry)
    return out
