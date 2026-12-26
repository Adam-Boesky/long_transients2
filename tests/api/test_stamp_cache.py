"""The background stamp-caching job behind the Management page."""
from __future__ import annotations

import time

from api import stamp_cache
from api.routers import cutouts
from source_db.cutouts import render


def _wait(client, catalog):
    for _ in range(200):
        job = next(j for j in client.get('/api/stamps/cache').json() if j['catalog'] == catalog)
        if job['state'] not in ('running', 'stopping'):
            return job
        time.sleep(0.02)
    raise AssertionError('the job did not finish')


def test_job_renders_missing_stamps_and_skips_cached_ones(client, tmp_path, monkeypatch):
    monkeypatch.setattr(render, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(stamp_cache, '_jobs', {})
    monkeypatch.setattr(stamp_cache, '_coverage', {})
    calls = []
    monkeypatch.setattr(cutouts, '_render_cutout', lambda *a, **k: calls.append(a) or b'png')
    # The test database has no stamp rows, so the catalog's list is supplied.
    todo = [('u1', 10.0, 20.0, 'ztf', 'g', '860/1/2'), ('u1', 10.0, 20.0, 'panstarrs', 'g', 'stack.fits'),
            ('u2', 11.0, 21.0, 'ztf', 'r', '860/1/3')]
    monkeypatch.setattr(stamp_cache, 'stamps', lambda sci, catalog: todo)
    n = len(todo)

    assert client.post('/api/stamps/cache/nope').status_code == 404
    client.post('/api/stamps/cache/in_both')
    job = _wait(client, 'in_both')
    assert (job['state'], job['total'], job['rendered'], job['cached'], job['failed']) == ('done', n, n, 0, 0)
    assert len(calls) == n
    assert (job['objects_total'], job['objects_cached'], job['objects_failed']) == (2, 2, 0)

    client.post('/api/stamps/cache/in_both')                    # a second run finds everything on disk
    job = _wait(client, 'in_both')
    assert (job['rendered'], job['cached']) == (0, n) and len(calls) == n


def test_failed_downloads_are_counted_and_do_not_end_the_job(client, tmp_path, monkeypatch):
    monkeypatch.setattr(render, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(stamp_cache, '_jobs', {})
    monkeypatch.setattr(stamp_cache, '_coverage', {})
    todo = [('u1', 10.0, 20.0, 'ztf', 'g', '860/1/2'), ('u1', 10.0, 20.0, 'panstarrs', 'g', 'stack.fits'),
            ('u2', 11.0, 21.0, 'panstarrs', 'r', 'stack.fits')]
    monkeypatch.setattr(stamp_cache, 'stamps', lambda sci, catalog: todo)

    def flaky(survey, *a, **k):
        if survey == 'ztf':
            raise OSError('503 from IRSA')
        return b'png'
    monkeypatch.setattr(cutouts, '_render_cutout', flaky)

    client.post('/api/stamps/cache/in_ztf')
    job = _wait(client, 'in_ztf')
    assert (job['state'], job['rendered'], job['failed']) == ('done', 2, 1)
    assert (job['objects_total'], job['objects_cached'], job['objects_failed']) == (2, 1, 1)
    assert '503 from IRSA' in job['last_error']


def test_stop_reports_stopping_then_stopped(client, tmp_path, monkeypatch):
    import threading
    monkeypatch.setattr(render, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(stamp_cache, '_jobs', {})
    monkeypatch.setattr(stamp_cache, '_coverage', {})
    monkeypatch.setattr(stamp_cache, 'WORKERS', {'panstarrs': 1})
    todo = [(f'u{i}', 10.0, 20.0, 'panstarrs', 'g', 'stack.fits') for i in range(5)]
    monkeypatch.setattr(stamp_cache, 'stamps', lambda sci, catalog: todo)
    started, release = threading.Event(), threading.Event()

    def slow(*a, **k):
        started.set()
        release.wait(5)
        return b'png'
    monkeypatch.setattr(cutouts, '_render_cutout', slow)

    client.post('/api/stamps/cache/in_ztf')
    assert started.wait(5)
    state = lambda jobs: next(j for j in jobs if j['catalog'] == 'in_ztf')['state']
    assert state(client.delete('/api/stamps/cache/in_ztf').json()) == 'stopping'   # one fetch still in flight
    release.set()
    job = _wait(client, 'in_ztf')
    assert job['state'] == 'stopped' and job['rendered'] == 1                       # the rest were never started
