/** Background work the server does: the ztforce queue and the stamp cache.
 *
 *   header        Management
 *   ztforce       counts, pause / resume, and the running, queued and failed runs
 *   stamps        one button per catalog that pre-renders its postage stamps
 *
 * Both sections are polled: the work happens on the server, so the page only
 * reports it and a refresh or a closed tab changes nothing.
 */
import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  cancelZtforce, getStampCache, getZtforceQueue, getZtforceQueueItems, isAbort, runZtforce,
  setZtforcePaused, startStampCache, stopStampCache,
} from '../api/client'
import type { StampCacheJob, StampCatalog, ZtforceQueue, ZtforceQueueItem } from '../api/types'
import { PageHeader } from '../components/chrome'
import { Badge, Card, CardTitle } from '../components/ui'

const POLL_MS = 3000

const button: React.CSSProperties = {
  font: 'inherit', padding: '4px 10px', borderRadius: 5, cursor: 'pointer',
  border: '1px solid var(--border-strong)', background: 'transparent', color: 'inherit',
}

function duration(s: number | null | undefined): string {
  if (s == null || !Number.isFinite(s)) return '–'
  if (s < 90) return `${Math.round(s)} s`
  if (s < 5400) return `${Math.round(s / 60)} min`
  return `${(s / 3600).toFixed(1)} h`
}

/** Call `load` now and every POLL_MS; returns a function that reloads at once. */
function usePolled(load: (signal: AbortSignal) => Promise<void>) {
  const [tick, setTick] = useState(0)
  useEffect(() => {
    const ac = new AbortController()
    load(ac.signal).catch((e) => { if (!isAbort(e)) console.error(e) })
    const timer = setTimeout(() => setTick((t) => t + 1), POLL_MS)
    return () => { ac.abort(); clearTimeout(timer) }
  }, [load, tick])
  return useCallback(() => setTick((t) => t + 1), [])
}

export function ManagementPage() {
  return (
    <div style={{ maxWidth: 980, minWidth: 0, overflowWrap: 'anywhere' }}>
      <PageHeader title="Management" large />
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: 14 }}>
        <ZtforceQueueCard />
        <StampCacheCard />
      </div>
    </div>
  )
}

function ZtforceQueueCard() {
  const [queue, setQueue] = useState<ZtforceQueue | null>(null)
  const [items, setItems] = useState<ZtforceQueueItem[] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const reload = usePolled(useCallback(async (signal) => {
    const [q, i] = await Promise.all([getZtforceQueue(signal), getZtforceQueueItems(signal)])
    setQueue(q); setItems(i)
  }, []))
  const act = (action: () => Promise<unknown>) => {
    setErr(null)
    action().then(reload, (e) => setErr(String(e)))
  }

  // What the queue is doing, not just whether it is allowed to run.
  const state = !queue ? { text: '', tone: 'gray' }
    : queue.paused ? { text: 'paused', tone: 'yellow' }
    : !queue.worker ? { text: 'worker off', tone: 'red' }
    : queue.n_running > 0 ? { text: 'running', tone: 'green' }
    : queue.n_queued > 0 ? { text: 'starting', tone: 'green' }
    : { text: 'idle', tone: 'gray' }

  return (
    <Card>
      <CardTitle>ztforce queue</CardTitle>
      {!queue ? <div style={{ opacity: 0.4 }}>·</div> : (
        <>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', marginBottom: 10 }}>
            <Badge tone={state.tone}>{state.text}</Badge>
            <span>{queue.n_running} running · {queue.n_queued} queued · {queue.n_error} failed · {queue.n_done} done</span>
            {queue.eta_s != null && <span style={{ opacity: 0.7 }}>about {duration(queue.eta_s)} to drain</span>}
            <button style={{ ...button, marginLeft: 'auto' }}
                    onClick={() => act(() => setZtforcePaused(!queue.paused))}>
              {queue.paused ? 'Resume' : 'Pause'}
            </button>
          </div>
          {!queue.worker && (
            <div style={{ marginBottom: 10, opacity: 0.8 }}>
              This server was started without the ztforce worker, so queued sources will not run.
            </div>
          )}
          {err && <div style={{ marginBottom: 10, color: 'var(--danger, #c0392b)' }}>{err}</div>}
          {items && items.length === 0 && <div style={{ opacity: 0.6 }}>Nothing running, queued or failed.</div>}
          {items && items.length > 0 && (
            <table style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ textAlign: 'left', opacity: 0.6 }}>
                  <th style={{ padding: '4px 6px' }}>Source</th><th>Status</th><th>Queued by</th><th>Detail</th><th />
                </tr>
              </thead>
              <tbody>
                {items.map((it, i) => (
                  <tr key={it.source_uuid} style={{ borderTop: '1px solid var(--border)' }}>
                    <td style={{ padding: '5px 6px' }}>
                      <Link to={`/classify?page=${encodeURIComponent(it.source_uuid)}`}>
                        {it.coord_slug ?? it.source_uuid}
                      </Link>
                    </td>
                    <td>{it.status === 'error' ? 'failed' : it.status}</td>
                    <td>{it.origin === 'label' ? `"${queue.label}" label` : 'run now'}</td>
                    <td style={{ maxWidth: 360, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                        title={it.error ?? undefined}>
                      {it.status === 'running' ? `running for ${duration(it.elapsed_s)}`
                        : it.status === 'error' ? it.error
                        : `position ${i - queue.n_running + 1}`}
                    </td>
                    <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                      {it.status !== 'running' && (
                        <>
                          <button style={button} onClick={() => act(() => runZtforce(it.source_uuid))}>
                            {it.status === 'error' ? 'Retry' : 'Run next'}
                          </button>{' '}
                          <button style={button} onClick={() => act(() => cancelZtforce(it.source_uuid))}
                                  title={it.origin === 'label'
                                    ? `Still labelled "${queue.label}": it is queued again unless the label is removed`
                                    : undefined}>
                            Remove
                          </button>
                        </>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      )}
    </Card>
  )
}

function StampCacheCard() {
  const [jobs, setJobs] = useState<StampCacheJob[] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  // The catalog whose button was just pressed, until the server answers: the
  // click shows at once instead of at the next poll.
  const [pending, setPending] = useState<StampCatalog | null>(null)
  usePolled(useCallback(async (signal) => { setJobs(await getStampCache(signal)) }, []))
  const act = (catalog: StampCatalog, action: (c: StampCatalog) => Promise<StampCacheJob[]>) => {
    setErr(null); setPending(catalog)
    action(catalog).then(setJobs, (e) => setErr(String(e))).finally(() => setPending(null))
  }

  return (
    <Card>
      <CardTitle>Cache postage stamps</CardTitle>
      <div style={{ opacity: 0.7, marginBottom: 10 }}>
        Renders every stamp of a catalog on the server, so the images open at once later. It keeps
        running if this tab is closed; stamps already cached are skipped, and a failed download is
        retried a few times, then counted and left for the next run.
      </div>
      {err && <div style={{ marginBottom: 10, color: 'var(--danger, #c0392b)' }}>{err}</div>}
      {!jobs ? <div style={{ opacity: 0.4 }}>·</div> : (
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: 10 }}>
          {jobs.map((j) => <StampJobRow key={j.catalog} job={j} pending={pending === j.catalog} act={act} />)}
        </div>
      )}
    </Card>
  )
}

function StampJobRow({ job, pending, act }: {
  job: StampCacheJob; pending: boolean
  act: (catalog: StampCatalog, action: (c: StampCatalog) => Promise<StampCacheJob[]>) => void
}) {
  const running = job.state === 'running', stopping = job.state === 'stopping'
  const active = running || stopping
  const total = job.objects_total, cached = job.objects_cached
  // Time left from the stamps this run had to fetch; the ones found on disk cost nothing.
  const stamps = job.total ?? 0
  const handled = (job.cached ?? 0) + (job.rendered ?? 0) + (job.unavailable ?? 0) + (job.failed ?? 0)
  const fetched = handled - (job.cached ?? 0)
  const elapsed = job.started_at ? (Date.now() - Date.parse(job.started_at)) / 1000 : 0
  const eta = running && fetched > 0 && stamps > handled ? (stamps - handled) * elapsed / fetched : null
  const label = stopping || (pending && running) ? 'Stopping…'
    : pending ? 'Starting…'
    : running ? `Stop ${job.catalog}` : `Cache ${job.catalog}`
  const busy = pending || stopping                       // nothing to press until the server has caught up
  return (
    <div style={{ display: 'grid', gridTemplateColumns: '150px minmax(0, 1fr)', gap: 12, alignItems: 'center' }}>
      <button style={{ ...button, cursor: busy ? 'default' : 'pointer', opacity: busy ? 0.7 : 1 }} disabled={busy}
              onClick={() => act(job.catalog, running ? stopStampCache : startStampCache)}>
        {(busy || running) && <><span className="lt-spinner" />{' '}</>}{label}
      </button>
      <div>
        <div style={{ height: 6, borderRadius: 3, background: 'var(--bg-soft)', overflow: 'hidden' }}>
          <div className={active ? 'lt-bar-active' : undefined}
               style={{ width: `${total && cached != null ? Math.max(100 * cached / total, active ? 2 : 0) : 0}%`,
                        height: '100%', backgroundColor: 'var(--class, #4a7)', transition: 'width 0.6s' }} />
        </div>
        <div style={{ marginTop: 4 }}>
          {total == null || cached == null ? <span style={{ opacity: 0.6 }}>counting…</span> : (
            <>{cached.toLocaleString()} of {total.toLocaleString()} objects cached</>
          )}
          {running && <span style={{ opacity: 0.7 }}> · caching{eta != null ? `, about ${duration(eta)} left` : ''}</span>}
          {stopping && <span style={{ opacity: 0.7 }}> · stopping, finishing the downloads in flight</span>}
          {job.state === 'stopped' && <span style={{ opacity: 0.7 }}> · stopped</span>}
          {job.state === 'done' && <span style={{ opacity: 0.7 }}> · finished</span>}
        </div>
        {job.failed ? (
          <div style={{ color: 'var(--danger, #c0392b)', overflowWrap: 'anywhere' }}
               title={job.last_error ?? undefined}>
            {(job.objects_failed ?? 0).toLocaleString()} objects had a failed download in this run
            {' '}({job.failed.toLocaleString()} stamps); run it again to retry them
          </div>
        ) : null}
      </div>
    </div>
  )
}
