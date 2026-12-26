/** The shell and layout pieces shared by the catalogue-record dialogs (AGN-DB, SIMBAD): a native modal `<dialog>`, so
 *  Escape, focus and the backdrop come from the platform, that loads one record and renders it. */
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { isAbort } from '../api/client'

export function RecordDialog<T>({ title, load, header, children, onClose }: {
  title: string
  load: (signal: AbortSignal) => Promise<T>
  header: (record: T) => ReactNode
  children: (record: T) => ReactNode
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement | null>(null)
  const [record, setRecord] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const d = ref.current
    if (d && !d.open) d.showModal()
  }, [])
  useEffect(() => {
    const ac = new AbortController()
    load(ac.signal).then(setRecord)
      .catch((e) => { if (!isAbort(e)) setError(e instanceof Error ? e.message : String(e)) })
    return () => ac.abort()
  }, [load])

  return (
    <dialog ref={ref} onClose={onClose}
            onClick={(e) => { if (e.target === ref.current) ref.current?.close() }}
            style={{ padding: 0, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--bg)',
                     color: 'inherit', width: 'min(980px, 96vw)', maxHeight: '92vh' }}>
      <div style={{ padding: 16, font: '13px system-ui', display: 'grid', gap: 14 }}>
        <div style={{ display: 'flex', gap: 12, alignItems: 'baseline', flexWrap: 'wrap' }}>
          <b style={{ fontSize: 15 }}>{title}</b>
          {record && header(record)}
          <button autoFocus onClick={() => ref.current?.close()} style={{ marginLeft: 'auto', padding: '3px 10px' }}>Close</button>
        </div>
        {error && <div style={{ color: 'var(--danger, #d33)' }}>Could not load the {title} record: {error}</div>}
        {!record && !error && <div style={{ opacity: 0.6 }}>Loading…</div>}
        {record && children(record)}
      </div>
    </dialog>
  )
}

export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section style={{ display: 'grid', gap: 6 }}>
      <div style={{ fontWeight: 600, fontSize: 12, letterSpacing: 0.3, textTransform: 'uppercase', opacity: 0.7 }}>{title}</div>
      {children}
    </section>
  )
}

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'max-content 1fr', gap: '3px 14px' }}>
      {items.map(([k, v]) => [<span key={`${k}-k`} style={{ opacity: 0.6 }}>{k}</span>, <span key={`${k}-v`}>{v}</span>])}
    </div>
  )
}

export function Table({ head, rows, mono }: { head: string[]; rows: ReactNode[][]; mono?: boolean }) {
  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ borderCollapse: 'collapse', width: '100%', fontVariantNumeric: 'tabular-nums',
                      fontFamily: mono ? 'ui-monospace, monospace' : undefined, fontSize: mono ? 12 : undefined }}>
        <thead><tr>{head.map((h) => <th key={h} style={cell(true)}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} style={cell(false)}>{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}

const cell = (head: boolean) => ({
  textAlign: 'left' as const, padding: '3px 8px', borderBottom: '1px solid var(--border)', verticalAlign: 'top' as const,
  ...(head ? { fontWeight: 600, opacity: 0.7, whiteSpace: 'nowrap' as const } : {}),
})

export function None({ text = 'Not reported.' }: { text?: string }) {
  return <div style={{ opacity: 0.55, fontStyle: 'italic' }}>{text}</div>
}

export function Note({ children }: { children: ReactNode }) {
  return <div style={{ opacity: 0.6, fontSize: 12 }}>{children}</div>
}

/** A collapsible block: the summary line always shown, the body on demand. */
export function Fold({ summary, children }: { summary: ReactNode; children: ReactNode }) {
  return (
    <details style={{ border: '1px solid var(--border)', borderRadius: 6 }}>
      <summary style={{ cursor: 'pointer', padding: '6px 10px', display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'baseline' }}>
        {summary}
      </summary>
      <div style={{ padding: '4px 10px 10px', display: 'grid', gap: 10 }}>{children}</div>
    </details>
  )
}
