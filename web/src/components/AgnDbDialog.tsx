/** Everything AGN-DB says about a source, laid out by contributing catalogue.
 *
 *  The API sends the row as AGN-DB stores it; `lib/agnDb` holds what its columns and codes mean.
 *  AGN-DB's own adopted values come first, then one collapsible section per catalogue with every
 *  value that catalogue supplied. A native modal `<dialog>`, like the other dialogs. Any column the
 *  layout does not place is listed at the end as stored, so nothing in the row is hidden. */
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { getAgnDb, isAbort } from '../api/client'
import type { AgnDbRecord } from '../api/types'
import {
  AGN_DB_CATALOG_TABLE, AGN_DB_PAPER, BEST_Z_KIND, CATALOGS, CLASS_LABELS, CLASS_SCHEMES, HARDNESS_RATIOS,
  MAGNITUDES, MATCH_TIERS, RADIO_IR_BANDS, REDSHIFTS, STAR_FLAGS, XRAY_BANDS, catalogName, fromLog,
  members, offsetArcsec, quantity, type Fields, type Quantity,
} from '../lib/agnDb'

export function AgnDbDialog({ sourceUuid, ra, dec, onClose }:
                            { sourceUuid: string; ra: number; dec: number; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement | null>(null)
  const [record, setRecord] = useState<AgnDbRecord | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const d = ref.current
    if (d && !d.open) d.showModal()
  }, [])
  useEffect(() => {
    const ac = new AbortController()
    getAgnDb(sourceUuid, ac.signal).then(setRecord)
      .catch((e) => { if (!isAbort(e)) setError(e instanceof Error ? e.message : String(e)) })
    return () => ac.abort()
  }, [sourceUuid])

  return (
    <dialog ref={ref} onClose={onClose}
            onClick={(e) => { if (e.target === ref.current) ref.current?.close() }}
            style={{ padding: 0, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--bg)',
                     color: 'inherit', width: 'min(980px, 96vw)', maxHeight: '92vh' }}>
      <div style={{ padding: 16, font: '13px system-ui', display: 'grid', gap: 14 }}>
        <div style={{ display: 'flex', gap: 12, alignItems: 'baseline', flexWrap: 'wrap' }}>
          <b style={{ fontSize: 15 }}>AGN-DB</b>
          {record && <span style={{ fontFamily: 'ui-monospace, monospace' }}>
            {String(record.fields['AGN-DB_name'] ?? '')} <span style={{ opacity: 0.6 }}>(ID {record.agn_db_id})</span></span>}
          <span style={{ opacity: 0.6 }}>
            Peca et al. 2026, <a href={AGN_DB_PAPER} target="_blank" rel="noreferrer">arXiv:2609.04322</a>
          </span>
          <button autoFocus onClick={() => ref.current?.close()} style={{ marginLeft: 'auto', padding: '3px 10px' }}>Close</button>
        </div>
        {error && <div style={{ color: 'var(--danger, #d33)' }}>Could not load the AGN-DB row: {error}</div>}
        {!record && !error && <div style={{ opacity: 0.6 }}>Loading…</div>}
        {record && <Record fields={record.fields} ra={ra} dec={dec} />}
      </div>
    </dialog>
  )
}

// ── measurement families ─────────────────────────────────────────────────────

/** How one family of measured quantities is labelled and printed. Fluxes are stored as log10. */
interface Family { kind: string; unit: string; show: (v: number) => string; err: (e: number) => string }

const linErr = (e: number) => `± ${sig2(e)}`
const dexErr = (e: number) => `± ${sig2(e)} dex`
const MAG: Family = { kind: '', unit: 'AB mag', show: (v) => v.toFixed(2), err: linErr }
const XF: Family = { kind: 'Flux', unit: 'erg s⁻¹ cm⁻²', show: fromLog, err: dexErr }
const XCR: Family = { kind: 'Count rate', unit: 'counts s⁻¹', show: (v) => sig(v, 4), err: linErr }
const COUNTS: Family = { kind: 'Counts', unit: 'counts', show: (v) => v.toFixed(1), err: linErr }
const HR: Family = { kind: 'Hardness ratio', unit: '', show: (v) => v.toFixed(3), err: linErr }
const RF: Family = { kind: 'Flux density', unit: 'mJy', show: fromLog, err: dexErr }

interface Measure { label: string; where: string; family: Family; q: Quantity }

function measures(fields: Fields, used: Set<string>): Measure[] {
  const out: Measure[] = []
  const add = (label: string, band: string, facility: string, family: Family, q: Quantity | null) => {
    if (q) out.push({ label, where: [band, facility].filter(Boolean).join(', '), family, q })
  }
  for (const b of MAGNITUDES) add(b.label, b.band, b.facility, MAG, quantity(fields, b.key, b.suffix, used))
  const series = (prefix: string, kind: Family, bands: Record<number, { band: string; facility: string }>) => {
    for (const [i, b] of Object.entries(bands)) add(`${kind.kind} (${prefix}${i})`, b.band, b.facility, kind, quantity(fields, `${prefix}${i}`, '', used))
  }
  series('xf', XF, XRAY_BANDS)
  series('xcr', XCR, XRAY_BANDS)
  series('counts', COUNTS, XRAY_BANDS)
  series('HR', HR, HARDNESS_RATIOS)
  series('rf', RF, RADIO_IR_BANDS)
  return out
}

const valueText = (f: Family, v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? `${f.show(v)}${f.unit ? ` ${f.unit}` : ''}` : String(v))
const errText = (f: Family, e: number | null) => (e === null ? '—' : f.err(e))

// ── one catalogue's share of the row ─────────────────────────────────────────

interface ClassRow { scheme: string; label: string; native: unknown }
interface ZRow { kind: string; z: unknown; err: number | null }
interface MeasRow { label: string; where: string; value: string; err: string }
interface CatalogShare { positions: { ra: number; dec: number }[]; classes: ClassRow[]; zs: ZRow[]; meas: MeasRow[] }

function Record({ fields, ra, dec }: { fields: Fields; ra: number; dec: number }) {
  const used = new Set<string>(['AGN-DB_ID', 'AGN-DB_name'])
  const take = (k: string) => { used.add(k); return fields[k] }
  const n = (k: string) => { const v = take(k); return typeof v === 'number' && Number.isFinite(v) ? v : null }

  // null collects values whose catalogue arrays do not line up, so they are never credited wrongly.
  const shares = new Map<number | null, CatalogShare>()
  const share = (id: number | null) => {
    let s = shares.get(id)
    if (!s) shares.set(id, s = { positions: [], classes: [], zs: [], meas: [] })
    return s
  }

  // ── the association ──
  const mems = members(fields, used)
  for (const m of mems) {
    const s = share(m.catalog)
    if (m.ra !== null && m.dec !== null) s.positions.push({ ra: m.ra, dec: m.dec })
  }
  const nCatalogs = new Set(mems.map((m) => m.catalog)).size
  const tier = take('match_quality_tier') as string | undefined
  const pMatch = n('match_probability'), pRel = n('match_probability_relative')
  const agnRa = n('RA'), agnDec = n('DEC'), posErr = n('pos_error')

  // ── classifications ──
  const classes = (key: string, hasSub: boolean) => {
    const labels = (take(`${key}_all`) as unknown[] | undefined) ?? []
    const origin = take(`${key}_origin`) as unknown[] | undefined
    const sub = hasSub ? take(`${key}_sub_all`) as unknown[] | undefined : undefined
    return labels.map((label, i) => ({
      label: String(label),
      native: sub && sub.length === labels.length ? sub[i] : null,
      catalog: origin && origin.length === labels.length ? Number(origin[i]) : null,
    }))
  }
  for (const s of CLASS_SCHEMES) {
    for (const c of classes(s.key, s.hasSub)) share(c.catalog).classes.push({ scheme: s.label, label: c.label, native: c.native })
  }
  const best = classes('best_class', true)

  // ── redshifts ──
  const bestZ = n('best_Z_merged'), bestKind = n('f_best_Z')
  quantity(fields, 'best_Z', '', used)                                          // best_Z_all/_origin repeat the winning kind's values
  // Redshift uncertainties and min/max bounds are often stored only for the catalogues that report
  // them, with no origin column, so they cannot be credited to a catalogue; those are listed once,
  // unattributed. (quantity() pairs errors only when the arrays line up.)
  const zRanges: string[] = []
  const zErrors: string[] = []
  for (const r of REDSHIFTS) {
    for (const e of quantity(fields, r.key, '', used)?.entries ?? []) {
      share(e.catalog).zs.push({ kind: r.label, z: e.value, err: e.error })
    }
    const vals = fields[`${r.key}_all`], errs = fields[`e_${r.key}_all`]
    if (Array.isArray(errs) && (!Array.isArray(vals) || errs.length !== vals.length)) {
      const shown = errs.filter((e): e is number => typeof e === 'number' && Number.isFinite(e)).map(sig2)
      if (shown.length) zErrors.push(`${r.label.toLowerCase()} ${shown.join(', ')}`)
    }
    if (!r.bounds) continue
    const lo = (take(`min_${r.key}_all`) as unknown[] | undefined) ?? [], hi = (take(`max_${r.key}_all`) as unknown[] | undefined) ?? []
    lo.forEach((l, i) => { if (l != null && hi[i] != null) zRanges.push(`${fmt(l, 3)} – ${fmt(hi[i], 3)}`) })
  }

  // ── measurements ──
  const all = measures(fields, used)
  for (const m of all) {
    for (const e of m.q.entries) {
      share(e.catalog).meas.push({ label: m.label, where: m.where, value: valueText(m.family, e.value), err: errText(m.family, e.error) })
    }
  }
  const adopted = all.filter((m) => m.q.merged !== null)

  // ── flags ──
  const star = take('star_flag') as string | undefined
  const flags: string[] = []
  if (star && star !== 'none') flags.push(STAR_FLAGS[star] ?? `star_flag = ${star}`)
  if (take('galaxy_only_flag') === true) flags.push('Only galaxy classifications: no AGN label in any catalogue')
  if (take('unknown_only_flag') === true) flags.push('No usable classification: every label is unknown, or none was reported')
  if (take('in_galactic_plane') === true) flags.push('In the Galactic plane (|b| < 10°)')
  if (take('astrometry_attached') === true) flags.push('Attached to this source by AGN-DB\'s reattachment step, after the main association')
  const dup = n('close_intra_dup_arcsec'), partner = take('close_intra_dup_partner')
  if (dup !== null) flags.push(`A source from the same catalogue lies ${dup.toFixed(2)}″ away (master-table row ${String(partner)}): possibly a duplicate`)

  const others = Object.entries(fields).filter(([k]) => !used.has(k))

  // Catalogues nearest this source first; any that only appear in a value's origin follow, then unattributed values.
  const minOffset = (s: CatalogShare) => Math.min(...s.positions.map((p) => offsetArcsec(ra, dec, p.ra, p.dec)))
  const order = [...shares.entries()].sort(([a, sa], [b, sb]) => {
    if (a === null || b === null) return a === null ? 1 : -1
    return (sa.positions.length ? minOffset(sa) : Infinity) - (sb.positions.length ? minOffset(sb) : Infinity) || a - b
  })

  return (
    <>
      <Section title="AGN-DB adopted">
        <Facts items={[
          ['Contributing catalogues', nCatalogs === mems.length ? String(mems.length) : `${nCatalogs} (${mems.length} entries)`],
          ['Match quality', tier ? (MATCH_TIERS[tier] ?? tier) : '—'],
          ['P_match / P_rel', pMatch === null && pRel === null ? 'n/a (single catalogue)' : `${fmt(pMatch, 3)} / ${fmt(pRel, 3)}`],
          ['Position', agnRa !== null && agnDec !== null ? `${agnRa.toFixed(6)}, ${agnDec.toFixed(6)} (±${fmt(posErr, 2)}″), ${offsetArcsec(ra, dec, agnRa, agnDec).toFixed(2)}″ from this source` : '—'],
          ['Best class', best.length ? best.map((c) => `${CLASS_LABELS[c.label] ?? c.label}, from ${catalogName(c.catalog)}`).join('; ') : '—'],
          ['Best redshift', bestZ === null ? '—' : `${bestZ.toFixed(4)}${bestKind !== null ? ` (${BEST_Z_KIND[bestKind] ?? `kind ${bestKind}`}, averaged over its catalogues)` : ''}`],
          ...(zErrors.length ? [['Redshift uncertainties', `${zErrors.join('; ')} (AGN-DB does not record which catalogue each comes from)`] as [string, string]] : []),
          ...(zRanges.length ? [['Photometric-z ranges', `${zRanges.join('; ')} (AGN-DB does not record which catalogue each comes from)`] as [string, string]] : []),
          ['Flags', flags.length ? flags.join('; ') : 'None set.'],
        ]} />
        {adopted.length > 0 && (
          <details>
            <summary style={{ cursor: 'pointer', opacity: 0.8 }}>Adopted measurements ({adopted.length})</summary>
            <Table head={['Quantity', 'Passband, facility', 'Adopted value', 'Uncertainty']}
                   rows={adopted.map((m) => [m.label, m.where || '—', valueText(m.family, m.q.merged), errText(m.family, m.q.mergedError)])} />
          </details>
        )}
      </Section>

      <Section title="Contributing catalogues">
        <div style={{ display: 'grid', gap: 4 }}>
          {order.map(([id, s]) => <CatalogSection key={String(id)} id={id} share={s} ra={ra} dec={dec} />)}
        </div>
        <Note>"Own label" is the class in the catalogue's own vocabulary, kept by AGN-DB as given; its meaning is set by that catalogue.</Note>
      </Section>

      {others.length > 0 && (
        <Section title="Other columns (as stored)">
          <Table head={['Column', 'Value']} rows={others.map(([k, v]) => [k, JSON.stringify(v)])} mono />
        </Section>
      )}

      <Note>Catalogue names and citations: <a href={AGN_DB_CATALOG_TABLE} target="_blank" rel="noreferrer">AGN-DB's catalogue table</a>.
        Column and band definitions: the paper's Tables 3 and 4.</Note>
    </>
  )
}

function CatalogSection({ id, share: s, ra, dec }: { id: number | null; share: CatalogShare; ra: number; dec: number }) {
  const info = id === null ? undefined : CATALOGS[id]
  const offsets = s.positions.map((p) => `${offsetArcsec(ra, dec, p.ra, p.dec).toFixed(2)}″`)
  const kinds = [...new Set(s.classes.map((c) => shortClass(c.label)))]
  const summary = [
    offsets.length ? offsets.join(', ') : null,
    kinds.length ? kinds.join(', ') : null,
    s.zs.length ? `z = ${fmt(s.zs[0].z, 4)}` : null,
    s.meas.length ? `${s.meas.length} measurement${s.meas.length === 1 ? '' : 's'}` : null,
  ].filter(Boolean).join(' · ')

  return (
    <details style={{ border: '1px solid var(--border)', borderRadius: 6 }}>
      <summary style={{ cursor: 'pointer', padding: '6px 10px', display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'baseline' }}>
        <b>{id === null ? 'Values AGN-DB could not attribute to a catalogue' : catalogName(id)}</b>
        {info && <span style={{ opacity: 0.6 }}>{info.reference}</span>}
        <span style={{ opacity: 0.6, marginLeft: 'auto' }}>{summary}</span>
      </summary>
      <div style={{ padding: '4px 10px 10px', display: 'grid', gap: 10 }}>
        <Facts items={[
          ...(id !== null ? [['AGN-DB catalogue ID', `${id}${info ? `, added in AGN-DB v${info.added}` : ''}`] as [string, string]] : []),
          [offsets.length > 1 ? 'Its positions, from this source' : 'Its position, from this source', offsets.length ? offsets.join(', ') : 'not listed'],
        ]} />
        {offsets.length > 1 && <Note>This catalogue has {offsets.length} entries in the association. AGN-DB records which catalogue each value came from, not which entry, so the values below are not split between them.</Note>}
        {s.classes.length > 0 && (
          <Table head={['Classification scheme', 'Class', 'Own label']}
                 rows={s.classes.map((c) => [c.scheme, CLASS_LABELS[c.label] ?? c.label, c.native === null || c.native === undefined ? '—' : String(c.native)])} />
        )}
        {s.zs.length > 0 && (
          <Table head={['Redshift', 'z', 'Uncertainty']}
                 rows={s.zs.map((z) => [z.kind, fmt(z.z, 4), z.err === null ? '—' : sig2(z.err)])} />
        )}
        {s.meas.length > 0 && (
          <Table head={['Quantity', 'Passband, facility', 'Value', 'Uncertainty']}
                 rows={s.meas.map((m) => [m.label, m.where || '—', m.value, m.err])} />
        )}
        {!s.classes.length && !s.zs.length && !s.meas.length && <None text="AGN-DB keeps no values from this catalogue beyond its position." />}
      </div>
    </details>
  )
}

// ── layout pieces ────────────────────────────────────────────────────────────

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section style={{ display: 'grid', gap: 6 }}>
      <div style={{ fontWeight: 600, fontSize: 12, letterSpacing: 0.3, textTransform: 'uppercase', opacity: 0.7 }}>{title}</div>
      {children}
    </section>
  )
}

function Facts({ items }: { items: [string, string][] }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'max-content 1fr', gap: '3px 14px' }}>
      {items.map(([k, v]) => [<span key={`${k}-k`} style={{ opacity: 0.6 }}>{k}</span>, <span key={`${k}-v`}>{v}</span>])}
    </div>
  )
}

function Table({ head, rows, mono }: { head: string[]; rows: ReactNode[][]; mono?: boolean }) {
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

function None({ text = 'Not reported.' }: { text?: string }) {
  return <div style={{ opacity: 0.55, fontStyle: 'italic' }}>{text}</div>
}

function Note({ children }: { children: ReactNode }) {
  return <div style={{ opacity: 0.6, fontSize: 12 }}>{children}</div>
}

// ── number formatting ────────────────────────────────────────────────────────

/** A class label without its parenthetical, for the one-line catalogue summary. */
const shortClass = (label: string) => (CLASS_LABELS[label] ?? label).replace(/\s*\(.*\)$/, '')

/** A number to `digits` decimals, "—" if absent. */
function fmt(v: unknown, digits: number): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return v === null || v === undefined ? '—' : String(v)
  return v.toFixed(digits)
}

/** `digits` significant figures, in plain notation when that stays readable. */
function sig(v: number, digits: number): string {
  return v === 0 || (Math.abs(v) >= 1e-4 && Math.abs(v) < 1e6) ? Number(v.toPrecision(digits)).toString() : v.toExponential(digits - 1)
}

/** Uncertainties to two significant figures, so a small error never prints as 0.00. */
const sig2 = (e: number) => sig(e, 2)
