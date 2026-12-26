/** Everything SIMBAD has on a source, with where each piece came from.
 *
 *  SIMBAD is itself a compilation, so its one adopted type or redshift hides how it got there. The record (fetched from
 *  SIMBAD's TAP service at site-build time) lists every object type with its origin, every identifier (the catalogues
 *  that list the object), each measurement with its paper, and those papers. Codes SIMBAD's schema defines are
 *  translated (flux system); its quality letters, wavelength classes and measurement-nature codes are shown as given. */
import { useCallback, type ReactNode } from 'react'
import { getSimbad } from '../api/client'
import type { SimbadRecord, SimbadRecordDoc, SimbadRow } from '../api/types'
import { offsetArcsec } from '../lib/agnDb'
import { Facts, Fold, None, Note, RecordDialog, Section, Table } from './RecordDialog'

const SIMBAD_URL = 'https://simbad.cds.unistra.fr/simbad/sim-id?Ident='
const SIMBAD_MIRROR_URL = 'https://simbad.harvard.edu/simbad/sim-id?Ident='
const ADS_URL = 'https://ui.adsabs.harvard.edu/abs/'
const FLUX_SYSTEM: Record<string, string> = { A: 'AB', V: 'Vega' }        // flux.system: "flux system A=AB V=Vega"

export function SimbadDialog({ sourceUuid, ra, dec, onClose }:
                             { sourceUuid: string; ra: number; dec: number; onClose: () => void }) {
  const load = useCallback((signal: AbortSignal) => getSimbad(sourceUuid, signal), [sourceUuid])
  return (
    <RecordDialog<SimbadRecordDoc> title="SIMBAD" load={load} onClose={onClose}
      header={(d) => <>
        <span style={{ fontFamily: 'ui-monospace, monospace' }}>{d.main_id}</span>
        <span style={{ opacity: 0.6 }}>
          <a href={SIMBAD_URL + encodeURIComponent(d.main_id)} target="_blank" rel="noreferrer">open in SIMBAD</a>
          {' '}(<a href={SIMBAD_MIRROR_URL + encodeURIComponent(d.main_id)} target="_blank" rel="noreferrer">CfA mirror</a>)
        </span>
      </>}>
      {(d) => d.record.not_found
        ? <None text={`SIMBAD no longer knows ${d.main_id} (record fetched ${d.record.fetched_utc}).`} />
        : <Record rec={d.record} ra={ra} dec={dec} />}
    </RecordDialog>
  )
}

function Record({ rec, ra, dec }: { rec: SimbadRecord; ra: number; dec: number }) {
  const b = rec.basic ?? {}
  const refs = rec.references ?? {}
  const ref = (bib: unknown) => <Ref bibcode={bib} refs={refs} />
  const otypes = rec.otypes ?? []
  const typeOf = (code: unknown) => otypes.find((o) => o.otype === code)
  const main = typeOf(b.otype)
  const sraDec = num(b.ra) !== null && num(b.dec) !== null

  const adopted: ReactNode[][] = [
    ['Object type', <>{text(main?.description ?? b.otype_label)} <Code>{b.otype}</Code>{b.otype_is_candidate === 1 ? ' (candidate)' : ''}
      {b.otype_path ? <span style={{ opacity: 0.6 }}> · {text(b.otype_path)}</span> : null}</>, '—', '—'],
    ['Position', sraDec ? <>{num(b.ra)!.toFixed(6)}, {num(b.dec)!.toFixed(6)}{ellipse(b.coo_err_maj, b.coo_err_min, b.coo_err_angle, 'mas')}
      <span style={{ opacity: 0.6 }}> · {offsetArcsec(ra, dec, num(b.ra)!, num(b.dec)!).toFixed(2)}″ from this source</span>
      {b.coo_wavelength ? <span style={{ opacity: 0.6 }}> · wavelength class {text(b.coo_wavelength)}</span> : null}</> : '—',
     text(b.coo_qual), ref(b.coo_bibcode)],
  ]
  if (num(b.rvz_redshift) !== null || num(b.rvz_radvel) !== null) {
    // The error is in the units of the stored type: for type z it equals the z measurement's error (e.g. PG 1218+304,
    // 0.0005), although the schema labels rvz_err km/s.
    const err = num(b.rvz_err) !== null ? ` ± ${prec(b.rvz_err, b.rvz_err_prec)}` : ''
    const isZ = b.rvz_type === 'z'
    adopted.push(['Redshift / velocity', <>
      z = {prec(b.rvz_redshift, b.rvz_redshift_prec)}{isZ ? err : ''}
      {num(b.rvz_radvel) !== null ? `, radial velocity ${prec(b.rvz_radvel, b.rvz_radvel_prec)}${isZ ? '' : err} km/s` : ''}
      <span style={{ opacity: 0.6 }}>{b.rvz_type ? ` · stored as ${text(b.rvz_type)}` : ''}{b.rvz_wavelength ? ` · wavelength class ${text(b.rvz_wavelength)}` : ''}
        {b.rvz_nature ? ` · nature ${text(b.rvz_nature)}` : ''}</span></>, text(b.rvz_qual), ref(b.rvz_bibcode)])
  }
  if (b.sp_type) adopted.push(['Spectral type', text(b.sp_type), text(b.sp_qual), ref(b.sp_bibcode)])
  if (b.morph_type) adopted.push(['Morphological type', text(b.morph_type), text(b.morph_qual), ref(b.morph_bibcode)])
  if (b.plx_value !== null && b.plx_value !== undefined) adopted.push(['Parallax',
      `${prec(b.plx_value, b.plx_prec)}${b.plx_err !== null ? ` ± ${prec(b.plx_err, b.plx_err_prec)}` : ''} mas`, text(b.plx_qual), ref(b.plx_bibcode)])
  if (b.pmra !== null && b.pmra !== undefined) adopted.push(['Proper motion',
      <>{prec(b.pmra, b.pmra_prec)}, {prec(b.pmdec, b.pmdec_prec)} mas/yr (RA, Dec){ellipse(b.pm_err_maj, b.pm_err_min, b.pm_err_angle, 'mas/yr')}</>,
      text(b.pm_qual), ref(b.pm_bibcode)])
  if (b.galdim_majaxis !== null && b.galdim_majaxis !== undefined) adopted.push(['Angular size',
      `${b.galdim_majaxis} × ${b.galdim_minaxis ?? '—'} arcmin${b.galdim_angle !== null ? `, PA ${b.galdim_angle}°` : ''}${b.galdim_wavelength ? ` · wavelength class ${b.galdim_wavelength}` : ''}`,
      text(b.galdim_qual), ref(b.galdim_bibcode)])

  return (
    <>
      <Section title="SIMBAD's adopted values">
        <Table head={['Quantity', 'Value', 'Quality', 'Reference']} rows={adopted} />
        <Facts items={[
          ['References in SIMBAD', b.nbref === null ? '—' : String(b.nbref)],
          ['Record last modified', text(b.update_date)],
          ['Fetched from SIMBAD', rec.fetched_utc],
        ]} />
      </Section>

      <Section title={`Object types (${otypes.length})`}>
        {otypes.length ? (
          <Table head={['Type', 'Candidate', 'From identifier', 'From paper']}
                 rows={[...otypes].sort((x, y) => String(x.path).localeCompare(String(y.path))).map((o) => {
                   const origin = parseOrigin(o.origin)
                   return [<>{text(o.description ?? o.label)} <Code>{o.otype}</Code></>, o.is_candidate === 1 ? 'yes' : 'no',
                           origin ? (origin.id ? <Code>{origin.id}</Code> : '—') : text(o.origin),
                           origin?.bibcode ? ref(origin.bibcode) : '—']
                 })} />
        ) : <None />}
        <Note>Each type SIMBAD attaches to the object, and why: the identifier whose catalogue implies it, the paper that
          reports it, or both, as SIMBAD records them.</Note>
      </Section>

      <Identifiers rows={rec.identifiers ?? []} />

      <Measurements title="Redshift and velocity measurements" rows={rec.velocities ?? []} refOf={ref}
        head={['Type', 'Value', 'Error', 'Quality', 'Domain', 'Nature', 'Remark']}
        cells={(v) => [text(v.veltype), prec(v.velvalue, v.velvalue_prec), prec(v.meanerror, v.meanerror_prec),
                       [v.qual, v.quality].filter((q) => q !== null && q !== undefined).join(' / ') || '—',
                       text(v.wdomain), text(v.nature), [v.remark, v.remarks].filter(Boolean).join(' ') || '—']} />
      <Measurements title="Spectral types" rows={rec.sptypes ?? []} refOf={ref}
        head={['Type', 'Dispersive system', 'Note']} cells={(s) => [text(s.sptype), text(s.dispsystem), text(s.mssnote)]} />
      <Measurements title="Proper motions" rows={rec.proper_motions ?? []} refOf={ref}
        head={['pmRA (mas/yr)', 'pmDec (mas/yr)', 'System']}
        cells={(p) => [pm(p.pmra, p.pmra_prec, p.pmra_err, p.pmra_err_prec), pm(p.pmde, p.pmde_prec, p.pmde_err, p.pmde_err_prec), text(p.coosystem)]} />
      <Measurements title="Parallaxes" rows={rec.parallaxes ?? []} refOf={ref}
        head={['Parallax (mas)', 'Observatory']} cells={(p) => [pm(p.plx, p.plx_prec, p.plx_err, null), text(p.obscode)]} />
      <Measurements title="Photometry" rows={rec.fluxes ?? []} refOf={ref}
        head={['Filter', 'Value', 'System', 'Quality']}
        cells={(f) => [<>{text(f.filter)} <span style={{ opacity: 0.6 }}>{text(f.filter_description)}</span></>,
                       `${pm(f.flux, f.flux_prec, f.flux_err, f.flux_err_prec)}${f.unit ? ` ${f.unit}` : ''}`,
                       f.system ? (FLUX_SYSTEM[String(f.system)] ?? text(f.system)) : '—', text(f.qual)]} />

      <Section title={`Papers cited above (${Object.keys(refs).length})`}>
        {Object.keys(refs).length ? (
          <Table head={['Bibcode', 'Year', 'Title']}
                 rows={Object.entries(refs).sort(([, x], [, y]) => Number(y.year) - Number(x.year))
                   .map(([bib, r]) => [<Ref bibcode={bib} refs={{}} />, text(r.year), text(r.title)])} />
        ) : <None />}
      </Section>

      <Note>Quality letters, wavelength classes and the nature and remark codes are SIMBAD's own, shown as given.
        Bibcodes link to ADS. Record from SIMBAD's TAP service, {rec.fetched_utc}.</Note>
    </>
  )
}

/** Identifiers grouped by catalogue acronym (an identifier is the acronym, then the designation in that catalogue). */
function Identifiers({ rows }: { rows: SimbadRow[] }) {
  const groups = new Map<string, string[]>()
  for (const r of rows) {
    const id = String(r.id ?? '')
    const acronym = id.startsWith('[') && id.includes(']') ? id.slice(0, id.indexOf(']') + 1) : id.split(' ')[0]
    groups.set(acronym, [...(groups.get(acronym) ?? []), id])
  }
  const sorted = [...groups.entries()].sort(([a], [b]) => a.localeCompare(b))
  return (
    <Section title={`Identifiers (${rows.length} in ${groups.size} catalogues)`}>
      {rows.length ? (
        <Fold summary={<span style={{ opacity: 0.8 }}>{sorted.map(([a]) => a).join(' · ')}</span>}>
          <Table head={['Catalogue', 'Identifiers']} mono
                 rows={sorted.map(([a, ids]) => [a, ids.sort().join(', ')])} />
        </Fold>
      ) : <None />}
    </Section>
  )
}

/** A measurement table with its reference column, or nothing if SIMBAD lists none. */
function Measurements({ title, rows, head, cells, refOf }: {
  title: string; rows: SimbadRow[]; head: string[]; cells: (r: SimbadRow) => ReactNode[]; refOf: (b: unknown) => ReactNode
}) {
  if (!rows.length) return null
  return (
    <Section title={`${title} (${rows.length})`}>
      <Table head={[...head, 'Reference']} rows={rows.map((r) => [...cells(r), refOf(r.bibcode)])} />
    </Section>
  )
}

function Ref({ bibcode, refs }: { bibcode: unknown; refs: Record<string, SimbadRow> }) {
  if (bibcode === null || bibcode === undefined || bibcode === '') return <>—</>
  const bib = String(bibcode)
  const r = refs[bib]
  return (
    <a href={`${ADS_URL}${encodeURIComponent(bib)}/abstract`} target="_blank" rel="noreferrer"
       title={r ? `${r.title ?? ''} (${r.year ?? ''})` : undefined} style={{ fontFamily: 'ui-monospace, monospace', fontSize: 12 }}>{bib}</a>
  )
}

function Code({ children }: { children: ReactNode }) {
  return <span style={{ fontFamily: 'ui-monospace, monospace', fontSize: 12, opacity: 0.7 }}>{children}</span>
}

/** SIMBAD's object-type origin, "from id <identifier>", "from bibcode ; bibcode=<b>" or both; null if it is neither form. */
export function parseOrigin(origin: unknown): { id: string | null; bibcode: string | null } | null {
  const m = /^from (?:id (.+?)|bibcode)(?: ; bibcode=(\S+))?$/.exec(String(origin ?? '').trim())
  return m ? { id: m[1] ?? null, bibcode: m[2] ?? null } : null
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const text = (v: unknown): string => (v === null || v === undefined || v === '' ? '—' : String(v))

/** A value printed to SIMBAD's stored precision (its `_prec` column: decimals), as stored if none is given. */
function prec(v: unknown, decimals: unknown): string {
  const x = num(v)
  if (x === null) return '—'
  const d = num(decimals)
  return d !== null && d >= 0 && d <= 20 ? x.toFixed(d) : String(x)
}

const pm = (v: unknown, vp: unknown, e: unknown, ep: unknown) => `${prec(v, vp)}${num(e) !== null ? ` ± ${prec(e, ep)}` : ''}`

function ellipse(maj: unknown, min: unknown, angle: unknown, unit: string): string {
  return num(maj) === null ? '' : ` (error ellipse ${maj} × ${min ?? '—'} ${unit}${num(angle) !== null ? `, PA ${angle}°` : ''})`
}
