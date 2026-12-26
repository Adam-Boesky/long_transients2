/** What AGN-DB's columns and codes mean, for showing a source's full AGN-DB row to a person.
 *
 *  AGN-DB v1.0 (Peca et al. 2026, arXiv:2609.04322) merges 118 AGN catalogues. Every quantity X is
 *  stored as X_all (one value per contributing catalogue), X_origin (those catalogues' IDs, aligned
 *  with X_all), often X_merged (the adopted value) and e_X_merged / e_X_all (uncertainties). The
 *  definitions here are the paper's Table 3 (columns), Table 4 (bands) and Section III.3 (match
 *  tiers); the catalogue names and citations are AGN-DB's reference table
 *  (alessandropeca.com/agndb_pages/source_table_ref.html). Anything not defined there is shown as
 *  stored, never interpreted.
 *
 *  Our parquet came from AGN-DB's CSV through a case-insensitive import, which renamed the second
 *  of each case-colliding column to end in "_1": U_mag_*_1 is Johnson U (u_mag_* is SDSS u), the
 *  same for R and I, G_mag_*_1 is Gaia G (g_mag_* is SDSS g), and 1450mag_*_1 is the apparent
 *  1450 Å magnitude (1450Mag_* the absolute one). Checked against each column's source catalogues. */

export const AGN_DB_PAPER = 'https://arxiv.org/abs/2609.04322'
export const AGN_DB_CATALOG_TABLE = 'https://alessandropeca.com/agndb_pages/source_table_ref.html'

export type Fields = Record<string, unknown>

export interface CatalogInfo { name: string; reference: string; added: string }

/** AGN-DB catalogue ID -> name, citation and the AGN-DB version that added it. Some catalogues
 *  were ingested as several tables, so share a name under different IDs. */
export const CATALOGS: Record<number, CatalogInfo> = {
  0: { name: "2MRS", reference: "Zaw et al 2019", added: "1.0" },
  1: { name: "2QZ", reference: "Croom et al 2004", added: "1.0" },
  2: { name: "2SLAQ", reference: "Croom et al 2004", added: "1.0" },
  3: { name: "3FGL Fermi cleanups 2", reference: "Paiano et al 2017, 2019", added: "1.0" },
  4: { name: "belladitta19", reference: "Belladitta et al 2019", added: "1.0" },
  5: { name: "3LAC", reference: "Ackermann et al 2015", added: "1.0" },
  6: { name: "3LAC", reference: "Ackermann et al 2015", added: "1.0" },
  7: { name: "3LAC", reference: "Ackermann et al 2015", added: "1.0" },
  8: { name: "4XMM_DR10", reference: "Webb et al 2020", added: "1.0" },
  9: { name: "AGNELA", reference: "Agnello et al 2018", added: "1.0" },
  10: { name: "ALMA_decarli", reference: "Decarli et al 2018", added: "1.0" },
  11: { name: "ATLAS", reference: "Mao et al 2012", added: "1.0" },
  12: { name: "BAHM", reference: "Banerji et al 2015", added: "1.0" },
  13: { name: "BASS", reference: "Koss et al 2017", added: "1.0" },
  14: { name: "BAT-105M", reference: "Oh et al 2018", added: "1.0" },
  15: { name: "BGGFC", reference: "Boutsia et al 2018", added: "1.0" },
  16: { name: "BGGFC", reference: "Boutsia et al 2018", added: "1.0" },
  17: { name: "C-COSM", reference: "Marchesi et al 2016", added: "1.0" },
  18: { name: "CDFS7", reference: "Luo et al 2017", added: "1.0" },
  19: { name: "ChaMP", reference: "Trichas et al 2012", added: "1.0" },
  20: { name: "DEEP", reference: "Newman et al 2013", added: "1.0" },
  21: { name: "DR16Q", reference: "Lyke et al 2020", added: "1.0" },
  22: { name: "DUHIZ", reference: "Wang et al 2017", added: "1.0" },
  23: { name: "DUHIZ", reference: "Wang et al 2017", added: "1.0" },
  24: { name: "DUz6", reference: "Wang et al 2019", added: "1.0" },
  25: { name: "DUz6", reference: "Wang et al 2019", added: "1.0" },
  26: { name: "ELQS-N", reference: "Schindler et al 2018", added: "1.0" },
  27: { name: "ELQS-S", reference: "Schindler et al 2019", added: "1.0" },
  28: { name: "FISCBA", reference: "Fischer et al 1998", added: "1.0" },
  29: { name: "4FGL3", reference: "Pena-Herazo et al 2022", added: "1.0" },
  30: { name: "GL-DB", reference: "Lemon et al 2018", added: "1.0" },
  31: { name: "GLIKMAN", reference: "Glikman et al 2018", added: "1.0" },
  32: { name: "GaiaUnwise", reference: "Shu et al 2019", added: "1.0" },
  33: { name: "HELLAS2XMM", reference: "Cocchia et al 2007", added: "1.0" },
  34: { name: "HELLAS2XMM", reference: "Cocchia et al 2007", added: "1.0" },
  35: { name: "IANTEG", reference: "Masetti et al 2013", added: "1.0" },
  36: { name: "IBIS", reference: "Malizia et al 2012, Krivonos et al 2012", added: "1.0" },
  37: { name: "J1030", reference: "Nanni et al 2020, Marchesi et al 2021", added: "1.0" },
  38: { name: "IKEDA", reference: "Ikeda et al 2017", added: "1.0" },
  39: { name: "belladitta20", reference: "Belladitta et al 2020", added: "1.0" },
  40: { name: "LSSA", reference: "Lucey et al 2018", added: "1.0" },
  41: { name: "MFJC", reference: "McGreer et al 2018", added: "1.0" },
  42: { name: "MFJC", reference: "McGreer et al 2018", added: "1.0" },
  43: { name: "MHH", reference: "Meusinger et al 2011", added: "1.0" },
  44: { name: "MZZ", reference: "Marano et al 1988", added: "1.0" },
  45: { name: "NBCKDE", reference: "Richards et al 2009", added: "1.0" },
  46: { name: "NBCKv3", reference: "Richards et al 2015", added: "1.0" },
  47: { name: "OVRLAP", reference: "Jiang et al 2015", added: "1.0" },
  48: { name: "OzDES", reference: "Tie et al 2017", added: "1.0" },
  49: { name: "4LAC", reference: "Ajello et al 2022", added: "1.0" },
  50: { name: "PHILLI", reference: "Phillips et al 2000", added: "1.0" },
  51: { name: "PS1", reference: "Banados et al 2016", added: "1.0" },
  52: { name: "PS1", reference: "Banados et al 2016", added: "1.0" },
  53: { name: "PS1MAZ", reference: "Mazzucchelli et al 2017", added: "1.0" },
  54: { name: "QUBNIR", reference: "Cupani et al 2022", added: "1.0" },
  55: { name: "PSO", reference: "Venemans et al 2015", added: "1.0" },
  56: { name: "RLQ", reference: "Tuccillo et al 2015", added: "1.0" },
  57: { name: "S82X", reference: "LaMassa et al 2016", added: "1.0" },
  58: { name: "QUBRF", reference: "Guarneri et al 2022", added: "1.0" },
  59: { name: "SDLENS", reference: "Williams et al 2018", added: "1.0" },
  60: { name: "SDSSHI", reference: "Jiang et al 2016", added: "1.0" },
  61: { name: "SIX", reference: "Bottaccini et al 2012", added: "1.0" },
  62: { name: "SPIDERS DR14", reference: "Coffey et al 2019", added: "1.0" },
  63: { name: "SPIDERS DR14", reference: "Coffey et al 2019", added: "1.0" },
  64: { name: "SPIN19", reference: "Spiniello et al 2019", added: "1.0" },
  65: { name: "SQLS", reference: "Inada et al 2012", added: "1.0" },
  66: { name: "SQLS", reference: "Inada et al 2012", added: "1.0" },
  67: { name: "SUV", reference: "Yang et al 2017", added: "1.0" },
  68: { name: "SUV", reference: "Yang et al 2017", added: "1.0" },
  69: { name: "SXDF", reference: "Simpson et al 2012", added: "1.0" },
  70: { name: "SXDS", reference: "Akiyama et al 2015", added: "1.0" },
  71: { name: "SXDS", reference: "Akiyama et al 2015", added: "1.0" },
  72: { name: "UFS", reference: "Glikman et al 2013", added: "1.0" },
  73: { name: "UFS", reference: "Glikman et al 2013", added: "1.0" },
  74: { name: "ULTRA", reference: "Wu et al 2015", added: "1.0" },
  75: { name: "VAQL", reference: "Schechter et al 2017", added: "1.0" },
  76: { name: "VDES2", reference: "Reed et al 2019", added: "1.0" },
  77: { name: "VIKING", reference: "Venemans et al 2015", added: "1.0" },
  78: { name: "VIPERS", reference: "Scodeggio et al 2018", added: "1.0" },
  79: { name: "VMC", reference: "Ivanov et al 2016", added: "1.0" },
  80: { name: "WARSAW", reference: "Kostrzewa-Rutkowska et al 2018", added: "1.0" },
  81: { name: "WISEA", reference: "Secrest et al 2015", added: "1.0" },
  82: { name: "WOLF1", reference: "Wolf et al 2018", added: "1.0" },
  83: { name: "XLSS", reference: "Stalin et al 2010", added: "1.0" },
  84: { name: "XMM-XXL", reference: "Liu et al 2016", added: "1.0" },
  85: { name: "XMMSMC", reference: "Maitra et al 2019", added: "1.0" },
  86: { name: "XMSS", reference: "Barcons et al 2007", added: "1.0" },
  87: { name: "XWAS", reference: "Esquej et al 2013", added: "1.0" },
  88: { name: "YQLF", reference: "Yang et al 2018", added: "1.0" },
  89: { name: "eHAQ", reference: "Krogager et al 2016", added: "1.0" },
  90: { name: "eHAQ", reference: "Krogager et al 2016", added: "1.0" },
  91: { name: "AllBRICQS", reference: "Onken et al 2023", added: "1.0" },
  92: { name: "z6.51", reference: "Fan et al 2019", added: "1.0" },
  93: { name: "Dart", reference: "Hviding et al 2018", added: "1.0" },
  94: { name: "COMP2CAT", reference: "Jimenez-Gallardo et al 2019", added: "1.0" },
  95: { name: "eFEDS", reference: "Liu et al 2022", added: "1.0" },
  96: { name: "AT20G", reference: "Mahony et al 2011", added: "1.0" },
  97: { name: "REDt", reference: "Temple et al 2019", added: "1.0" },
  98: { name: "YSZ", reference: "Yuan et al 2016", added: "1.0" },
  99: { name: "CSC2.0", reference: "Evans et al 2024", added: "1.0" },
  100: { name: "Quaia", reference: "Storey-Fisher et al 2024", added: "1.0" },
  101: { name: "HETDEX_HDR4", reference: "Liu et al 2025", added: "1.0" },
  102: { name: "4FGL_DR4", reference: "Ballet et al 2023", added: "1.0" },
  103: { name: "NLSy1_DR17", reference: "Paliya et al 2024", added: "1.0" },
  104: { name: "HETDEX_LOFAR", reference: "Davis et al 2024", added: "1.0" },
  105: { name: "LoTSS_DR2", reference: "Hardcastle et al 2023, 2025", added: "1.0" },
  106: { name: "Swift_BAT_157", reference: "Lien et al 2025", added: "1.0" },
  107: { name: "BASS_DR2", reference: "Koss et al 2022", added: "1.0" },
  108: { name: "6dFGS_AGN", reference: "Chen et al 2022", added: "1.0" },
  109: { name: "CatGlobe", reference: "Fu et al 2024, 2025", added: "1.0" },
  110: { name: "NuSTAR_NSS80", reference: "Greenwell et al 2024", added: "1.0" },
  111: { name: "SHELLQs", reference: "Matsuoka et al 2022, 2025", added: "1.0" },
  112: { name: "Stripe82X_DR3", reference: "LaMassa et al 2024", added: "1.0" },
  113: { name: "Stripe82XL", reference: "Peca et al 2024", added: "1.0" },
  114: { name: "SDSS_DR19Q", reference: "Almeida et al 2025", added: "1.0" },
  115: { name: "LAMOST_DR10", reference: "Lyu et al 2025", added: "1.0" },
  116: { name: "DESI_DR1", reference: "DESI Collaboration 2025", added: "1.0" },
  117: { name: "eRASS1_merged", reference: "Merloni et al 2024, Salvato et al 2025", added: "1.0" },
}

/** AGN-DB's standardized classification labels (Section II.2). */
export const CLASS_LABELS: Record<string, string> = {
  type1: 'Type 1 AGN (broad lines)',
  type2: 'Type 2 AGN (narrow lines)',
  generic_agn: 'AGN (type not specified)',
  blazar: 'Blazar',
  'dual/merger': 'Dual AGN, merging pair or interaction',
  galaxy: 'Galaxy (incl. starburst)',
  cluster: 'Galaxy cluster or group',
  star: 'Star',
  lens_system: 'Gravitationally lensed system',
  unknown: 'Unknown (the catalogue reports an ambiguous or unknown class)',
}

/** The five classification schemes, in AGN-DB's priority order for the best class. The generic
 *  scheme has no native sub-labels. */
export const CLASS_SCHEMES: { key: string; label: string; hasSub: boolean }[] = [
  { key: 'spec_class', label: 'Spectroscopic', hasSub: true },
  { key: 'SED_class', label: 'SED fit', hasSub: true },
  { key: 'xray_class', label: 'X-ray', hasSub: true },
  { key: 'image_class', label: 'Imaging (visual inspection)', hasSub: true },
  { key: 'gen_class', label: 'Generic (method not stated)', hasSub: false },
]

/** f_best_Z: which kind of redshift the best redshift is. */
export const BEST_Z_KIND: Record<number, string> = {
  1: 'spectroscopic', 2: 'photometric', 3: 'generic (method not stated)',
}

/** The redshift arrays. Only the photometric ones have min/max bounds, which have no origin column. */
export const REDSHIFTS: { key: string; label: string; bounds: boolean }[] = [
  { key: 'spec_Z', label: 'Spectroscopic', bounds: false },
  { key: 'phot_Z', label: 'Photometric', bounds: true },
  { key: 'Z', label: 'Generic (method not stated)', bounds: false },
]

/** match_quality_tier (Section III.3.6). P_rel is the relative probability of the accepted hypothesis. */
export const MATCH_TIERS: Record<string, string> = {
  secure: 'Secure: P_rel ≥ 0.9 (≥ 0.5 when the association spans three or more catalogues)',
  reliable: 'Reliable: P_rel ≥ 0.5 (≥ 0.1 for three or more catalogues)',
  possible: 'Possible: accepted, below the reliable thresholds',
  unsure: 'Single catalogue: a candidate association was evaluated and none accepted',
  isolated: 'Single catalogue: no counterpart in another catalogue within the search radius',
}

/** star_flag (Section III.4). "none" is no flag. */
export const STAR_FLAGS: Record<string, string> = {
  confirmed: 'Spectroscopically confirmed star',
  likely: 'Likely star: only stellar photometric classifications and no X-ray counterpart',
  unlikely: 'Photometric stellar candidate kept as a probable AGN because it has an X-ray counterpart',
}

export interface Band { key: string; suffix: string; label: string; band: string; facility: string }

/** The AB magnitudes (Table 4), with the "_1" columns explained above. */
export const MAGNITUDES: Band[] = [
  { key: 'FUV_mag', suffix: '', label: 'FUV', band: '0.13–0.18 µm', facility: 'GALEX' },
  { key: 'NUV_mag', suffix: '', label: 'NUV', band: '0.18–0.28 µm', facility: 'GALEX' },
  { key: '1450mag', suffix: '_1', label: '1450 Å, apparent', band: 'rest frame', facility: '' },
  { key: '1450Mag', suffix: '', label: '1450 Å, absolute', band: 'rest frame', facility: '' },
  { key: 'u_mag', suffix: '', label: 'SDSS u', band: '0.36 µm', facility: 'SDSS' },
  { key: 'g_mag', suffix: '', label: 'SDSS g', band: '0.47 µm', facility: 'SDSS' },
  { key: 'r_mag', suffix: '', label: 'SDSS r', band: '0.62 µm', facility: 'SDSS' },
  { key: 'i_mag', suffix: '', label: 'SDSS i', band: '0.75 µm', facility: 'SDSS' },
  { key: 'z_mag', suffix: '', label: 'SDSS z', band: '0.89 µm', facility: 'SDSS' },
  { key: 'U_mag', suffix: '_1', label: 'Johnson U', band: '0.37 µm', facility: 'CFHT' },
  { key: 'B_mag', suffix: '', label: 'Johnson B', band: '0.44 µm', facility: 'CFHT' },
  { key: 'V_mag', suffix: '', label: 'Johnson V', band: '0.55 µm', facility: 'CFHT' },
  { key: 'R_mag', suffix: '_1', label: 'Johnson R', band: '0.70 µm', facility: 'CFHT' },
  { key: 'I_mag', suffix: '_1', label: 'Johnson I', band: '0.90 µm', facility: 'CFHT' },
  { key: 'G_mag', suffix: '_1', label: 'Gaia G', band: '0.33–1.05 µm', facility: 'Gaia' },
  { key: 'GBP_mag', suffix: '', label: 'Gaia BP', band: '0.33–0.68 µm', facility: 'Gaia' },
  { key: 'GRP_mag', suffix: '', label: 'Gaia RP', band: '0.63–1.05 µm', facility: 'Gaia' },
  { key: 'Y_mag', suffix: '', label: 'Y', band: '1.02 µm', facility: '2MASS, VISTA' },
  { key: 'J_mag', suffix: '', label: 'J', band: '1.25 µm', facility: '2MASS, VISTA' },
  { key: 'H_mag', suffix: '', label: 'H', band: '1.65 µm', facility: '2MASS, VISTA' },
  { key: 'K_mag', suffix: '', label: 'K', band: '2.19 µm', facility: '2MASS, VISTA' },
  { key: 'W1_mag', suffix: '', label: 'W1', band: '3.4 µm', facility: 'WISE' },
  { key: 'W2_mag', suffix: '', label: 'W2', band: '4.6 µm', facility: 'WISE' },
  { key: 'W3_mag', suffix: '', label: 'W3', band: '12 µm', facility: 'WISE' },
  { key: 'W4_mag', suffix: '', label: 'W4', band: '22 µm', facility: 'WISE' },
]

/** X-ray and gamma-ray bands, xfN (Table 4). countsN and xcrN use the same N. */
export const XRAY_BANDS: Record<number, { band: string; facility: string }> = {
  1: { band: '0.1–2.4 keV (2RXS)', facility: 'ROSAT' },
  2: { band: '0.2–12 keV (4XMM)', facility: 'XMM-Newton' },
  3: { band: '2–12 keV (XMMSL)', facility: 'XMM-Newton' },
  4: { band: '0.5–10 keV', facility: 'XMM-Newton, Chandra' },
  5: { band: '0.5–2 keV', facility: 'XMM-Newton, eROSITA' },
  6: { band: '0.5–4.5 keV (4XMM)', facility: 'XMM-Newton' },
  7: { band: '0.5–7 keV (CSC)', facility: 'Chandra' },
  8: { band: '14–195 keV (BAT)', facility: 'Swift' },
  9: { band: '2–10 keV', facility: 'XMM-Newton, Chandra' },
  10: { band: '0.2–2 keV (XMMSL)', facility: 'XMM-Newton' },
  11: { band: '2–7 keV (CSC)', facility: 'Chandra' },
  12: { band: '0.1–100 GeV (4FGL, 4LAC)', facility: 'Fermi' },
  13: { band: '4.5–7.5 keV', facility: 'XMM-Newton' },
  14: { band: '0.2–0.5 keV (4XMM)', facility: 'XMM-Newton' },
  15: { band: '0.5–1 keV', facility: 'eROSITA, XMM-Newton' },
  16: { band: '1–2 keV', facility: 'eROSITA, XMM-Newton' },
  17: { band: '2–4.5 keV (4XMM)', facility: 'XMM-Newton' },
  18: { band: '4.5–12 keV (4XMM)', facility: 'XMM-Newton' },
  20: { band: '1.2–2 keV (CSC)', facility: 'Chandra' },
  21: { band: '0.5–1.2 keV (CSC)', facility: 'Chandra' },
  22: { band: '0.2–0.5 keV (CSC)', facility: 'Chandra' },
  23: { band: '0.1–10 keV (CSC)', facility: 'Chandra' },
  24: { band: '18–55 keV (SIX)', facility: 'Swift, INTEGRAL' },
  25: { band: '2.3–5 keV (eFEDS)', facility: 'eROSITA' },
  27: { band: '0.2–2.3 keV (eRASS1)', facility: 'eROSITA' },
  28: { band: '2–5 keV (eRASS1)', facility: 'eROSITA' },
  29: { band: '5–8 keV (eRASS1)', facility: 'eROSITA' },
  30: { band: '3–8 keV', facility: 'NuSTAR' },
  31: { band: '8–24 keV', facility: 'NuSTAR' },
  32: { band: '3–24 keV', facility: 'NuSTAR' },
}

/** X-ray hardness ratios (H - S)/(H + S), HRN: the hard / soft band pair (Table 4). */
export const HARDNESS_RATIOS: Record<number, { band: string; facility: string }> = {
  1: { band: '0.5–1 / 0.2–0.5 keV', facility: 'XMM-Newton' },
  2: { band: '1–2 / 0.5–1 keV', facility: 'XMM-Newton' },
  3: { band: '2–4.5 / 1–2 keV', facility: 'XMM-Newton' },
  4: { band: '4.5–12 / 2–4.5 keV', facility: 'XMM-Newton' },
  5: { band: '2–7 / 1.2–2 keV', facility: 'Chandra' },
  6: { band: '2–7 / 0.5–1.2 keV', facility: 'Chandra' },
  7: { band: '1.2–2 / 0.5–1.2 keV', facility: 'Chandra' },
  8: { band: '2–4.5 / 0.5–2 keV', facility: 'XMM-Newton' },
  9: { band: '2–7 / 0.5–2 keV', facility: 'Chandra' },
}

/** Infrared-to-radio flux densities, rfM (Table 4). */
export const RADIO_IR_BANDS: Record<number, { band: string; facility: string }> = {
  5: { band: '1.4 GHz (20 cm; FIRST)', facility: 'VLA' },
  7: { band: '24 µm (MIPS)', facility: 'Spitzer' },
  8: { band: '250 µm (SPIRE)', facility: 'Herschel' },
  10: { band: '3.6 µm (IRAC 1)', facility: 'Spitzer' },
  11: { band: '350 µm (SPIRE)', facility: 'Herschel' },
  12: { band: '4.5 µm (IRAC 2)', facility: 'Spitzer' },
  14: { band: '500 µm (SPIRE)', facility: 'Herschel' },
  15: { band: '8.0 µm (IRAC 4)', facility: 'Spitzer' },
  16: { band: '5.8 µm (IRAC 3)', facility: 'Spitzer' },
  18: { band: '20 GHz (1.5 cm; AT20G)', facility: 'ATCA' },
  19: { band: '8.4 GHz (3.6 cm; AT20G)', facility: 'ATCA' },
  20: { band: '4.8 GHz (6.2 cm; AT20G)', facility: 'ATCA' },
  21: { band: '144 MHz (2.1 m; LoTSS DR2)', facility: 'LOFAR' },
}

// ── reading a row ────────────────────────────────────────────────────────────

/** A catalogue ID's name, or the bare ID if AGN-DB's table does not list it. */
export function catalogName(id: number | null): string {
  if (id === null) return '—'
  const c = CATALOGS[id]
  return c ? c.name : `catalogue #${id}`
}

const list = (v: unknown): unknown[] | null => (Array.isArray(v) ? v : null)
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

/** One catalogue's value of a quantity. */
export interface Entry { value: unknown; error: number | null; catalog: number | null }

/** A quantity's adopted value and its per-catalogue values. `used` collects every column read,
 *  so whatever the page does not lay out can still be shown. */
export interface Quantity { merged: number | null; mergedError: number | null; entries: Entry[] }

export function quantity(fields: Fields, key: string, suffix: string, used: Set<string>): Quantity | null {
  const names = { all: `${key}_all${suffix}`, origin: `${key}_origin${suffix}`, eAll: `e_${key}_all${suffix}`,
                  merged: `${key}_merged${suffix}`, eMerged: `e_${key}_merged${suffix}` }
  Object.values(names).forEach((n) => used.add(n))
  const all = list(fields[names.all]) ?? []
  const origin = list(fields[names.origin])
  const errs = list(fields[names.eAll])
  // Pair values with catalogues only when the arrays line up, which AGN-DB guarantees; a
  // mismatch would mean a value could be credited to the wrong catalogue.
  const aligned = origin !== null && origin.length === all.length
  const entries = all.map((value, i) => ({
    value,
    error: errs && errs.length === all.length ? num(errs[i]) : null,
    catalog: aligned ? num(origin[i]) : null,
  })).filter((e) => e.value !== null)
  const merged = num(fields[names.merged])
  if (!entries.length && merged === null) return null
  return { merged, mergedError: num(fields[names.eMerged]), entries }
}

/** The contributing catalogues, with each one's position. `origin`, ra_all and dec_all are aligned. */
export function members(fields: Fields, used: Set<string>): { catalog: number; ra: number | null; dec: number | null }[] {
  ;['origin', 'ra_all', 'dec_all'].forEach((n) => used.add(n))
  const origin = list(fields.origin) ?? []
  const ra = list(fields.ra_all), dec = list(fields.dec_all)
  const aligned = ra?.length === origin.length && dec?.length === origin.length
  return origin.map((c, i) => ({ catalog: Number(c), ra: aligned ? num(ra![i]) : null, dec: aligned ? num(dec![i]) : null }))
}

/** Angular offset in arcsec of (ra, dec) from (ra0, dec0), small-angle. */
export function offsetArcsec(ra0: number, dec0: number, ra: number, dec: number): number {
  const dra = ((ra - ra0 + 540) % 360) - 180
  return Math.hypot(dra * Math.cos((dec0 * Math.PI) / 180), dec - dec0) * 3600
}

/** A log10 quantity as a linear number in scientific notation, e.g. -14.47 -> "3.39 × 10⁻¹⁵". */
export function fromLog(log10: number): string {
  if (log10 >= -2 && log10 < 4) return (10 ** log10).toPrecision(3)
  let exp = Math.floor(log10)
  let mant = 10 ** (log10 - exp)
  if (mant.toFixed(2) === '10.00') { mant = 1; exp += 1 }                       // 9.996 rounds up a decade
  const sup = String(exp).replace(/-/g, '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)])
  return `${mant.toFixed(2)} × 10${sup}`
}
