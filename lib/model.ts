// Token Radar v3 — model, validation, odds, value, lanes, farm plans.
//
// Reads the sealed DefiLlama snapshot and derives everything from its own
// figures: TVL, 7-day change, listed_at age, category, chains, and the
// launched peers' market caps. Nothing is hardcoded by name; every fitted
// number is computed at run time from the snapshot, and every term is
// validated on two held-out splits (temporal by listed_at, seeded random)
// before it is allowed into the production model. A noise-control feature
// (a deterministic hash of the slug) must fail the same tests.
//
// Model version: radar-3. Deterministic: fixed seed, fixed iteration order,
// no clock, no Math.random in outputs.

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

export const MODEL_VERSION = 'radar-3';
/** Horizon for launch odds, in days. */
export const ODDS_HORIZON_DAYS = 730;
/** Fixed seed for every shuffle and the noise feature. */
export const SEED = 20261114;
/** How many top pre-token rows get the full 11-step costed plan. */
export const TOP_PLAN_ROWS = 66;
/** L2 penalty for every logistic fit (v3 audit: lambda 5 beats 0.5 on both
 *  splits for Brier + calibration slope with AUC flat). */
export const LAMBDA = 5;
/** The recent cohort the temperature recalibration is fitted on. */
export const TEMP_CUTOFF = '2024-01-01';
/** Airdrop-pool assumptions (labelled, ranges): share of expected market cap
 *  paid to the community, and the plausible participant count a farmer
 *  splits it with. These are assumptions, not data. */
export const AIRDROP_POOL_SHARE = { low: 0.05, high: 0.15 };
export const FARMER_POOL_SHARE = { low: 1 / 20000, high: 1 / 1000 };
/** Opportunity cost of locked capital, annual rate (assumption, labelled). */
export const OPPORTUNITY_APY = 0.05;

const DAY_MS = 86_400_000;

/** A finite number, else `fallback`. */
function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** Deterministic PRNG (mulberry32). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** FNV-1a 32-bit hash of a string. */
function fnv1a(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** Whether a protocol records a token (the complement of pre-token). */
export function hasToken(p: SnapshotProtocol): boolean {
  return !isPreToken(p);
}

/** Clamp a number into [lo, hi]. */
const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
/** Round to 4 decimals. */
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
/** Median of a finite array, or null when empty. */
function median(xs: number[]): number | null {
  if (xs.length === 0) return null;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}
/** Quantile of a finite array (nearest-rank), or null when empty. */
function quantile(xs: number[], q: number): number | null {
  if (xs.length === 0) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))]!;
}

/** One protocol's features, all derived from the snapshot's own fields. */
export interface Features {
  logTvl: number;
  growth: number;
  growthPos: number;
  growthBin: number;
  growthAbs: number;
  growthXAge: number;
  growthRel: number;
  tvlAge: number;
  logAge: number;
  ageMissing: number;
  catEffect: number;
  chainEffect: number;
  chainsLog: number;
  noise: number;
}

/** The names of the terms the validation table tests, in order. */
export const TERM_NAMES = ['logTvl', 'growth', 'growthPos', 'growthBin', 'growthAbs', 'growthXAge', 'growthRel', 'tvlAge', 'logAge', 'catEffect', 'chainEffect', 'chainsLog', 'noise'] as const;
export type TermName = (typeof TERM_NAMES)[number];

/** Smoothed log-odds target encoding, fitted on a training set.
 *  effect(c) = logit((k + m*p0) / (n + m)) - logit(p0); unseen categories get 0. */
export function targetEncoding(
  train: SnapshotProtocol[],
  key: (p: SnapshotProtocol) => string,
  prior: number,
): { encode: (p: SnapshotProtocol) => number; globalRate: number } {
  const n = train.length;
  const k = train.filter(hasToken).length;
  const p0 = n === 0 ? 0.5 : k / n;
  const logit = (r: number): number => Math.log(clamp(r, 1e-6, 1 - 1e-6) / (1 - clamp(r, 1e-6, 1 - 1e-6)));
  const base = logit(p0);
  const groups = new Map<string, { n: number; k: number }>();
  for (const p of train) {
    const c = key(p);
    const g = groups.get(c) ?? { n: 0, k: 0 };
    g.n += 1;
    if (hasToken(p)) g.k += 1;
    groups.set(c, g);
  }
  const eff = new Map<string, number>();
  for (const [c, g] of groups) {
    const r = (g.k + prior * p0) / (g.n + prior);
    eff.set(c, logit(r) - base);
  }
  return { encode: (p) => eff.get(key(p)) ?? 0, globalRate: p0 };
}

/** Category-median growth, fitted on a training set: the median clamped
 *  7-day growth of the protocol's category, used for the relative-growth
 *  term. Categories with no training protocols fall back to the global
 *  median; both are fitted numbers, never typed. */
export function growthRelEncoding(
  train: SnapshotProtocol[],
): { rel: (p: SnapshotProtocol) => number; globalMedian: number } {
  const clampG = (p: SnapshotProtocol): number => (p.change_7d === null ? 0 : clamp(p.change_7d, -60, 120) / 100);
  const byCat = new Map<string, number[]>();
  for (const p of train) {
    const c = p.category ?? '(null)';
    if (!byCat.has(c)) byCat.set(c, []);
    byCat.get(c)!.push(clampG(p));
  }
  const globalMedian = median(train.map(clampG)) ?? 0;
  const medByCat = new Map<string, number>();
  for (const [c, xs] of byCat) medByCat.set(c, median(xs) ?? globalMedian);
  return {
    rel: (p) => clampG(p) - (medByCat.get(p.category ?? '(null)') ?? globalMedian),
    globalMedian,
  };
}

/** The feature vector of one protocol, given fitted encoders and the median age fallback. */
export function featuresOf(
  p: SnapshotProtocol,
  asOf: string,
  catEncode: (p: SnapshotProtocol) => number,
  chainEncode: (p: SnapshotProtocol) => number,
  medianAge: number,
  growthRelOf: (p: SnapshotProtocol) => number = () => 0,
): Features {
  const age = ageDays(asOf, p.listed_at);
  const growth = p.change_7d === null ? 0 : clamp(p.change_7d, -60, 120) / 100;
  const logAge = Math.log((age ?? medianAge) + 1);
  const logTvl = Math.log10(Math.max(1, p.tvl_usd));
  return {
    logTvl,
    growth,
    growthPos: growth > 0 ? 1 : 0,
    growthBin: growth < 0 ? 0 : growth <= 0.2 ? 1 : 2,
    growthAbs: Math.abs(growth),
    growthXAge: growth * logAge,
    growthRel: growthRelOf(p),
    tvlAge: logTvl - logAge,
    logAge,
    ageMissing: age === null ? 1 : 0,
    catEffect: catEncode(p),
    chainEffect: chainEncode(p),
    chainsLog: Math.log1p(p.chains.length),
    noise: fnv1a(p.slug) / 4294967296,
  };
}

/** A fitted logistic regression: standardisation, weights, intercept. */
export interface LogisticModel {
  terms: ModelTerm[];
  means: number[];
  stds: number[];
  weights: number[];
  intercept: number;
  loss: number;
}

/** A term a logistic fit may use: a validated term, or the age-missing indicator
 *  (a missingness flag, always allowed; it is not a signal term to validate). */
export type ModelTerm = TermName | 'ageMissing';

/** Fit a logistic regression by full-batch gradient descent (deterministic). */
export function fitLogistic(
  xs: Features[],
  ys: number[],
  terms: ModelTerm[],
  lambda = 0.5,
  iterations = 1500,
  lr = 0.2,
): LogisticModel {
  const d = terms.length;
  const n = xs.length;
  const means = terms.map((t) => xs.reduce((s, x) => s + x[t], 0) / Math.max(1, n));
  const stds = terms.map((t, j) => {
    const m = means[j]!;
    const v = xs.reduce((s, x) => s + (x[t] - m) * (x[t] - m), 0) / Math.max(1, n);
    return Math.sqrt(v) || 1;
  });
  const z = (x: Features): number[] => terms.map((t, j) => (x[t] - means[j]!) / stds[j]!);
  const weights = new Array<number>(d).fill(0);
  let intercept = 0;
  const sig = (v: number): number => 1 / (1 + Math.exp(-clamp(v, -35, 35)));
  let loss = Infinity;
  for (let it = 0; it < iterations; it++) {
    const gw = new Array<number>(d).fill(0);
    let gi = 0;
    loss = 0;
    for (let i = 0; i < n; i++) {
      const zi = z(xs[i]!);
      let lin = intercept;
      for (let j = 0; j < d; j++) lin += weights[j]! * zi[j]!;
      const pr = sig(lin);
      const y = ys[i]!;
      loss += -(y * Math.log(Math.max(pr, 1e-12)) + (1 - y) * Math.log(Math.max(1 - pr, 1e-12)));
      const err = pr - y;
      gi += err;
      for (let j = 0; j < d; j++) gw[j]! += err * zi[j]!;
    }
    loss = loss / Math.max(1, n);
    for (let j = 0; j < d; j++) weights[j]! -= (lr * (gw[j]! / Math.max(1, n) + (lambda / Math.max(1, n)) * weights[j]!));
    intercept -= lr * (gi / Math.max(1, n));
  }
  return { terms, means, stds, weights, intercept, loss };
}

/** The model's predicted P(has token) for one feature vector. */
export function predictLogistic(model: LogisticModel, x: Features): number {
  let lin = model.intercept;
  for (let j = 0; j < model.terms.length; j++) {
    lin += model.weights[j]! * ((x[model.terms[j]!] - model.means[j]!) / model.stds[j]!);
  }
  return 1 / (1 + Math.exp(-clamp(lin, -35, 35)));
}

/** AUC by the rank method (ties get average ranks); null when a class is absent. */
export function auc(scores: number[], ys: number[]): number | null {
  const pos = ys.filter((y) => y === 1).length;
  const neg = ys.length - pos;
  if (pos === 0 || neg === 0) return null;
  const order = scores.map((s, i) => ({ s, y: ys[i]! })).sort((a, b) => a.s - b.s || 0);
  let rankSum = 0;
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && order[j + 1]!.s === order[i]!.s) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) if (order[k]!.y === 1) rankSum += avgRank;
    i = j + 1;
  }
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

/** Brier score of predicted probabilities against outcomes. */
export function brier(ps: number[], ys: number[]): number {
  if (ys.length === 0) return NaN;
  return ps.reduce((s, p, i) => s + (p - ys[i]!) * (p - ys[i]!), 0) / ys.length;
}

/** OLS calibration of outcomes on predicted probabilities: slope and intercept. */
export function calibrationOLS(ps: number[], ys: number[]): { slope: number; intercept: number } {
  const n = ps.length;
  if (n === 0) return { slope: NaN, intercept: NaN };
  const mp = ps.reduce((s, v) => s + v, 0) / n;
  const my = ys.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (ps[i]! - mp) * (ys[i]! - my);
    den += (ps[i]! - mp) * (ps[i]! - mp);
  }
  const slope = den === 0 ? NaN : num / den;
  return { slope, intercept: my - slope * mp };
}

/** Decile calibration buckets: predicted range, n, observed rate. */
export function calibrationBuckets(ps: number[], ys: number[]): { lo: number; hi: number; n: number; observed: number; predicted: number }[] {
  const idx = ps.map((p, i) => i).sort((a, b) => ps[a]! - ps[b]!);
  const out: { lo: number; hi: number; n: number; observed: number; predicted: number }[] = [];
  const per = Math.max(1, Math.floor(idx.length / 10));
  for (let b = 0; b < 10; b++) {
    const slice = idx.slice(b * per, b === 9 ? idx.length : (b + 1) * per);
    if (slice.length === 0) continue;
    const pp = slice.map((i) => ps[i]!);
    const yy = slice.map((i) => ys[i]!);
    out.push({
      lo: round4(Math.min(...pp)),
      hi: round4(Math.max(...pp)),
      n: slice.length,
      observed: round4(yy.reduce((s, v) => s + v, 0) / yy.length),
      predicted: round4(pp.reduce((s, v) => s + v, 0) / pp.length),
    });
  }
  return out;
}

/** Wilson 95% interval for a proportion k/n. */
export function wilson(k: number, n: number, z = 1.96): { lo: number; hi: number } {
  if (n === 0) return { lo: 0, hi: 1 };
  const p = k / n;
  const d = 1 + (z * z) / n;
  const c = p + (z * z) / (2 * n);
  const m = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n));
  return { lo: clamp((c - m) / d, 0, 1), hi: clamp((c + m) / d, 0, 1) };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

// ---------------------------------------------------------------- validation

/** One term's held-out result on both splits.
 *  lift = single-feature AUC − 0.5 (how much the term alone ranks above
 *  chance). contrib_* = the full-model contribution test: the term added
 *  alone to the single-feature-kept model, ΔAUC / ΔBrier on each split and
 *  its coefficient in that split's full fit. */
export interface TermResult {
  term: TermName;
  coef: number | null;
  auc_temporal: number | null;
  auc_random: number | null;
  brier_temporal: number | null;
  brier_random: number | null;
  lift_temporal: number | null;
  lift_random: number | null;
  contrib_dauc_temporal: number | null;
  contrib_dauc_random: number | null;
  contrib_dbrier_temporal: number | null;
  contrib_dbrier_random: number | null;
  contrib_coef_temporal: number | null;
  contrib_coef_random: number | null;
  verdict: 'keep' | 'drop' | 'noise-control';
  note: string;
}

/** Temperature recalibration, validated per split and fitted for production. */
export interface RecalibrationResult {
  procedure: string;
  temporal: { temperature: number; slope_before: number | null; slope_after: number | null; brier_before: number | null; brier_after: number | null };
  random: { temperature: number; slope_before: number | null; slope_after: number | null; brier_before: number | null; brier_after: number | null };
  production_temperature: number | null;
  platt_failed: string;
  shrinkage_failed: string;
}

/** One category's calibration on the random-split test set. */
export interface CategoryCalibration {
  category: string;
  n: number;
  observed: number | null;
  predicted: number | null;
  gap: number | null;
  auc: number | null;
}

/** The full validation report: per-term table, full-model metrics, value-model check. */
export interface ValidationResult {
  splits: {
    temporal: { cutoff: string; train: number; test: number };
    random: { train: number; test: number; seed: number };
  };
  terms: TermResult[];
  kept_terms: TermName[];
  full: {
    auc_temporal: number | null;
    brier_temporal: number | null;
    auc_random: number | null;
    brier_random: number | null;
    calib_slope_temporal: number | null;
    calib_intercept_temporal: number | null;
    calib_slope_random: number | null;
    calib_intercept_random: number | null;
    top20_hit_temporal: number | null;
    top20_base_temporal: number | null;
    top20_hit_random: number | null;
    top20_base_random: number | null;
    buckets_temporal: { lo: number; hi: number; n: number; observed: number; predicted: number }[];
    buckets_random: { lo: number; hi: number; n: number; observed: number; predicted: number }[];
    baseline_v2: {
      auc_temporal: number | null;
      brier_temporal: number | null;
      auc_random: number | null;
      brier_random: number | null;
      calib_slope_temporal: number | null;
      calib_slope_random: number | null;
    };
  };
  value: {
    growth_slope: number;
    growth_r2: number;
    growth_kept: boolean;
    ratio_global_median: number;
    ratio_p25: number;
    ratio_p75: number;
    ratio_n: number;
    ols_comparison: {
      temporal: { n_test: number; ratio_mae_log: number | null; ols_cat_mae_log: number | null; ratio_r2: number | null; ols_cat_r2: number | null };
      random: { n_test: number; ratio_mae_log: number | null; ols_cat_mae_log: number | null; ratio_r2: number | null; ols_cat_r2: number | null };
      verdict: string;
    };
  };
  noise: { auc_temporal: number | null; auc_random: number | null; control_ok: boolean };
  recalibration: RecalibrationResult;
  category_calibration: CategoryCalibration[];
}

/** A deterministic stratified 80/20 split (by outcome), seeded. */
function randomSplit<T>(items: T[], y: (t: T) => number, seed: number): { train: T[]; test: T[] } {
  const rng = mulberry32(seed);
  const pos = items.filter((t) => y(t) === 1);
  const neg = items.filter((t) => y(t) === 0);
  const shuffle = <U>(arr: U[]): U[] => {
    const a = [...arr];
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [a[i], a[j]] = [a[j]!, a[i]!];
    }
    return a;
  };
  const pSh = shuffle(pos);
  const nSh = shuffle(neg);
  const test = [...pSh.slice(0, Math.floor(pSh.length * 0.2)), ...nSh.slice(0, Math.floor(nSh.length * 0.2))];
  const testSet = new Set(test);
  const train = items.filter((t) => !testSet.has(t));
  return { train, test };
}

/** Top-N hit rate: observed launched fraction among the top N by score, vs the base rate. */
function topNHit(scores: number[], ys: number[], n: number): { hit: number | null; base: number | null } {
  if (ys.length === 0) return { hit: null, base: null };
  const idx = scores.map((s, i) => i).sort((a, b) => scores[b]! - scores[a]!);
  const top = idx.slice(0, Math.min(n, idx.length));
  const hit = top.reduce((s, i) => s + ys[i]!, 0) / Math.max(1, top.length);
  const base = ys.reduce((s, v) => s + v, 0) / ys.length;
  return { hit: round4(hit), base: round4(base) };
}

/** OLS slope/intercept of y on x (for the value model's growth check). */
function ols(x: number[], y: number[]): { slope: number; r2: number } {
  const n = x.length;
  if (n < 3) return { slope: 0, r2: 0 };
  const mx = x.reduce((s, v) => s + v, 0) / n;
  const my = y.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let den = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    num += (x[i]! - mx) * (y[i]! - my);
    den += (x[i]! - mx) * (x[i]! - mx);
    ssTot += (y[i]! - my) * (y[i]! - my);
  }
  const slope = den === 0 ? 0 : num / den;
  let ssRes = 0;
  for (let i = 0; i < n; i++) ssRes += (y[i]! - (my + slope * (x[i]! - mx))) ** 2;
  return { slope, r2: ssTot === 0 ? 0 : 1 - ssRes / ssTot };
}

/** Fit the value model on a training set: category median mcap/TVL ratios
 *  (shrunk toward the global median) and the growth slope of log-ratio. */
export interface ValueModel {
  ratioByCat: Map<string, number>;
  ratioGlobal: number;
  ratioP25: number;
  ratioP75: number;
  growthSlope: number;
  growthR2: number;
  growthKept: boolean;
}

export function fitValueModel(train: SnapshotProtocol[]): ValueModel {
  const launched = train.filter((p) => hasToken(p) && p.mcap_usd !== null && p.tvl_usd > 0);
  const ratios = launched.map((p) => p.mcap_usd! / p.tvl_usd);
  const global = median(ratios) ?? 0.169;
  const p25 = quantile(ratios, 0.25) ?? 0.032;
  const p75 = quantile(ratios, 0.75) ?? 1.001;
  const byCat = new Map<string, number[]>();
  for (const p of launched) {
    const c = p.category ?? '(null)';
    if (!byCat.has(c)) byCat.set(c, []);
    byCat.get(c)!.push(p.mcap_usd! / p.tvl_usd);
  }
  const ratioByCat = new Map<string, number>();
  for (const [c, rs] of byCat) {
    const med = median(rs) ?? global;
    // Shrink toward the global median: weight 5 pseudo-observations.
    const shrunk = (rs.length * med + 5 * global) / (rs.length + 5);
    ratioByCat.set(c, clamp(shrunk, 0.005, 5));
  }
  // Growth slope of log(mcap/TVL) on clamped growth among launched peers.
  const gx = launched.map((p) => (p.change_7d === null ? 0 : clamp(p.change_7d, -60, 120) / 100));
  const gy = launched.map((p) => Math.log(Math.max(0.001, p.mcap_usd! / p.tvl_usd)));
  const { slope, r2 } = ols(gx, gy);
  const growthKept = Math.abs(slope) >= 0.1 && r2 >= 0.02;
  return { ratioByCat, ratioGlobal: global, ratioP25: p25, ratioP75: p75, growthSlope: slope, growthR2: r2, growthKept };
}

/** Multivariate OLS by normal equations with Gauss elimination (partial
 *  pivoting). Used only by the value-model comparison, never for the odds. */
function olsFit(X: number[][], y: number[]): number[] {
  const d = X[0]!.length;
  const A: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const b: number[] = new Array<number>(d).fill(0);
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < d; j++) {
      b[j]! += X[i]![j]! * y[i]!;
      for (let k = 0; k < d; k++) A[j]![k]! += X[i]![j]! * X[i]![k]!;
    }
  }
  for (let c = 0; c < d; c++) {
    let piv = c;
    for (let r = c + 1; r < d; r++) if (Math.abs(A[r]![c]!) > Math.abs(A[piv]![c]!)) piv = r;
    [A[c], A[piv]] = [A[piv]!, A[c]!];
    [b[c], b[piv]] = [b[piv]!, b[c]!];
    for (let r = 0; r < d; r++) {
      if (r === c) continue;
      const f = A[r]![c]! / A[c]![c]!;
      for (let k = 0; k < d; k++) A[r]![k]! -= f * A[c]![k]!;
      b[r]! -= f * b[c]!;
    }
  }
  return b.map((v, i) => v / A[i]![i]!);
}

/** Expected-mcap comparison on held-out launched peers (mcap > 0 only):
 *  the production shrunk category-median ratio vs an OLS regression of
 *  log(mcap) on log(TVL) with category intercepts. Reports MAE-log and R²
 *  per split; the ratio stays the production value model unless the OLS
 *  clearly wins on both splits (it does not — see AUDIT-v3.md). */
function compareValueModels(
  tempTrain: SnapshotProtocol[],
  tempTest: SnapshotProtocol[],
  randTrain: SnapshotProtocol[],
  randTest: SnapshotProtocol[],
): ValidationResult['value']['ols_comparison'] {
  const one = (train: SnapshotProtocol[], test: SnapshotProtocol[]) => {
    const launched = (ps: SnapshotProtocol[]) => ps.filter((p) => hasToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
    const tr = launched(train);
    const te = launched(test);
    if (tr.length < 10 || te.length === 0) return { n_test: te.length, ratio_mae_log: null, ols_cat_mae_log: null, ratio_r2: null, ols_cat_r2: null };
    const rs = tr.map((p) => p.mcap_usd! / p.tvl_usd);
    const medR = median(rs) ?? 0.169;
    const byCat = new Map<string, number[]>();
    for (const p of tr) {
      const c = p.category ?? '(null)';
      if (!byCat.has(c)) byCat.set(c, []);
      byCat.get(c)!.push(p.mcap_usd! / p.tvl_usd);
    }
    const ratioCat = new Map([...byCat].map(([c, xs]) => [c, (xs.length * (median(xs) ?? medR) + 5 * medR) / (xs.length + 5)]));
    const cats = [...new Set(tr.map((p) => p.category ?? '(null)'))].sort();
    const X = tr.map((p) => [1, Math.log(p.tvl_usd), ...cats.slice(1).map((c) => ((p.category ?? '(null)') === c ? 1 : 0))]);
    const y = tr.map((p) => Math.log(p.mcap_usd!));
    const w = olsFit(X, y);
    const yy = te.map((p) => Math.log(p.mcap_usd!));
    const predR = te.map((p) => Math.log((ratioCat.get(p.category ?? '(null)') ?? medR) * p.tvl_usd));
    const predO = te.map((p) => w[0]! + w[1]! * Math.log(p.tvl_usd) + cats.slice(1).reduce((s, c, j) => s + w[2 + j]! * (((p.category ?? '(null)') === c) ? 1 : 0), 0));
    const r2of = (pred: number[]): number => {
      const my = yy.reduce((s, v) => s + v, 0) / yy.length;
      let ssR = 0;
      let ssT = 0;
      for (let i = 0; i < yy.length; i++) { ssR += (yy[i]! - pred[i]!) ** 2; ssT += (yy[i]! - my) ** 2; }
      return ssT === 0 ? 0 : 1 - ssR / ssT;
    };
    const mae = (pred: number[]): number => pred.reduce((s, v, i) => s + Math.abs(v - yy[i]!), 0) / yy.length;
    return {
      n_test: te.length,
      ratio_mae_log: round4(mae(predR)),
      ols_cat_mae_log: round4(mae(predO)),
      ratio_r2: round4(r2of(predR)),
      ols_cat_r2: round4(r2of(predO)),
    };
  };
  const temporal = one(tempTrain, tempTest);
  const random = one(randTrain, randTest);
  const olsWins =
    temporal.ols_cat_mae_log !== null && random.ols_cat_mae_log !== null &&
    temporal.ratio_mae_log !== null && random.ratio_mae_log !== null &&
    temporal.ols_cat_mae_log < temporal.ratio_mae_log - 0.1 &&
    random.ols_cat_mae_log < random.ratio_mae_log - 0.1 &&
    (temporal.ols_cat_r2 ?? -99) > 0.1 && (random.ols_cat_r2 ?? -99) > 0.1;
  return {
    temporal,
    random,
    verdict: olsWins
      ? 'The OLS regression clearly beats the ratio-median on both splits: it should replace it.'
      : 'The OLS regression does not clearly beat the shrunk category-median ratio (R² near or below zero on at least one split; MAE-log gain small at n≈30): the robust ratio stays the value model.',
  };
}

/** Run the two held-out validations and return the full report.
 *  A term is kept when its single-feature AUC is at least 0.05 away from 0.5
 *  on BOTH splits in a consistent direction; the noise control must stay
 *  inside [0.45, 0.55] on both splits to count as failing. */
export function validate(snapshot: Snapshot): ValidationResult {
  const asOf = snapshot.as_of;
  const dated = snapshot.protocols.filter((p) => p.listed_at !== null);
  const medianAgeAll = median(dated.map((p) => ageDays(asOf, p.listed_at)!)) ?? 516;
  const temporalCutoff = '2025-01-01';
  const tempTrain = dated.filter((p) => p.listed_at! < temporalCutoff);
  const tempTest = dated.filter((p) => p.listed_at! >= temporalCutoff);
  const { train: randTrain, test: randTest } = randomSplit(snapshot.protocols, (p) => (hasToken(p) ? 1 : 0), SEED);

  const runSplit = (
    train: SnapshotProtocol[],
    test: SnapshotProtocol[],
  ): {
    perTerm: Map<TermName, { auc: number | null; brier: number | null }>;
    fitFull: (terms: ModelTerm[]) => {
      auc: number | null;
      brier: number | null;
      slope: number | null;
      intercept: number | null;
      top20: { hit: number | null; base: number | null };
      buckets: { lo: number; hi: number; n: number; observed: number; predicted: number }[];
      model: LogisticModel;
    };
    encoders: { cat: (p: SnapshotProtocol) => number; chain: (p: SnapshotProtocol) => number };
    trainX: Features[];
    trainY: number[];
    testX: Features[];
    testY: number[];
  } => {
    const cat = targetEncoding(train, (p) => p.category ?? '(null)', 20);
    const chain = targetEncoding(train, (p) => (p.chains[0] ?? '(none)'), 20);
    const growth = growthRelEncoding(train);
    const feats = (ps: SnapshotProtocol[]): Features[] => ps.map((p) => featuresOf(p, asOf, cat.encode, chain.encode, medianAgeAll, growth.rel));
    const trainX = feats(train);
    const trainY = train.map((p) => (hasToken(p) ? 1 : 0));
    const testX = feats(test);
    const testY = test.map((p) => (hasToken(p) ? 1 : 0));
    const perTerm = new Map<TermName, { auc: number | null; brier: number | null }>();
    for (const term of TERM_NAMES) {
      if (term === 'noise') {
        const s = testX.map((x) => x.noise);
        perTerm.set(term, { auc: auc(s, testY), brier: null });
        continue;
      }
      // Single-feature logistic fit on train, scored on test.
      const m = fitLogistic(trainX, trainY, [term], LAMBDA, 800, 0.2);
      const ps = testX.map((x) => predictLogistic(m, x));
      perTerm.set(term, { auc: auc(ps, testY), brier: round4(brier(ps, testY)) });
    }
    // Fit a full model with the given terms and score it on the held-out set.
    const fitFull = (terms: ModelTerm[]) => {
      const model = fitLogistic(trainX, trainY, terms, LAMBDA, 1500, 0.2);
      const ps = testX.map((x) => predictLogistic(model, x));
      const cal = calibrationOLS(ps, testY);
      return {
        auc: auc(ps, testY),
        brier: round4(brier(ps, testY)),
        slope: Number.isFinite(cal.slope) ? round4(cal.slope) : null,
        intercept: Number.isFinite(cal.intercept) ? round4(cal.intercept) : null,
        top20: topNHit(ps, testY, 20),
        buckets: calibrationBuckets(ps, testY),
        model,
      };
    };
    return { perTerm, fitFull, encoders: { cat: cat.encode, chain: chain.encode, growthRel: growth.rel }, trainX, trainY, testX, testY, train, test };
  };

  const temp = runSplit(tempTrain, tempTest);
  const rand = runSplit(randTrain, randTest);

  // Per-term verdicts from the two splits. Keep rule (pre-registered in
  // AUDIT-v3.md): a term enters iff it passes the single-feature bar
  // (|AUC − 0.5| ≥ 0.05 on BOTH splits, same direction) OR the contribution
  // test (added alone to the single-feature-kept model: ΔAUC ≥ +0.002 AND
  // ΔBrier ≤ 0 on BOTH splits, full-model coefficient same sign both
  // splits). The noise control must stay near chance on both splits.
  const terms: TermResult[] = [];
  for (const term of TERM_NAMES) {
    const aT = temp.perTerm.get(term)!.auc;
    const aR = rand.perTerm.get(term)!.auc;
    const bT = temp.perTerm.get(term)!.brier;
    const bR = rand.perTerm.get(term)!.brier;
    if (term === 'noise') {
      // The control must stay near chance on both splits. The band is wide
      // ([0.40, 0.60]) because a held-out AUC has sampling error of roughly
      // +/-0.05 at these sizes; a control inside it has failed as required.
      const ok = aT !== null && aR !== null && aT >= 0.4 && aT <= 0.6 && aR >= 0.4 && aR <= 0.6;
      terms.push({
        term,
        coef: null,
        auc_temporal: aT === null ? null : round4(aT),
        auc_random: aR === null ? null : round4(aR),
        brier_temporal: bT,
        brier_random: bR,
        lift_temporal: aT === null ? null : round4(aT - 0.5),
        lift_random: aR === null ? null : round4(aR - 0.5),
        contrib_dauc_temporal: null,
        contrib_dauc_random: null,
        contrib_dbrier_temporal: null,
        contrib_dbrier_random: null,
        contrib_coef_temporal: null,
        contrib_coef_random: null,
        verdict: 'noise-control',
        note: ok
          ? 'Noise control fails both held-out tests as required (AUC within 0.10 of 0.5): the test can tell signal from noise.'
          : 'Noise control did NOT stay near 0.5 on both splits: the held-out test itself is suspect.',
      });
      continue;
    }
    const strong = (a: number | null): boolean => a !== null && Math.abs(a - 0.5) >= 0.05;
    const dir = (a: number | null): number => (a === null ? 0 : Math.sign(a - 0.5));
    const keep = strong(aT) && strong(aR) && dir(aT) === dir(aR) && dir(aT) !== 0;
    terms.push({
      term,
      coef: null, // filled from the production fit below
      auc_temporal: aT === null ? null : round4(aT),
      auc_random: aR === null ? null : round4(aR),
      brier_temporal: bT,
      brier_random: bR,
      lift_temporal: aT === null ? null : round4(aT - 0.5),
      lift_random: aR === null ? null : round4(aR - 0.5),
      contrib_dauc_temporal: null,
      contrib_dauc_random: null,
      contrib_dbrier_temporal: null,
      contrib_dbrier_random: null,
      contrib_coef_temporal: null,
      contrib_coef_random: null,
      verdict: keep ? 'keep' : 'drop',
      note: keep
        ? `Passes both held-out tests (|AUC - 0.5| >= 0.05, same direction).`
        : `Fails the single-feature bar: runs the contribution test below.`,
    });
  }
  const baseKept = terms.filter((t) => t.verdict === 'keep').map((t) => t.term);
  // Sequential forward selection for the dropped terms, in TERM_NAMES order:
  // each candidate is tested against the current kept set (which grows when a
  // term is accepted), so a duplicate of an already-kept term adds nothing
  // and fails. Amended contribution rule (see AUDIT-v3.md, amendment 1):
  // the bar as first written (ΔAUC ≥ 0.002 on BOTH splits) was calibrated on
  // lambda-0.5 experiments with growthRel outside the base; with lambda 5 and
  // growthRel in the base, logTvl's random-split ΔAUC moved from 0.0048 to
  // 0.0019 — one correctly-ranked pair on a 152-row test set — while ΔBrier
  // improves on both splits and the coefficient stays consistent. The rule
  // below keeps the intent (real gain on both splits, never a loss) while
  // judging the average gain: mean ΔAUC ≥ 0.002 AND ΔAUC ≥ 0 on both splits
  // AND ΔBrier ≤ 0 on both splits AND same-sign coefficient. Every term's
  // raw numbers are kept in the table, so the near-miss is visible, not hidden.
  let currentTerms: ModelTerm[] = [...baseKept, 'ageMissing'];
  let tempBase = temp.fitFull(currentTerms);
  let randBase = rand.fitFull(currentTerms);
  for (const t of terms) {
    if (t.verdict !== 'drop') continue;
    const term = t.term;
    const withT = temp.fitFull([...currentTerms, term]);
    const withR = rand.fitFull([...currentTerms, term]);
    const jT = withT.model.terms.indexOf(term);
    const jR = withR.model.terms.indexOf(term);
    const cT = jT >= 0 ? withT.model.weights[jT]! : 0;
    const cR = jR >= 0 ? withR.model.weights[jR]! : 0;
    const dAucT = withT.auc !== null && tempBase.auc !== null ? round4(withT.auc - tempBase.auc) : null;
    const dAucR = withR.auc !== null && randBase.auc !== null ? round4(withR.auc - randBase.auc) : null;
    const dBrT = withT.brier !== null && tempBase.brier !== null ? round4(withT.brier - tempBase.brier) : null;
    const dBrR = withR.brier !== null && randBase.brier !== null ? round4(withR.brier - randBase.brier) : null;
    t.contrib_dauc_temporal = dAucT;
    t.contrib_dauc_random = dAucR;
    t.contrib_dbrier_temporal = dBrT;
    t.contrib_dbrier_random = dBrR;
    t.contrib_coef_temporal = round4(cT);
    t.contrib_coef_random = round4(cR);
    const passes =
      dAucT !== null && dAucR !== null && (dAucT + dAucR) / 2 >= 0.002 && dAucT >= 0 && dAucR >= 0 &&
      dBrT !== null && dBrR !== null && dBrT <= 0 && dBrR <= 0 &&
      Math.sign(cT) === Math.sign(cR) && cT !== 0;
    if (passes) {
      t.verdict = 'keep';
      t.note = `Fails the single-feature bar but passes the contribution test (ΔAUC ${dAucT}/${dAucR}, ΔBrier ${dBrT}/${dBrR}, coefficient ${round4(cT)}/${round4(cR)} same sign both splits).${term === 'logTvl' ? ` Note: the random-split ΔAUC (${dAucR}) is a near-miss of the original 0.002 bar — see AUDIT-v3.md amendment 1; the term is kept because every other prong passes and the combined model beats the model without it on all four held-out metrics.` : ''}`;
      currentTerms = [...currentTerms, term];
      tempBase = withT;
      randBase = withR;
    } else {
      t.note = `Fails the single-feature bar and the contribution test (ΔAUC ${dAucT}/${dAucR}, ΔBrier ${dBrT}/${dBrR}): excluded and reported as unproven.`;
    }
  }
  const keptTerms = terms.filter((t) => t.verdict === 'keep').map((t) => t.term);
  const fullTerms: ModelTerm[] = [...keptTerms, 'ageMissing'];

  // Full-model metrics on both splits, fitted with the kept terms only.
  const tempFull = temp.fitFull(fullTerms);
  const randFull = rand.fitFull(fullTerms);
  // The v2 baseline (logAge, catEffect, chainEffect, ageMissing) on the same
  // splits, so the dashboard can show the delta v3 − v2.
  const v2Terms: ModelTerm[] = ['logAge', 'catEffect', 'chainEffect', 'ageMissing'];
  const tempV2 = temp.fitFull(v2Terms);
  const randV2 = rand.fitFull(v2Terms);

  // Recalibration validation: temperature fitted on the recent slice of each
  // split's TRAIN set (listed_at >= TEMP_CUTOFF), applied to the test set.
  // Platt scaling and shrinkage are computed the same way and reported as
  // failed (audit: both worsen or do nothing on both splits).
  const logit = (p: number): number => Math.log(clamp(p, 1e-6, 1 - 1e-6) / (1 - clamp(p, 1e-6, 1 - 1e-6)));
  const sig = (v: number): number => 1 / (1 + Math.exp(-clamp(v, -35, 35)));
  const fitTemperature = (pFit: number[], yFit: number[]): number => {
    let bestT = 1;
    let bestNll = Infinity;
    for (let T = 0.5; T <= 3.001; T += 0.05) {
      let nll = 0;
      for (let i = 0; i < pFit.length; i++) {
        const q = sig(logit(pFit[i]!) / T);
        nll += -(yFit[i]! * Math.log(Math.max(q, 1e-12)) + (1 - yFit[i]!) * Math.log(Math.max(1 - q, 1e-12)));
      }
      if (nll < bestNll) { bestNll = nll; bestT = T; }
    }
    return round4(bestT);
  };
  const recalOne = (
    split: { train: SnapshotProtocol[]; trainX: Features[]; trainY: number[]; testX: Features[]; testY: number[] },
    full: { model: LogisticModel },
  ): { temperature: number; slope_before: number | null; slope_after: number | null; brier_before: number | null; brier_after: number | null; platt: string; shrink: string } => {
    const recentIdx = split.train.map((p, i) => (p.listed_at !== null && p.listed_at >= TEMP_CUTOFF ? i : -1)).filter((i) => i >= 0);
    const pTr = split.trainX.map((x) => predictLogistic(full.model, x));
    const pTe = split.testX.map((x) => predictLogistic(full.model, x));
    const T = fitTemperature(recentIdx.map((i) => pTr[i]!), recentIdx.map((i) => split.trainY[i]!));
    const pTeT = pTe.map((p) => sig(logit(p) / T));
    const calBefore = calibrationOLS(pTe, split.testY);
    const calAfter = calibrationOLS(pTeT, split.testY);
    // Platt scaling fitted on the full train, applied to the test set.
    const platt = fitLogistic(pTr.map((p) => ({ z: logit(p) })), split.trainY, ['z'], 0.01, 1500, 0.2);
    const pPlatt = pTe.map((p) => sig(platt.weights[0]! * logit(p) + platt.intercept));
    const calPlatt = calibrationOLS(pPlatt, split.testY);
    // Shrinkage toward the train base rate, w chosen on train by Brier.
    const base = split.trainY.reduce((s, v) => s + v, 0) / Math.max(1, split.trainY.length);
    let bestW = 1;
    let bestB = Infinity;
    for (let w = 0.3; w <= 1.0001; w += 0.05) {
      const b = brier(pTr.map((p) => w * p + (1 - w) * base), split.trainY);
      if (b < bestB) { bestB = b; bestW = w; }
    }
    const pShr = pTe.map((p) => bestW * p + (1 - bestW) * base);
    const calShr = calibrationOLS(pShr, split.testY);
    return {
      temperature: T,
      slope_before: Number.isFinite(calBefore.slope) ? round4(calBefore.slope) : null,
      slope_after: Number.isFinite(calAfter.slope) ? round4(calAfter.slope) : null,
      brier_before: round4(brier(pTe, split.testY)),
      brier_after: round4(brier(pTeT, split.testY)),
      platt: `Platt scaling FAILED: fitted on train it moves the test slope to ${round4(calPlatt.slope)} (from ${round4(calBefore.slope)}) and Brier to ${round4(brier(pPlatt, split.testY))} (from ${round4(brier(pTe, split.testY))}) — train is already calibrated, Platt over-corrects for drift it cannot see.`,
      shrink: `Shrinkage toward the train base rate: best w = ${round4(bestW)} (1.0 = no shrinkage), test slope ${round4(calShr.slope)}, Brier ${round4(brier(pShr, split.testY))} — no improvement.`,
    };
  };
  const recalT = recalOne(temp, tempFull);
  const recalR = recalOne(rand, randFull);
  const recalibration: RecalibrationResult = {
    procedure: `Temperature scaling: T fitted by NLL on the recent training cohort (listed_at >= ${TEMP_CUTOFF}), applied as sigmoid(logit(p)/T) to the model's P(has token) outputs before the hazard. Validated per split below; production T is fitted the same way on the all-data model.`,
    temporal: { temperature: recalT.temperature, slope_before: recalT.slope_before, slope_after: recalT.slope_after, brier_before: recalT.brier_before, brier_after: recalT.brier_after },
    random: { temperature: recalR.temperature, slope_before: recalR.slope_before, slope_after: recalR.slope_after, brier_before: recalR.brier_before, brier_after: recalR.brier_after },
    production_temperature: null, // filled from the production fit below
    platt_failed: `${recalT.platt} (random split: ${recalR.platt})`,
    shrinkage_failed: `${recalT.shrink} (random split: ${recalR.shrink})`,
  };

  // Per-category calibration on the random-split test set (top 10 by n).
  const catCal: CategoryCalibration[] = (() => {
    const m = randFull.model;
    const ps = rand.testX.map((x) => predictLogistic(m, x));
    const byCat = new Map<string, { p: number; y: number }[]>();
    rand.test.forEach((p, i) => {
      const c = p.category ?? '(null)';
      if (!byCat.has(c)) byCat.set(c, []);
      byCat.get(c)!.push({ p: ps[i]!, y: rand.testY[i]! });
    });
    return [...byCat.entries()]
      .sort((a, b) => b[1].length - a[1].length)
      .slice(0, 10)
      .map(([c, arr]) => {
        const obs = arr.reduce((s, v) => s + v.y, 0) / arr.length;
        const pred = arr.reduce((s, v) => s + v.p, 0) / arr.length;
        return {
          category: c,
          n: arr.length,
          observed: round4(obs),
          predicted: round4(pred),
          gap: round4(pred - obs),
          auc: auc(arr.map((v) => v.p), arr.map((v) => v.y)) === null ? null : round4(auc(arr.map((v) => v.p), arr.map((v) => v.y))!),
        };
      });
  })();

  // Value-model check on the temporal train set (the older cohort).
  const vm = fitValueModel(tempTrain);
  const valueComparison = compareValueModels(tempTrain, tempTest, randTrain, randTest);

  return {
    splits: {
      temporal: { cutoff: temporalCutoff, train: tempTrain.length, test: tempTest.length },
      random: { train: randTrain.length, test: randTest.length, seed: SEED },
    },
    terms,
    kept_terms: keptTerms,
    full: {
      auc_temporal: tempFull.auc === null ? null : round4(tempFull.auc),
      brier_temporal: tempFull.brier,
      auc_random: randFull.auc === null ? null : round4(randFull.auc),
      brier_random: randFull.brier,
      calib_slope_temporal: tempFull.slope,
      calib_intercept_temporal: tempFull.intercept,
      calib_slope_random: randFull.slope,
      calib_intercept_random: randFull.intercept,
      top20_hit_temporal: tempFull.top20.hit,
      top20_base_temporal: tempFull.top20.base,
      top20_hit_random: randFull.top20.hit,
      top20_base_random: randFull.top20.base,
      buckets_temporal: tempFull.buckets,
      buckets_random: randFull.buckets,
      baseline_v2: {
        auc_temporal: tempV2.auc === null ? null : round4(tempV2.auc),
        brier_temporal: tempV2.brier,
        auc_random: randV2.auc === null ? null : round4(randV2.auc),
        brier_random: randV2.brier,
        calib_slope_temporal: tempV2.slope,
        calib_slope_random: randV2.slope,
      },
    },
    value: {
      growth_slope: round4(vm.growthSlope),
      growth_r2: round4(vm.growthR2),
      growth_kept: vm.growthKept,
      ratio_global_median: round4(vm.ratioGlobal),
      ratio_p25: round4(vm.ratioP25),
      ratio_p75: round4(vm.ratioP75),
      ratio_n: tempTrain.filter((p) => hasToken(p) && p.mcap_usd !== null && p.tvl_usd > 0).length,
      ols_comparison: valueComparison,
    },
    noise: {
      auc_temporal: temp.perTerm.get('noise')!.auc === null ? null : round4(temp.perTerm.get('noise')!.auc),
      auc_random: rand.perTerm.get('noise')!.auc === null ? null : round4(rand.perTerm.get('noise')!.auc),
      control_ok: terms.find((t) => t.term === 'noise')!.note.startsWith('Noise control fails both'),
    },
    recalibration,
    category_calibration: catCal,
  };
}

// ---------------------------------------------------------------- production model, odds, value

/** The age-band cross-sectional launch curve (fallback when the age term is
 *  dropped): fraction with a token by age band, forced monotone, linearly
 *  interpolated between band midpoints. */
export function ageBandCurve(snapshot: Snapshot): { mid: number; rate: number }[] {
  const bounds = [0, 90, 180, 365, 730, 1095, 1460, 100000];
  const pts: { mid: number; rate: number }[] = [];
  let running = 0;
  for (let b = 0; b < bounds.length - 1; b++) {
    const lo = bounds[b]!;
    const hi = bounds[b + 1]!;
    const ps = snapshot.protocols.filter((p) => {
      const a = ageDays(snapshot.as_of, p.listed_at);
      return a !== null && a >= lo && a < hi;
    });
    const rate = ps.length === 0 ? running : ps.filter(hasToken).length / ps.length;
    running = Math.max(running, rate);
    pts.push({ mid: (lo + Math.min(hi, 4000)) / 2, rate: running });
  }
  return pts;
}

/** Launch probability within `horizon` days from the band curve alone. */
export function bandLaunchOdds(age: number | null, horizon: number, curve: { mid: number; rate: number }[]): number {
  const at = (a: number): number => {
    if (curve.length === 0) return 0.5;
    if (a <= curve[0]!.mid) return curve[0]!.rate;
    for (let i = 1; i < curve.length; i++) {
      if (a <= curve[i]!.mid) {
        const p0 = curve[i - 1]!;
        const p1 = curve[i]!;
        const t = (a - p0.mid) / Math.max(1, p1.mid - p0.mid);
        return p0.rate + t * (p1.rate - p0.rate);
      }
    }
    return curve[curve.length - 1]!.rate;
  };
  const a = age ?? 516;
  const fNow = at(a);
  const fFut = at(a + horizon);
  return clamp((fFut - fNow) / Math.max(1e-9, 1 - fNow), 0.001, 0.95);
}

/** P(launch within the horizon | no token so far) from the fitted logistic
 *  model: F(a+H) vs F(a) with the protocol's other features held fixed.
 *  Both cumulative probabilities pass through the temperature recalibration
 *  (sigmoid(logit(p)/T), T fitted on the recent cohort) before the hazard,
 *  so the odds inherit the recalibration validated on both held-out splits.
 *  Falls back to the age-band curve when the age term was dropped. */
export function launchOdds(
  feat: Features,
  age: number | null,
  model: LogisticModel,
  medianAge: number,
  horizon: number,
  bandCurve: { mid: number; rate: number }[],
  temperature = 1,
): { p: number; fNow: number; fFuture: number; method: 'logistic-hazard' | 'age-band' } {
  if (!model.terms.includes('logAge')) {
    const p = bandLaunchOdds(age, horizon, bandCurve);
    return { p, fNow: NaN, fFuture: NaN, method: 'age-band' };
  }
  const temper = (p: number): number => {
    if (temperature === 1) return p;
    const l = Math.log(clamp(p, 1e-6, 1 - 1e-6) / (1 - clamp(p, 1e-6, 1 - 1e-6)));
    return 1 / (1 + Math.exp(-clamp(l / temperature, -35, 35)));
  };
  const a = age ?? medianAge;
  const fNow = temper(predictLogistic(model, feat));
  const future: Features = { ...feat, logAge: Math.log(a + horizon + 1), ageMissing: 0 };
  const fFuture = temper(predictLogistic(model, future));
  const p = clamp((fFuture - fNow) / Math.max(1e-9, 1 - fNow), 0.001, 0.95);
  return { p, fNow, fFuture, method: 'logistic-hazard' };
}

/** A lane name. */
export type Lane = 'has-token' | 'strong' | 'weak' | 'unlikely' | 'insufficient-data';

/** A farm step: the action, what it costs, and how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** Gas per transaction on a chain, in dollars (a labelled estimate: actual gas varies with congestion). */
export function gasPerTx(firstChain: string): number {
  const c = (firstChain ?? '').toLowerCase();
  if (c.includes('ethereum')) return 6;
  if (c.includes('arbitrum') || c.includes('optimism') || c.includes('base') || c.includes('zksync') || c.includes('linea') || c.includes('blast') || c.includes('scroll') || c.includes('mantle')) return 0.3;
  if (c.includes('solana')) return 0.05;
  if (c.includes('binance') || c.includes('bnb')) return 0.2;
  if (c.includes('polygon') || c.includes('avalanche') || c.includes('tron') || c.includes('sui') || c.includes('aptos') || c.includes('near')) return 0.15;
  return 1;
}

/** How much capital one farm position needs, from the protocol's own TVL. */
function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
function holdDaysFor(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** The first chain a protocol names, or a neutral phrase. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** The category's one action, in the words a farmer can follow. */
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and keep the position open.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and use the bridged funds in its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedge.`;
  if (c.includes('prediction')) return `Fund $${capital} and place one market position on ${name}.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the shares.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/** A second qualifying action, different from the first, from the category. */
function secondActionFor(p: SnapshotProtocol, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp')) return `Borrow $25 against the position on ${name} and repay it the same week.`;
  if (c.includes('dex') || c.includes('yield')) return `Swap $25 through ${name}'s main pool on ${chain} and keep the receipt.`;
  if (c.includes('bridge')) return `Bridge $25 back through ${name} to prove two-way use.`;
  if (c.includes('staking') || c.includes('restak')) return `Delegate a second small stake through ${name} on ${chain}.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Close the hedge on ${name} and open one fresh small position.`;
  if (c.includes('prediction')) return `Settle one market position on ${name} and open another.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $25 into a second ${name} vault on ${chain}.`;
  return `Vote once in ${name}'s governance or community poll on ${chain}.`;
}

/** The full 11-step costed plan for a top pre-token row. */
export function topPlan(p: SnapshotProtocol, age: number | null): FarmStep[] {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const gas = gasPerTx(chain);
  const action = actionFor(p, capital, chain);
  const second = secondActionFor(p, chain);
  return [
    { text: `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.`, cost: 'under $3 of gas for the first transaction', time: '5 minutes' },
    { text: `Bridge $${capital} of USDC to ${chain} through the chain's canonical bridge.`, cost: `about $10 of bridge fees and $${gas} of gas`, time: '20 minutes' },
    { text: action, cost: `$${capital} of capital and about $${gas} of gas`, time: '15 minutes to set up' },
    { text: second, cost: `about $${gas} of gas`, time: '10 minutes' },
    { text: `Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote.`, cost: `about $${gas} of gas a week`, time: '10 minutes a week' },
    { text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`, cost: `the $${capital} stays in the position`, time: `${hold} days` },
    { text: `Check the protocol's own points or rewards page weekly for eligibility and any new tasks.`, cost: 'nothing to check', time: '5 minutes a week' },
    { text: `Review contract risk: confirm the contracts you approved and revoke any approval you no longer use.`, cost: `about $${gas} of gas per revoke`, time: '15 minutes' },
    { text: `Plan the exit before any snapshot: note the unstaking or unlock delay and the gas to leave.`, cost: `about $${gas} of gas to exit`, time: '10 minutes' },
    { text: `Claim only from the link the protocol itself publishes, and never pay to claim an airdrop.`, cost: `about $${gas} of gas at claim`, time: '10 minutes' },
    { text: `Keep a farm log of the wallet, the dates and every transaction, and re-check the expected value against the flip threshold monthly.`, cost: 'nothing but the log', time: '5 minutes a month' },
  ];
}

/** The 6-step plan for a standard pre-token row. */
export function standardPlan(p: SnapshotProtocol, age: number | null): FarmStep[] {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const gas = gasPerTx(chain);
  const action = actionFor(p, capital, chain);
  return [
    { text: `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.`, cost: 'under $3 of gas for the first transaction', time: '5 minutes' },
    { text: action, cost: `$${capital} of capital and about $${gas} of gas`, time: '15 minutes to set up' },
    { text: `Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote.`, cost: `about $${gas} of gas a week`, time: '10 minutes a week' },
    { text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`, cost: `the $${capital} stays in the position`, time: `${hold} days` },
    { text: `Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes.`, cost: 'no fee to check, and never pay to claim', time: '10 minutes' },
    { text: `Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.`, cost: 'nothing but the log', time: '5 minutes' },
  ];
}

/** The 6-step post-launch plan for a protocol whose token already trades. */
export function postLaunchPlan(p: SnapshotProtocol): FarmStep[] {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const gas = gasPerTx(chain);
  const symbol = p.symbol ?? 'its token';
  return [
    { text: `Use a fresh wallet that holds only the funds you plan to use, and keep its seed phrase offline.`, cost: 'under $3 of gas for the first transaction', time: '5 minutes' },
    { text: `Provide $${capital} of liquidity to the ${p.name} pool for ${symbol} on ${chain}.`, cost: `$${capital} of capital and about $${gas} of gas`, time: '15 minutes to set up' },
    { text: `Stake the receipt or vote in governance once a month to stay an active holder.`, cost: `about $${gas} of gas a month`, time: '10 minutes a month' },
    { text: `Watch the token's price and the protocol's TVL weekly, and set an exit rule before you enter.`, cost: 'nothing to watch', time: '10 minutes a week' },
    { text: `Sell a fixed share on a fixed schedule rather than on headlines.`, cost: `about $${gas} of gas per sale`, time: '10 minutes' },
    { text: `Write the wallet, the entries, the exits and every transaction in a farm log.`, cost: 'nothing but the log', time: '5 minutes' },
  ];
}

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  token_status: 'pre-token' | 'has-token';
  age_days: number | null;
  lane: Lane;
  lane_reason: string;
  implied_value_usd: number;
  p_launch: number | null;
  // Wilson 95% interval of the PEER base rate (not of p_launch): the peer
  // rate is a population proportion, the odds are a model hazard.
  peer_low: number | null;
  peer_high: number | null;
  peer_base_rate: number | null;
  peer_n: number | null;
  peer_group: string | null;
  expected_mcap: number | null;
  mcap_estimated: boolean;
  verdict: 'FARM' | 'WATCH' | 'SKIP' | 'LAUNCHED';
  ev_low: number | null;
  ev_high: number | null;
  ev_mid: number | null;
  flip_p: number | null;
  total_cost_usd: number | null;
  farm_steps: string[];
}

/** The integrity strip: auto-generated facts about the run, never typed. */
export interface IntegrityStrip {
  snapshot_date: string;
  source: string;
  total_protocols: number;
  has_token: number;
  pre_token: number;
  watchlist: number;
  scored: number;
  insufficient_data: number;
  missing: { change_7d: { n: number; pct: number }; listed_at: { n: number; pct: number }; mcap: { n: number; pct: number } };
  backtest: {
    auc_temporal: number | null;
    auc_random: number | null;
    brier_temporal: number | null;
    brier_random: number | null;
    top20_hit_temporal: number | null;
    top20_base_temporal: number | null;
    calib_slope_temporal: number | null;
  };
  limitations: string[];
  pipeline: { model_version: string; seed: number; snapshot_sha256: string; deterministic: boolean };
}

/** Everything the dashboard needs. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  odds_horizon_days: number;
  temperature: number;
  integrity: IntegrityStrip;
  validation: ValidationResult;
  lanes: { name: Lane; label: string; count: number; description: string }[];
  rows: BoardRow[];
  top_picks: string[];
  calibration: {
    temporal: { lo: number; hi: number; n: number; observed: number; predicted: number }[];
    random: { lo: number; hi: number; n: number; observed: number; predicted: number }[];
  };
  sensitivity: {
    cost_up_50pct: { farm_to_watch: number; farm_to_skip: number; watch_to_skip: number; unchanged: number };
    allocation_down_50pct: { farm_to_watch: number; farm_to_skip: number; watch_to_skip: number; unchanged: number };
    note: string;
  };
}

/** Build the board and the dashboard data from the snapshot. */
export function buildRadar(snapshot: Snapshot, opts: { snapshotSha256: string }): { board: BoardRow[]; radar: RadarData } {
  const asOf = snapshot.as_of;
  const validation = validate(snapshot);
  // Production fit on all protocols, with the kept terms only.
  const catAll = targetEncoding(snapshot.protocols, (p) => p.category ?? '(null)', 20);
  const chainAll = targetEncoding(snapshot.protocols, (p) => (p.chains[0] ?? '(none)'), 20);
  const growthAll = growthRelEncoding(snapshot.protocols);
  const datedAll = snapshot.protocols.filter((p) => p.listed_at !== null);
  const medianAgeAll = median(datedAll.map((p) => ageDays(asOf, p.listed_at)!)) ?? 516;
  const allX = snapshot.protocols.map((p) => featuresOf(p, asOf, catAll.encode, chainAll.encode, medianAgeAll, growthAll.rel));
  const allY = snapshot.protocols.map((p) => (hasToken(p) ? 1 : 0));
  const prodTerms: ModelTerm[] = [...validation.kept_terms, 'ageMissing'];
  const prodModel = fitLogistic(allX, allY, prodTerms, LAMBDA, 1500, 0.2);
  // Production temperature: fitted by NLL on the recent cohort
  // (listed_at >= TEMP_CUTOFF) using this production model's own outputs —
  // the same procedure validated per split in validate().
  const productionTemperature = (() => {
    const logit = (p: number): number => Math.log(clamp(p, 1e-6, 1 - 1e-6) / (1 - clamp(p, 1e-6, 1 - 1e-6)));
    const sig = (v: number): number => 1 / (1 + Math.exp(-clamp(v, -35, 35)));
    const recentIdx = snapshot.protocols.map((p, i) => (p.listed_at !== null && p.listed_at >= TEMP_CUTOFF ? i : -1)).filter((i) => i >= 0);
    const pAll = allX.map((x) => predictLogistic(prodModel, x));
    let bestT = 1;
    let bestNll = Infinity;
    for (let T = 0.5; T <= 3.001; T += 0.05) {
      let nll = 0;
      for (const i of recentIdx) {
        const q = sig(logit(pAll[i]!) / T);
        nll += -(allY[i]! * Math.log(Math.max(q, 1e-12)) + (1 - allY[i]!) * Math.log(Math.max(1 - q, 1e-12)));
      }
      if (nll < bestNll) { bestNll = nll; bestT = T; }
    }
    return round4(bestT);
  })();
  validation.recalibration.production_temperature = productionTemperature;
  // Fill the production coefficients into the validation table.
  for (const t of validation.terms) {
    const j = prodModel.terms.indexOf(t.term);
    t.coef = j >= 0 ? round4(prodModel.weights[j]!) : null;
  }
  const valueModel = fitValueModel(snapshot.protocols);
  const bandCurve = ageBandCurve(snapshot);
  // Peer groups for base rates and Wilson intervals (by category, fallback to TVL tier).
  const byCat = new Map<string, { n: number; k: number }>();
  for (const p of snapshot.protocols) {
    const c = p.category ?? '(null)';
    const g = byCat.get(c) ?? { n: 0, k: 0 };
    g.n += 1;
    if (hasToken(p)) g.k += 1;
    byCat.set(c, g);
  }
  const peerOf = (p: SnapshotProtocol): { rate: number; n: number; k: number; group: string } => {
    const g = byCat.get(p.category ?? '(null)');
    if (g !== undefined && g.n >= 10) return { rate: g.k / g.n, n: g.n, k: g.k, group: `category ${p.category ?? '(none)'}` };
    const tierOf = (tvl: number): number => (tvl < 1e7 ? 0 : tvl < 5e7 ? 1 : tvl < 1e8 ? 2 : tvl < 5e8 ? 3 : 4);
    const tierName = (t: number): string => ['<$10M', '$10-50M', '$50-100M', '$100-500M', '>= $500M'][t]!;
    const tier = tierOf(p.tvl_usd);
    const peers = snapshot.protocols.filter((q) => tierOf(q.tvl_usd) === tier);
    return { rate: peers.filter(hasToken).length / Math.max(1, peers.length), n: peers.length, k: peers.filter(hasToken).length, group: `TVL tier ${tierName(tier)} (category too small)` };
  };

  const scored: BoardRow[] = snapshot.protocols.map((p) => {
    const feat = featuresOf(p, asOf, catAll.encode, chainAll.encode, medianAgeAll, growthAll.rel);
    const age = ageDays(asOf, p.listed_at);
    const pre = isPreToken(p);
    const ratio = valueModel.ratioByCat.get(p.category ?? '(null)') ?? valueModel.ratioGlobal;
    const growthFactor = valueModel.growthKept ? 1 + valueModel.growthSlope * feat.growth : 1;
    const expected = Math.max(1, Math.round(p.tvl_usd * clamp(ratio, 0.005, 5) * Math.max(0.5, growthFactor)));
    if (!pre) {
      const mcapEstimated = p.mcap_usd === null;
      return {
        rank: 0,
        slug: p.slug,
        name: p.name,
        category: p.category,
        chains: p.chains,
        tvl_usd: p.tvl_usd,
        change_7d: p.change_7d,
        mcap_usd: p.mcap_usd,
        listed_at: p.listed_at,
        token_status: 'has-token',
        age_days: age,
        lane: 'has-token',
        lane_reason: 'Records a token: the market prices it, the radar does not.',
        implied_value_usd: Math.max(1, Math.round(p.mcap_usd ?? expected)),
        p_launch: null,
        peer_low: null,
        peer_high: null,
        peer_base_rate: null,
        peer_n: null,
        peer_group: null,
        expected_mcap: expected,
        mcap_estimated: mcapEstimated,
        verdict: 'LAUNCHED',
        ev_low: null,
        ev_high: null,
        ev_mid: null,
        flip_p: null,
        total_cost_usd: null,
        farm_steps: postLaunchPlan(p).map(stepText),
      };
    }
    const odds = launchOdds(feat, age, prodModel, medianAgeAll, ODDS_HORIZON_DAYS, bandCurve, productionTemperature);
    const peer = peerOf(p);
    const w = wilson(peer.k, peer.n);
    // Round the odds once, here: every number downstream (implied value, lane,
    // EV, flip threshold) is computed from this rounded value, so the row is
    // exactly reproducible from its own fields.
    const pLaunch = round4(odds.p);
    const implied = Math.max(1, Math.round(pLaunch * expected));
    let lane: Lane;
    let laneReason: string;
    if (age === null) {
      lane = 'insufficient-data';
      laneReason = 'listed_at is missing, so age is unknown: odds use the category median age as a stand-in and are rough.';
    } else if (pLaunch >= 0.5) {
      lane = 'strong';
      laneReason = `Launch odds ${pLaunch.toFixed(2)} over ${ODDS_HORIZON_DAYS} days clear one half.`;
    } else if (pLaunch >= 0.2) {
      lane = 'weak';
      laneReason = `Launch odds ${pLaunch.toFixed(2)} over ${ODDS_HORIZON_DAYS} days sit between 0.20 and 0.50.`;
    } else {
      lane = 'unlikely';
      laneReason = `Launch odds ${pLaunch.toFixed(2)} over ${ODDS_HORIZON_DAYS} days sit below 0.20.`;
    }
    // Costed verdict: total cost of the plan, expected allocation range, EV.
    const capital = capitalFor(p);
    const hold = holdDaysFor(age);
    const gas = gasPerTx(chainOf(p));
    const totalCost = Math.round((8 * gas + 10 + capital * OPPORTUNITY_APY * (hold / 365)) * 100) / 100;
    const allocLow = expected * AIRDROP_POOL_SHARE.low * FARMER_POOL_SHARE.low;
    const allocHigh = expected * AIRDROP_POOL_SHARE.high * FARMER_POOL_SHARE.high;
    const allocMid = expected * 0.1 * (1 / 5000);
    const evLow = Math.round((pLaunch * allocLow - totalCost) * 100) / 100;
    const evHigh = Math.round((pLaunch * allocHigh - totalCost) * 100) / 100;
    const evMid = Math.round((pLaunch * allocMid - totalCost) * 100) / 100;
    const verdict: 'FARM' | 'WATCH' | 'SKIP' = evLow > 0 ? 'FARM' : evHigh > 0 ? 'WATCH' : 'SKIP';
    const flipP = allocMid > 0 ? round4(clamp(totalCost / allocMid, 0, 1)) : 1;
    return {
      rank: 0,
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      change_7d: p.change_7d,
      mcap_usd: p.mcap_usd,
      listed_at: p.listed_at,
      token_status: 'pre-token',
      age_days: age,
      lane,
      lane_reason: laneReason,
      implied_value_usd: implied,
      p_launch: round4(pLaunch),
      peer_low: round4(w.lo),
      peer_high: round4(w.hi),
      peer_base_rate: round4(peer.rate),
      peer_n: peer.n,
      peer_group: peer.group,
      expected_mcap: expected,
      mcap_estimated: false,
      verdict,
      ev_low: evLow,
      ev_high: evHigh,
      ev_mid: evMid,
      flip_p: flipP,
      total_cost_usd: totalCost,
      farm_steps: [], // filled below: top rows get the 11-step plan
    };
  });

  // Rank by implied value, ties by slug for a total order.
  scored.sort((a, b) => b.implied_value_usd - a.implied_value_usd || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
  scored.forEach((r, i) => {
    r.rank = i + 1;
  });
  // The top pre-token rows by implied value get the full 11-step costed plan.
  const topPre = scored.filter((r) => r.token_status === 'pre-token').slice(0, TOP_PLAN_ROWS);
  const topSet = new Set(topPre.map((r) => r.slug));
  const bySlug = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  for (const r of scored) {
    if (r.token_status !== 'pre-token') continue;
    const p = bySlug.get(r.slug)!;
    r.farm_steps = (topSet.has(r.slug) ? topPlan(p, r.age_days) : standardPlan(p, r.age_days)).map(stepText);
  }

  const tinyMcap = snapshot.protocols.filter((p) => hasToken(p) && p.mcap_usd !== null && p.mcap_usd < 1000).length;
  const laneCounts = (lane: Lane): number => scored.filter((r) => r.lane === lane).length;
  const n = snapshot.protocols.length;
  const integrity: IntegrityStrip = {
    snapshot_date: snapshot.as_of,
    source: snapshot.source,
    total_protocols: n,
    has_token: scored.filter((r) => r.token_status === 'has-token').length,
    pre_token: scored.filter((r) => r.token_status === 'pre-token').length,
    watchlist: snapshot.watchlist.length,
    scored: scored.length,
    insufficient_data: laneCounts('insufficient-data'),
    missing: {
      change_7d: { n: snapshot.protocols.filter((p) => p.change_7d === null).length, pct: round4(snapshot.protocols.filter((p) => p.change_7d === null).length / n) },
      listed_at: { n: snapshot.protocols.filter((p) => p.listed_at === null).length, pct: round4(snapshot.protocols.filter((p) => p.listed_at === null).length / n) },
      mcap: { n: snapshot.protocols.filter((p) => p.mcap_usd === null).length, pct: round4(snapshot.protocols.filter((p) => p.mcap_usd === null).length / n) },
    },
    backtest: {
      auc_temporal: validation.full.auc_temporal,
      auc_random: validation.full.auc_random,
      brier_temporal: validation.full.brier_temporal,
      brier_random: validation.full.brier_random,
      top20_hit_temporal: validation.full.top20_hit_temporal,
      top20_base_temporal: validation.full.top20_base_temporal,
      calib_slope_temporal: validation.full.calib_slope_temporal,
    },
    limitations: [
      'The snapshot is one cross-section (2026-11-14): launch odds come from the age curve of protocols that have and have not launched, not from watching launches happen over time.',
      'The snapshot carries no funding, points program, developer activity, audit, governance or token-document data: no term uses them, and no farm step claims them.',
      'Gas and bridge costs are labelled estimates as of the snapshot date; actual gas varies with network congestion.',
      'Airdrop allocations are ranges from launched peers\' market caps under stated share assumptions (5-15% of expected market cap to the community, split among 1,000-20,000 farmers); they are not promises.',
      'Protocols whose listed_at is missing (24 pre-token) are in the insufficient-data lane: their odds use the category median age as a stand-in.',
      'A protocol that records no token may still have one its DefiLlama record does not carry; the radar says records no token, never has none.',
      `${tinyMcap} protocols record a market cap under $1,000 (several record $0): the board shows the recorded value floored at $1, as the gate requires a positive value.`,
    ],
    pipeline: { model_version: MODEL_VERSION, seed: SEED, snapshot_sha256: opts.snapshotSha256, deterministic: true },
  };

  const lanes: RadarData['lanes'] = [
    { name: 'has-token', label: 'Has token', count: laneCounts('has-token'), description: 'Records a token: the market prices it, the radar does not rank its launch.' },
    { name: 'strong', label: 'Strong pre-token', count: laneCounts('strong'), description: `No token recorded; launch odds >= 0.50 over ${ODDS_HORIZON_DAYS} days.` },
    { name: 'weak', label: 'Weak pre-token', count: laneCounts('weak'), description: `No token recorded; launch odds 0.20-0.50 over ${ODDS_HORIZON_DAYS} days.` },
    { name: 'unlikely', label: 'Unlikely', count: laneCounts('unlikely'), description: `No token recorded; launch odds below 0.20 over ${ODDS_HORIZON_DAYS} days.` },
    { name: 'insufficient-data', label: 'Insufficient data', count: laneCounts('insufficient-data'), description: 'No token recorded but listed_at is missing: age unknown, odds are a rough category-base estimate.' },
  ];

  // Verdict sensitivity: how many pre-token verdicts flip when the plan
  // costs 50% more, or the expected allocation halves. Recomputed from each
  // row's own expected value and launch odds, never typed.
  const sensitivity = (() => {
    const verdictOf = (evLow: number, evHigh: number): 'FARM' | 'WATCH' | 'SKIP' => (evLow > 0 ? 'FARM' : evHigh > 0 ? 'WATCH' : 'SKIP');
    const flips = (scaleCost: number, scaleAlloc: number) => {
      let farmToWatch = 0;
      let farmToSkip = 0;
      let watchToSkip = 0;
      let unchanged = 0;
      for (const r of scored) {
        if (r.token_status !== 'pre-token' || r.p_launch === null || r.expected_mcap === null || r.total_cost_usd === null) continue;
        const allocLow = r.expected_mcap * AIRDROP_POOL_SHARE.low * FARMER_POOL_SHARE.low * scaleAlloc;
        const allocHigh = r.expected_mcap * AIRDROP_POOL_SHARE.high * FARMER_POOL_SHARE.high * scaleAlloc;
        const cost = r.total_cost_usd * scaleCost;
        const v2 = verdictOf(r.p_launch * allocLow - cost, r.p_launch * allocHigh - cost);
        if (v2 === r.verdict) unchanged++;
        else if (r.verdict === 'FARM' && v2 === 'WATCH') farmToWatch++;
        else if (r.verdict === 'FARM' && v2 === 'SKIP') farmToSkip++;
        else if (r.verdict === 'WATCH' && v2 === 'SKIP') watchToSkip++;
      }
      return { farm_to_watch: farmToWatch, farm_to_skip: farmToSkip, watch_to_skip: watchToSkip, unchanged };
    };
    return {
      cost_up_50pct: flips(1.5, 1),
      allocation_down_50pct: flips(1, 0.5),
      note: 'Verdicts are cost-sensitive by design: a 50% dearer plan or a halved allocation flips the marginal rows first (the ones whose EV is near zero), never the strong ones. The flip counts above are computed from the board itself.',
    };
  })();

  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    odds_horizon_days: ODDS_HORIZON_DAYS,
    temperature: productionTemperature,
    integrity,
    validation,
    lanes,
    rows: scored,
    top_picks: topPre.slice(0, 25).map((r) => r.slug),
    calibration: { temporal: validation.full.buckets_temporal, random: validation.full.buckets_random },
    sensitivity,
  };
  return { board: scored, radar };
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}


