import type { BucketedSample, MetricSample, TimeWindowKey } from '../types';

export const MAX_CHART_POINTS = 600;

export const TIME_WINDOWS: Record<TimeWindowKey, { label: string; seconds: number; bucketSec: number }> = {
  '1m': { label: '1m', seconds: 60, bucketSec: 0 },
  '10m': { label: '10m', seconds: 600, bucketSec: 5 },
  '1h': { label: '1h', seconds: 3600, bucketSec: 15 },
  '6h': { label: '6h', seconds: 21600, bucketSec: 60 },
};

export interface SeriesPoint {
  t: number; // wall_epoch_ms
  lifetimeMs: number | null;
  value: number | null;
  era: number;
  resetDetected?: boolean;
  missing?: boolean;
}

export interface RatePoint {
  t: number;
  lifetimeMs: number | null;
  ratePerSec: number | null;
  era: number;
  resetDetected?: boolean;
}

/**
 * Filter raw samples to the requested trailing time window relative to refNowMs.
 */
export function filterByTimeWindow<T extends { wall_epoch_ms?: number }>(
  items: T[],
  windowSec: number,
  refNowMs: number
): T[] {
  const cutoff = refNowMs - windowSec * 1000;
  return items.filter((item) => {
    const t = item.wall_epoch_ms;
    return typeof t === 'number' && Number.isFinite(t) && t >= cutoff && t <= refNowMs + 5000;
  });
}

/**
 * Downsample/cap any ordered series to at most maxPoints while keeping endpoints
 * and preserving null gaps (never coerces null -> 0).
 */
export function capSeriesPoints<T>(points: T[], maxPoints = MAX_CHART_POINTS): T[] {
  if (points.length <= maxPoints) return points;
  if (maxPoints <= 2) return points.slice(0, maxPoints);
  const out: T[] = [points[0]];
  const step = (points.length - 1) / (maxPoints - 1);
  for (let i = 1; i < maxPoints - 1; i++) {
    out.push(points[Math.round(i * step)]);
  }
  out.push(points[points.length - 1]);
  return out;
}

/**
 * Sort samples chronologically and annotate restart eras when either:
 * - lifetime_ms decreases significantly (process restart)
 * - monotonic counter decreases (counter reset)
 */
export function buildCumulativeSeries(
  samples: MetricSample[],
  isCounter = false
): SeriesPoint[] {
  const sorted = [...samples]
    .filter((s) => Number.isFinite(s.wall_epoch_ms) && s.wall_epoch_ms > 0)
    .sort((a, b) => a.wall_epoch_ms - b.wall_epoch_ms);

  let era = 0;
  let prevLifetime: number | null = null;
  let prevValue: number | null = null;

  const out: SeriesPoint[] = [];
  for (const s of sorted) {
    const val = typeof s.value === 'number' && Number.isFinite(s.value) ? s.value : null;
    const lm = typeof s.lifetime_ms === 'number' && Number.isFinite(s.lifetime_ms) ? s.lifetime_ms : null;

    let reset = false;
    if (prevLifetime !== null && lm !== null && lm < prevLifetime) {
      reset = true;
    }
    if (isCounter && prevValue !== null && val !== null && val < prevValue) {
      reset = true;
    }
    if (reset) {
      era++;
    }
    out.push({
      t: s.wall_epoch_ms,
      lifetimeMs: lm,
      value: val,
      era,
      resetDetected: reset,
      missing: val === null,
    });
    if (lm !== null) prevLifetime = lm;
    if (val !== null) prevValue = val;
  }
  return capSeriesPoints(out, MAX_CHART_POINTS);
}

/**
 * Compute per-second rates from RAW counter samples ONLY.
 * NEVER produces negative spikes across counter resets or process restarts:
 * emits null rate and increments era on rollback.
 */
export function computeSafeCounterRates(samples: MetricSample[]): RatePoint[] {
  const sorted = [...samples]
    .filter((s) => Number.isFinite(s.wall_epoch_ms) && s.wall_epoch_ms > 0)
    .sort((a, b) => a.wall_epoch_ms - b.wall_epoch_ms);

  const out: RatePoint[] = [];
  let era = 0;
  let prev: MetricSample | null = null;

  for (const cur of sorted) {
    const val = typeof cur.value === 'number' && Number.isFinite(cur.value) ? cur.value : null;
    const lm = typeof cur.lifetime_ms === 'number' && Number.isFinite(cur.lifetime_ms) ? cur.lifetime_ms : null;

    if (prev === null || prev.value === null || !Number.isFinite(prev.value) || val === null) {
      out.push({ t: cur.wall_epoch_ms, lifetimeMs: lm, ratePerSec: null, era });
      if (val !== null) prev = cur;
      continue;
    }

    const dtSec = (cur.wall_epoch_ms - prev.wall_epoch_ms) / 1000;
    const lifetimeRollback =
      prev.lifetime_ms !== null && lm !== null && lm < prev.lifetime_ms;
    const counterRollback = val < prev.value;

    if (lifetimeRollback || counterRollback) {
      era++;
      out.push({
        t: cur.wall_epoch_ms,
        lifetimeMs: lm,
        ratePerSec: null,
        era,
        resetDetected: true,
      });
      prev = cur;
      continue;
    }

    if (dtSec <= 0) {
      // Duplicate timestamp; skip division by zero.
      prev = cur;
      continue;
    }

    const dv = val - prev.value;
    out.push({
      t: cur.wall_epoch_ms,
      lifetimeMs: lm,
      ratePerSec: dv / dtSec,
      era,
    });
    prev = cur;
  }
  return capSeriesPoints(out, MAX_CHART_POINTS);
}

/**
 * Convert server-bucketed samples without inventing zeros for empty/all-null buckets.
 */
export function bucketsToSeries(buckets: BucketedSample[]): SeriesPoint[] {
  const sorted = [...buckets].sort((a, b) => a.bucket_start_ms - b.bucket_start_ms);
  return capSeriesPoints(
    sorted.map((b) => ({
      t: b.bucket_start_ms,
      lifetimeMs: null,
      value: typeof b.mean === 'number' && Number.isFinite(b.mean) ? b.mean : null,
      era: 0,
      missing: b.mean === null || b.count === 0,
    })),
    MAX_CHART_POINTS
  );
}

/**
 * Pivot multiple metric series by timestamp (rounded to bucketMs) for multi-line Recharts plotting.
 * Missing values remain null (NOT 0).
 */
export function pivotSeriesByTime(
  seriesMap: Record<string, SeriesPoint[]>,
  bucketMs = 1000
): Array<{ t: number; lifetimeMs: number | null; [metric: string]: number | null }> {
  const byT = new Map<number, { t: number; lifetimeMs: number | null; [metric: string]: number | null }>();
  const keys = Object.keys(seriesMap);

  for (const key of keys) {
    for (const pt of seriesMap[key]) {
      const slot = bucketMs > 0 ? Math.round(pt.t / bucketMs) * bucketMs : pt.t;
      let row = byT.get(slot);
      if (!row) {
        row = { t: slot, lifetimeMs: pt.lifetimeMs };
        for (const k of keys) row[k] = null;
        byT.set(slot, row);
      }
      row[key] = pt.value;
      if (pt.lifetimeMs !== null) row.lifetimeMs = pt.lifetimeMs;
    }
  }

  return capSeriesPoints(
    Array.from(byT.values()).sort((a, b) => a.t - b.t),
    MAX_CHART_POINTS
  );
}

/**
 * Neutral M6 channel metadata sourced directly from runtime/modulation_alloc.cpp.
 * No human emotion labels.
 */
export const MOD_CHANNEL_LABELS: Array<{ key: string; name: string; drives: string }> = [
  { key: 'M0', name: 'M0', drives: '+activity −overload' },
  { key: 'M1', name: 'M1', drives: '+dispersion +recall' },
  { key: 'M2', name: 'M2', drives: '+residual +dispersion' },
  { key: 'M3', name: 'M3', drives: '+residual +recall' },
  { key: 'M4', name: 'M4', drives: '+residual −overload' },
  { key: 'M5', name: 'M5', drives: '+recall +inquiry' },
];
