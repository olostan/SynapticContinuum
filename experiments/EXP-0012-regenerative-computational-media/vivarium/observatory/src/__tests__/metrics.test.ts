import { describe, expect, it } from 'vitest';
import {
  buildCumulativeSeries,
  capSeriesPoints,
  computeSafeCounterRates,
  filterByTimeWindow,
  MAX_CHART_POINTS,
} from '../lib/metrics';
import type { MetricSample } from '../types';

function makeSample(t: number, value: number | null, lifetimeMs: number | null = null): MetricSample {
  return {
    wall_utc: new Date(t).toISOString(),
    wall_epoch_ms: t,
    lifetime_ms: lifetimeMs,
    scope: 'individual',
    host: 'x299',
    run_id: 'r1',
    metric: 'imagined_emitted',
    value,
    stale: false,
  };
}

describe('metrics helpers', () => {
  it('suppresses negative rates on counter reset and increments restart era', () => {
    const samples = [
      makeSample(1000, 100, 1000),
      makeSample(3000, 120, 3000), // +10/s
      makeSample(5000, 10, 500),   // reset!
      makeSample(7000, 30, 2500),  // +10/s in era 1
    ];
    const rates = computeSafeCounterRates(samples);
    expect(rates[0].ratePerSec).toBeNull();
    expect(rates[1].ratePerSec).toBeCloseTo(10, 5);
    expect(rates[2].ratePerSec).toBeNull();
    expect(rates[2].resetDetected).toBe(true);
    expect(rates[2].era).toBe(1);
    expect(rates[3].ratePerSec).toBeCloseTo(10, 5);
    expect(rates[3].era).toBe(1);
  });

  it('preserves null values instead of coercing to zero', () => {
    const samples = [
      makeSample(1000, 50, 100),
      makeSample(2000, null, 200),
      makeSample(3000, 70, 300),
    ];
    const cum = buildCumulativeSeries(samples, true);
    expect(cum[1].value).toBeNull();
    expect(cum[1].missing).toBe(true);
    const rates = computeSafeCounterRates(samples);
    expect(rates[1].ratePerSec).toBeNull();
    expect(rates[2].ratePerSec).toBeCloseTo(10, 5);
  });

  it('filters by trailing time window accurately', () => {
    const now = 100_000;
    const items = [
      { wall_epoch_ms: 10_000 },
      { wall_epoch_ms: 50_000 },
      { wall_epoch_ms: 95_000 },
    ];
    expect(filterByTimeWindow(items, 60, now)).toHaveLength(2);
    expect(filterByTimeWindow(items, 10, now)).toHaveLength(1);
  });

  it('caps chart series at MAX_CHART_POINTS while preserving endpoints', () => {
    const pts = Array.from({ length: 1500 }, (_, i) => i);
    const capped = capSeriesPoints(pts);
    expect(capped.length).toBe(MAX_CHART_POINTS);
    expect(capped[0]).toBe(0);
    expect(capped[capped.length - 1]).toBe(1499);
  });
});
