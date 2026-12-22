import { useMemo, useState } from 'react';
import {
  Brush,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type {
  IndividualRecord,
  MetricCatalogEntry,
  MetricSample,
  OrganEventRecord,
  TimeWindowKey,
} from '../types';
import { fmtClockTime, fmtNumber } from '../lib/format';
import { buildCumulativeSeries, pivotSeriesByTime, TIME_WINDOWS } from '../lib/metrics';
import { Badge, Card, EmptyState } from './ui';

interface TimelineTabProps {
  individual?: IndividualRecord;
  catalog: MetricCatalogEntry[];
  rawHistory: MetricSample[];
  organEvents: OrganEventRecord[];
  windowKey: TimeWindowKey;
  onChangeWindow: (w: TimeWindowKey) => void;
  paused: boolean;
  onTogglePause: () => void;
}

const DEFAULT_METRICS = [
  'mean_mode_dispersion',
  'a1_entries',
  'a3_bridges',
  'd1_entries',
  'p1_cos_error',
];

const PALETTE = [
  'var(--stream-imagined)',
  'var(--stream-observed)',
  'var(--stream-recalled)',
  'var(--stream-organ)',
  'var(--stream-error)',
  'var(--accent)',
];

export function TimelineTab({
  individual,
  catalog,
  rawHistory,
  organEvents,
  windowKey,
  onChangeWindow,
  paused,
  onTogglePause,
}: TimelineTabProps) {
  const [selectedMetrics, setSelectedMetrics] = useState<string[]>(DEFAULT_METRICS);
  const [metricQuery, setMetricQuery] = useState('');

  const individualMetrics = useMemo(() => {
    const present = new Set<string>(rawHistory.map((s) => s.metric));
    return catalog
      .filter((m) => m.scope === 'individual' || present.has(m.metric))
      .filter((m) =>
        metricQuery.trim() === ''
          ? true
          : m.metric.toLowerCase().includes(metricQuery.toLowerCase()) ||
            m.description.toLowerCase().includes(metricQuery.toLowerCase())
      );
  }, [catalog, rawHistory, metricQuery]);

  const { chartData, markers } = useMemo(() => {
    const seriesMap: Record<string, ReturnType<typeof buildCumulativeSeries>> = {};
    for (const metric of selectedMetrics) {
      const rows = rawHistory.filter(
        (s) => s.metric === metric && (!individual || !s.run_id || s.run_id === individual.individual_id)
      );
      if (rows.length > 0) {
        seriesMap[metric] = buildCumulativeSeries(rows);
      }
    }
    const pivoted = pivotSeriesByTime(seriesMap, TIME_WINDOWS[windowKey].bucketSec * 1000 || 1000);

    // Annotate organ dispatch/resume markers inside visible time range.
    const tMin = pivoted.length > 0 ? pivoted[0].t : 0;
    const tMax = pivoted.length > 0 ? pivoted[pivoted.length - 1].t : Infinity;
    const evMarkers = organEvents
      .filter((e) => (e.phase === 'dispatch' || e.phase === 'resume' || e.phase === 'timeout'))
      .filter((e) => e.wall_epoch_ms && e.wall_epoch_ms >= tMin && e.wall_epoch_ms <= tMax)
      .slice(0, 16)
      .map((e) => ({
        t: e.wall_epoch_ms as number,
        label: e.phase === 'resume' ? 'O✓' : e.phase === 'timeout' ? 'O!' : 'O?',
        phase: e.phase || 'event',
      }));

    return { chartData: pivoted, markers: evMarkers };
  }, [rawHistory, selectedMetrics, individual, windowKey, organEvents]);

  const toggleMetric = (m: string) => {
    setSelectedMetrics((prev) =>
      prev.includes(m) ? prev.filter((x) => x !== m) : prev.length < 6 ? [...prev, m] : prev
    );
  };

  return (
    <div className="space-y-4">
      <Card
        title="Coordinated activity timeline"
        subtitle="Cross-filtered by selected host, individual, and trailing window · native process unaffected by view pause"
        right={
          <div className="flex flex-wrap items-center gap-1.5">
            {(['1m', '10m', '1h', '6h'] as TimeWindowKey[]).map((w) => (
              <button
                key={w}
                type="button"
                onClick={() => onChangeWindow(w)}
                className={`rounded border px-2 py-0.5 text-[10px] font-medium ${
                  windowKey === w
                    ? 'border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--accent)]'
                    : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                }`}
              >
                {w}
              </button>
            ))}
            <button
              type="button"
              onClick={onTogglePause}
              className={`rounded border px-2 py-0.5 text-[10px] font-medium ${
                paused
                  ? 'border-[var(--stream-recalled)]/60 bg-[var(--stream-recalled)]/15 text-[var(--stream-recalled)]'
                  : 'border-[var(--border-strong)] bg-[var(--bg-subtle)] text-[var(--text-primary)]'
              }`}
            >
              {paused ? 'Resume live view' : 'Pause view'}
            </button>
          </div>
        }
      >
        {paused && (
          <div className="mb-2.5 rounded border border-[var(--stream-recalled)]/40 bg-[var(--stream-recalled)]/10 px-2.5 py-1 text-[11px] text-[var(--stream-recalled)]">
            Live UI stream paused for inspection — native individual continues running undisturbed.
          </div>
        )}
        {chartData.length === 0 ? (
          <EmptyState
            title="No timeline samples for selected metrics"
            detail="Choose metrics present in the current run below or wait for sampler updates."
          />
        ) : (
          <div className="h-[340px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid stroke="var(--grid-line)" strokeDasharray="3 3" />
                <XAxis dataKey="t" tickFormatter={(v) => fmtClockTime(v)} stroke="var(--text-muted)" fontSize={10} minTickGap={30} />
                <YAxis stroke="var(--text-muted)" fontSize={10} width={52} tickFormatter={(v) => fmtNumber(v, 2)} />
                <Tooltip
                  labelFormatter={(v) => `Wall ${fmtClockTime(Number(v))}`}
                  contentStyle={{
                    backgroundColor: 'var(--bg-panel)',
                    border: '1px solid var(--border-strong)',
                    fontSize: 11,
                    color: 'var(--text-primary)',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {markers.map((mk, idx) => (
                  <ReferenceLine
                    key={`${mk.t}-${idx}`}
                    x={mk.t}
                    stroke={mk.phase === 'resume' ? 'var(--stream-organ)' : mk.phase === 'timeout' ? 'var(--stream-error)' : 'var(--stream-stale)'}
                    strokeDasharray="2 3"
                    label={{ value: mk.label, position: 'insideTopRight', fontSize: 9, fill: 'var(--text-muted)' }}
                  />
                ))}
                {selectedMetrics.map((m, idx) => (
                  <Line
                    key={m}
                    type="monotone"
                    dataKey={m}
                    name={m}
                    stroke={PALETTE[idx % PALETTE.length]}
                    strokeWidth={1.6}
                    dot={false}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                ))}
                <Brush
                  dataKey="t"
                  height={22}
                  stroke="var(--border-strong)"
                  fill="var(--bg-subtle)"
                  tickFormatter={(v) => fmtClockTime(v)}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
        <div className="mt-2 flex flex-wrap gap-2 text-[10px] text-[var(--text-muted)]">
          <span>Markers: O? organ dispatch · O✓ organ resumed · O! organ timeout</span>
          <span>·</span>
          <span>Point cap: 600 points (null gaps preserved)</span>
        </div>
      </Card>

      <Card
        title="Metric picker (from /api/v1/metrics/catalog)"
        subtitle={`Selected ${selectedMetrics.length}/6 series · catalog entries: ${catalog.length}`}
        right={
          <input
            type="text"
            value={metricQuery}
            onChange={(e) => setMetricQuery(e.target.value)}
            placeholder="Filter metrics…"
            className="w-44 rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
          />
        }
      >
        <div className="flex flex-wrap gap-1.5 max-h-[210px] overflow-y-auto">
          {individualMetrics.map((m) => {
            const active = selectedMetrics.includes(m.metric);
            return (
              <button
                key={`${m.scope}-${m.metric}`}
                type="button"
                title={`${m.description} (${m.unit}, ${m.kind})`}
                onClick={() => toggleMetric(m.metric)}
                className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[10px] font-mono ${
                  active
                    ? 'border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--accent)] font-medium'
                    : 'border-[var(--border)] bg-[var(--bg-subtle)]/60 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                }`}
              >
                {m.metric}
                <Badge tone="neutral" className="py-0 text-[9px]">{m.unit}</Badge>
              </button>
            );
          })}
        </div>
      </Card>
    </div>
  );
}
