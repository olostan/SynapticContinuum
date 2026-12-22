import { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { HostSnapshot, IndividualRecord, MetricSample, TimeWindowKey } from '../types';
import {
  fmtAgeMs,
  fmtBytes,
  fmtClockTime,
  fmtDurationMs,
  fmtInt,
  fmtNumber,
  fmtPct,
} from '../lib/format';
import {
  buildCumulativeSeries,
  computeSafeCounterRates,
  pivotSeriesByTime,
  TIME_WINDOWS,
} from '../lib/metrics';
import { Badge, Card, EmptyState, KVRow, MetricTile } from './ui';

interface OverviewTabProps {
  host?: HostSnapshot;
  individual?: IndividualRecord;
  rawHistory: MetricSample[];
  windowKey: TimeWindowKey;
  loadingHistory: boolean;
  onJumpToMicroscope: () => void;
  onJumpToOrgan: () => void;
}

export function OverviewTab({
  host,
  individual,
  rawHistory,
  windowKey,
  loadingHistory,
  onJumpToMicroscope,
  onJumpToOrgan,
}: OverviewTabProps) {
  const [chartMode, setChartMode] = useState<'rate' | 'cumulative'>('rate');

  const native = individual?.latest_native ?? {};
  const perf = individual?.latest_perf ?? {};

  const numField = (k: string): number | null => {
    const v = perf[k] ?? (native[k] as unknown);
    return typeof v === 'number' && Number.isFinite(v) ? v : null;
  };

  // Group raw samples by metric name for selected run.
  const byMetric = useMemo(() => {
    const map: Record<string, MetricSample[]> = {};
    for (const s of rawHistory) {
      if (individual && s.run_id && s.run_id !== individual.individual_id) continue;
      if (!map[s.metric]) map[s.metric] = [];
      map[s.metric].push(s);
    }
    return map;
  }, [rawHistory, individual]);

  const { chartData, resetsDetected, availableStreams } = useMemo(() => {
    const keys = [
      { metric: 'observed_ingested', label: 'Observed', color: 'var(--stream-observed)' },
      { metric: 'imagined_emitted', label: 'Imagined', color: 'var(--stream-imagined)' },
      { metric: 'organ_waits_resumed', label: 'Organ resumed', color: 'var(--stream-organ)' },
      { metric: 'cold_recalls', label: 'Cold recalls', color: 'var(--stream-recalled)' },
    ];
    const present = keys.filter((k) => (byMetric[k.metric]?.length ?? 0) > 0);
    const seriesMap: Record<string, ReturnType<typeof buildCumulativeSeries>> = {};
    let resets = 0;

    for (const k of present) {
      if (chartMode === 'rate') {
        const rates = computeSafeCounterRates(byMetric[k.metric]);
        resets += rates.filter((r) => r.resetDetected).length;
        seriesMap[k.metric] = rates.map((r) => ({
          t: r.t,
          lifetimeMs: r.lifetimeMs,
          value: r.ratePerSec,
          era: r.era,
          resetDetected: r.resetDetected,
        }));
      } else {
        const cum = buildCumulativeSeries(byMetric[k.metric], true);
        resets += cum.filter((r) => r.resetDetected).length;
        seriesMap[k.metric] = cum;
      }
    }

    return {
      chartData: pivotSeriesByTime(seriesMap, TIME_WINDOWS[windowKey].bucketSec * 1000 || 1000),
      resetsDetected: resets,
      availableStreams: present,
    };
  }, [byMetric, chartMode, windowKey]);

  const throughputData = useMemo(() => {
    const m: Record<string, ReturnType<typeof buildCumulativeSeries>> = {};
    if (byMetric['items_per_sec']?.length) m['items_per_sec'] = buildCumulativeSeries(byMetric['items_per_sec']);
    if (byMetric['window_items_per_sec']?.length) m['window_items_per_sec'] = buildCumulativeSeries(byMetric['window_items_per_sec']);
    if (byMetric['batch_ms']?.length) m['batch_ms'] = buildCumulativeSeries(byMetric['batch_ms']);
    if (byMetric['last_batch_ms']?.length) m['last_batch_ms'] = buildCumulativeSeries(byMetric['last_batch_ms']);
    return pivotSeriesByTime(m, 1000);
  }, [byMetric]);

  if (!individual) {
    return (
      <div className="space-y-4">
        <EmptyState
          title="No individual selected"
          detail="Select an individual from the header selector or wait for the Vivarium sampler to discover a run directory."
        />
        {host && (
          <Card title={`Host snapshot — ${host.host_id}`}>
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              <MetricTile label="CPU util" value={fmtPct(host.cpu.util_pct)} missingReason={host.cpu.missing_reason} />
              <MetricTile label="RAM used" value={fmtPct(host.memory.used_pct)} sub={fmtBytes(host.memory.used_bytes)} />
              <MetricTile label="Thermal max" value={host.thermal.max_temp_c !== null ? `${host.thermal.max_temp_c.toFixed(1)}` : '—'} unit="°C" missingReason={host.thermal.missing_reason} />
              <MetricTile label="Disk avail" value={fmtBytes(host.disk.available_bytes)} />
            </div>
          </Card>
        )}
      </div>
    );
  }

  const stateTone =
    individual.stale
      ? 'stale'
      : individual.state === 'running'
        ? 'ok'
        : individual.state === 'faulted' || individual.effective_state.includes('DEAD')
          ? 'error'
          : 'neutral';

  const obsCount = numField('observed_ingested');
  const imgCount = numField('imagined_emitted');
  const silenceObs = numField('silence_obs_ingested');
  const organDisp = numField('organ_queries_dispatched');
  const organRes = numField('organ_waits_resumed');
  const organTout = numField('organ_timeouts');
  const coldRecalls = numField('cold_recalls');
  const dormantRev = numField('dormant_revivals');
  const committed = numField('committed_occurrences') ?? numField('occurrences_total');
  const usefulCand = numField('useful_candidates');
  const itemsPerSec = numField('items_per_sec');
  const lastBatchMs = numField('last_batch_ms') ?? numField('batch_ms');

  return (
    <div className="space-y-4">
      {/* Identity strip */}
      <Card
        title={individual.individual_id}
        preserveTitleCase
        subtitle={`host ${individual.host} · backend ${individual.backend} · root ${individual.root_id || individual.individual_id}`}
        right={
          <>
            <Badge tone={stateTone}>{individual.effective_state || individual.state}</Badge>
            {individual.stale && <Badge tone="stale">stale {fmtAgeMs(individual.sample_age_ms)}</Badge>}
            {individual.finite_ok === false && <Badge tone="error">non-finite</Badge>}
            {native.in_silence === true && <Badge tone="neutral">silence window</Badge>}
            <button
              type="button"
              onClick={onJumpToMicroscope}
              className="rounded border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
            >
              Microscope
            </button>
            <button
              type="button"
              onClick={onJumpToOrgan}
              className="rounded border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
            >
              Organ Events
            </button>
          </>
        }
      >
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-6">
          <MetricTile label="Lifetime" value={fmtDurationMs(individual.lifetime_ms)} sub="native clock" />
          <MetricTile label="Tick" value={fmtInt(individual.tick)} sub={`freshness ${fmtAgeMs(individual.sample_age_ms)}`} />
          <MetricTile label="Observed" value={fmtInt(obsCount)} unit="occ" tone="observed" sub="distinct stream" />
          <MetricTile label="Imagined" value={fmtInt(imgCount)} unit="occ" tone="imagined" sub="distinct stream" />
          <MetricTile
            label="Organ resumed"
            value={fmtInt(organRes)}
            unit={organDisp !== null ? `/ ${fmtInt(organDisp)}` : undefined}
            tone="organ"
            sub={organTout !== null ? `${fmtInt(organTout)} timeouts` : 'no timeout metric'}
          />
          <MetricTile
            label="Silence obs"
            value={fmtInt(silenceObs)}
            unit="occ"
            tone={silenceObs !== null && silenceObs > 0 ? 'error' : undefined}
            sub="expected 0 in silence"
          />
        </div>
      </Card>

      {/* Distinct stream rates / cumulative chart */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card
          className="xl:col-span-2"
          title="Activity streams (observed / imagined / recalled / organ)"
          subtitle={
            chartMode === 'rate'
              ? `Counter-reset safe rate (occ/s) over trailing ${windowKey} — resets break line as null`
              : `Cumulative counts over trailing ${windowKey} — null values preserved`
          }
          right={
            <div className="flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg-subtle)] p-0.5 text-[10px]">
              <button
                type="button"
                onClick={() => setChartMode('rate')}
                className={`rounded px-2 py-0.5 ${chartMode === 'rate' ? 'bg-[var(--bg-panel)] text-[var(--text-primary)] font-medium' : 'text-[var(--text-muted)]'}`}
              >
                Rate / s
              </button>
              <button
                type="button"
                onClick={() => setChartMode('cumulative')}
                className={`rounded px-2 py-0.5 ${chartMode === 'cumulative' ? 'bg-[var(--bg-panel)] text-[var(--text-primary)] font-medium' : 'text-[var(--text-muted)]'}`}
              >
                Cumulative
              </button>
            </div>
          }
        >
          {resetsDetected > 0 && (
            <div className="mb-2 rounded border border-[var(--stream-recalled)]/40 bg-[var(--stream-recalled)]/10 px-2.5 py-1 text-[10px] text-[var(--stream-recalled)]">
              Detected {resetsDetected} counter reset / restart boundary — negative deltas suppressed.
            </div>
          )}
          {availableStreams.length === 0 || chartData.length === 0 ? (
            <EmptyState
              title={loadingHistory ? 'Loading history…' : 'No stream history in selected window'}
              detail="Raw counter samples will appear here as the sampler records telemetry for this individual."
            />
          ) : (
            <div className="h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                  <CartesianGrid stroke="var(--grid-line)" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="t"
                    tickFormatter={(v) => fmtClockTime(v)}
                    stroke="var(--text-muted)"
                    fontSize={10}
                    minTickGap={30}
                  />
                  <YAxis stroke="var(--text-muted)" fontSize={10} width={52} tickFormatter={(v) => fmtNumber(v, 1)} />
                  <Tooltip
                    labelFormatter={(v) => `Wall ${fmtClockTime(Number(v))}`}
                    contentStyle={{
                      backgroundColor: 'var(--bg-panel)',
                      border: '1px solid var(--border-strong)',
                      fontSize: 11,
                      color: 'var(--text-primary)',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 10, paddingTop: 6 }} />
                  {availableStreams.map((s) => (
                    <Line
                      key={s.metric}
                      type="monotone"
                      dataKey={s.metric}
                      name={s.label}
                      stroke={s.color}
                      strokeWidth={1.8}
                      dot={false}
                      connectNulls={false}
                      isAnimationActive={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>

        {/* Queues, work, and hardware summary */}
        <Card title="Queue states & work separation" subtitle="Actual exported native counters (null = unavailable)">
          <div className="space-y-0.5">
            <KVRow k="Active frontiers" v={fmtInt(numField('active_frontiers'))} mono />
            <KVRow k="Delayed frontiers" v={fmtInt(numField('delayed_frontiers'))} mono />
            <KVRow k="Parked frontiers" v={fmtInt(numField('parked_frontiers') ?? numField('parked_count'))} mono />
            <KVRow k="Ready breadth" v={fmtInt(numField('ready_breadth'))} mono />
            <KVRow k="Cold recalls" v={fmtInt(coldRecalls)} mono />
            <KVRow k="Dormant revivals" v={fmtInt(dormantRev)} mono />
            <KVRow k="Committed occurrences" v={fmtInt(committed)} mono />
            <KVRow k="Useful candidates" v={fmtInt(usefulCand)} mono />
            <KVRow k="Device throughput" v={itemsPerSec !== null ? `${fmtNumber(itemsPerSec, 0)} items/s` : '—'} mono />
            <KVRow k="Last batch time" v={lastBatchMs !== null ? `${fmtNumber(lastBatchMs, 2)} ms` : '—'} mono />
            <KVRow k="Lane drops" v={fmtInt(numField('lane_drops'))} mono />
            <KVRow k="RDV visits dropped" v={fmtInt(numField('rdv_visits_dropped'))} mono />
            <KVRow k="Process RSS" v={fmtBytes(individual.process_rss_bytes)} mono />
            <KVRow k="Hot / Warm / Cold" v={`${fmtBytes(numField('hot_bytes'))} / ${fmtBytes(numField('warm_bytes'))} / ${fmtBytes(numField('cold_bytes'))}`} mono />
            <KVRow k="Checkpoints" v={`${individual.checkpoint_count} (${individual.last_ckpt_id || 'none'})`} mono />
            <KVRow k="Source" v={individual.source || '—'} mono />
          </div>
        </Card>
      </div>

      {/* Throughput & batch latency chart */}
      <Card
        title="Throughput & batch latency"
        subtitle="Device items/sec separated from committed useful occurrences above"
      >
        {throughputData.length === 0 ? (
          <EmptyState title="No throughput history yet" detail="Waiting for items_per_sec or batch_ms samples." />
        ) : (
          <div className="h-[200px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={throughputData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="var(--grid-line)" strokeDasharray="3 3" />
                <XAxis dataKey="t" tickFormatter={(v) => fmtClockTime(v)} stroke="var(--text-muted)" fontSize={10} minTickGap={30} />
                <YAxis yAxisId="left" stroke="var(--text-muted)" fontSize={10} width={52} tickFormatter={(v) => fmtNumber(v, 0)} />
                <YAxis yAxisId="right" orientation="right" stroke="var(--text-muted)" fontSize={10} width={54} tickFormatter={(v) => `${Number(v).toFixed(2)}ms`} />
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
                <Line yAxisId="left" type="monotone" dataKey="items_per_sec" name="items/s" stroke="var(--accent)" strokeWidth={1.6} dot={false} connectNulls={false} isAnimationActive={false} />
                <Line yAxisId="right" type="monotone" dataKey="last_batch_ms" name="last_batch_ms" stroke="var(--stream-recalled)" strokeWidth={1.4} dot={false} connectNulls={false} isAnimationActive={false} />
                <Line yAxisId="right" type="monotone" dataKey="batch_ms" name="batch_ms" stroke="var(--stream-observed)" strokeWidth={1.4} dot={false} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>
    </div>
  );
}
