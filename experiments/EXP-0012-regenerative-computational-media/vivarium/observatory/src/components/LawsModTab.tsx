import { useMemo } from 'react';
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
import type { IndividualRecord, MetricSample, MicroscopeSample } from '../types';
import { fmtClockTime, fmtInt, fmtNumber } from '../lib/format';
import { buildCumulativeSeries, MOD_CHANNEL_LABELS, pivotSeriesByTime } from '../lib/metrics';
import { Badge, Card, EmptyState, KVRow, MetricTile } from './ui';

interface LawsModTabProps {
  individual?: IndividualRecord;
  rawHistory: MetricSample[];
  microscopeSamples: MicroscopeSample[];
}

export function LawsModTab({ individual, rawHistory, microscopeSamples }: LawsModTabProps) {
  const perf = individual?.latest_perf ?? {};
  const native = individual?.latest_native ?? {};

  const numField = (k: string): number | null => {
    const v = perf[k] ?? native[k];
    return typeof v === 'number' && Number.isFinite(v) ? v : null;
  };

  // Latest real M6 vector from microscope sample or native latest_native (never synthesized).
  const latestModM = useMemo<number[] | null>(() => {
    const nm = native.mod_m;
    if (Array.isArray(nm) && nm.length === 6 && nm.every((v) => typeof v === 'number' && Number.isFinite(v))) {
      return nm as number[];
    }
    for (const s of microscopeSamples) {
      if (individual && s.run_id && s.run_id !== individual.individual_id) continue;
      const m = s.sample?.mod_m;
      if (Array.isArray(m) && m.length === 6 && m.every((v) => typeof v === 'number' && Number.isFinite(v))) {
        return m;
      }
    }
    return null;
  }, [native, microscopeSamples, individual]);

  // M6 time-series extracted from real retained microscope samples.
  const modSeries = useMemo(() => {
    const rows = microscopeSamples
      .filter((s) => (!individual || !s.run_id || s.run_id === individual.individual_id))
      .filter((s) => Array.isArray(s.sample?.mod_m) && s.sample.mod_m.length === 6 && s.wall_epoch_ms)
      .sort((a, b) => (a.wall_epoch_ms ?? 0) - (b.wall_epoch_ms ?? 0))
      .slice(-200);
    return rows.map((s) => {
      const m = s.sample.mod_m as number[];
      return {
        t: s.wall_epoch_ms as number,
        M0: m[0],
        M1: m[1],
        M2: m[2],
        M3: m[3],
        M4: m[4],
        M5: m[5],
      };
    });
  }, [microscopeSamples, individual]);

  // Prospective prediction errors per law (never pooled as a single winner).
  const errorData = useMemo(() => {
    const keys = [
      'prospective_p0_cos_error',
      'prospective_p1_cos_error',
      'prospective_p2_cos_error',
      'p0_cos_error',
      'p1_cos_error',
      'p2_cos_error',
    ];
    const m: Record<string, ReturnType<typeof buildCumulativeSeries>> = {};
    for (const k of keys) {
      const pts = rawHistory.filter(
        (s) => s.metric === k && (!individual || !s.run_id || s.run_id === individual.individual_id)
      );
      if (pts.length > 0) m[k] = buildCumulativeSeries(pts);
    }
    return pivotSeriesByTime(m, 1000);
  }, [rawHistory, individual]);

  const lawProfile = individual?.law_profile || (typeof native.law_profile === 'string' ? native.law_profile : '—');
  const activeLawFromMicro = microscopeSamples.find((s) => s.sample?.active_law_weights)?.sample?.active_law_weights;

  const steerExample = individual
    ? `vivarium steer --individual-id ${individual.individual_id} --type ramp_law --payload '{"law":"P2b","target_weight":0.5}' --wait`
    : `vivarium steer --individual-id <id> --type ramp_law --payload '{"law":"P2b","target_weight":0.5}' --wait`;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card
          title="Law configuration & effective versions"
          subtitle="Read-only reflection of native snapshot metadata — no emotion labels"
          right={<Badge tone="neutral">read-only</Badge>}
        >
          <div className="space-y-0.5">
            <KVRow k="Configured / active profile" v={lawProfile} mono />
            <KVRow k="Latest microscope law weights" v={activeLawFromMicro || '—'} mono />
            <KVRow k="P2 model version" v={fmtInt(numField('p2_model_version'))} mono />
            <KVRow k="H1 representation dim" v={fmtInt(numField('h1_dim'))} mono />
            <KVRow k="Active regime models" v={fmtInt(numField('active_regime_models'))} mono />
            <KVRow k="Learner fits attempted" v={fmtInt(numField('learner_fits'))} mono />
            <KVRow k="Law shadow evals" v={fmtInt(numField('law_shadow_evals'))} mono />
            <KVRow k="Control audit seq" v={fmtInt(numField('control_audit_seq'))} mono />
            <KVRow k="Modulation rev" v={fmtInt(numField('mod_rev'))} mono />
            <KVRow k="Self-mod F_m pred err" v={fmtNumber(numField('fm_pred_err'), 4)} mono />
            <KVRow k="Prospective censored" v={fmtInt(numField('prospective_censored'))} mono />
            <KVRow k="Prospective contradictions" v={fmtInt(numField('prospective_contradictions'))} mono />
            <div className="my-1.5 border-t border-[var(--border)]" />
            <KVRow k="Law profile rev" v={fmtInt(numField('law_profile_rev'))} mono />
            <KVRow k="Ramp state" v={typeof native.law_ramp_state === 'string' ? native.law_ramp_state : '—'} mono />
            <KVRow k="Ramp progress" v={numField('law_ramp_progress') !== null ? `${((numField('law_ramp_progress') ?? 0) * 100).toFixed(1)}%` : '—'} mono />
            <KVRow k="Ramp rollbacks" v={fmtInt(numField('law_ramp_rollback_count'))} mono />
            <KVRow k="Ramp batches / items" v={`${fmtInt(numField('law_ramp_batches_influenced'))} / ${fmtInt(numField('law_ramp_items_influenced'))}`} mono />
            <KVRow k="M6 mod batches / items" v={`${fmtInt(numField('m6_mod_batches_influenced'))} / ${fmtInt(numField('m6_mod_items_influenced'))}`} mono />
          </div>
        </Card>

        <Card
          title="M6 modulation channels (range [-1, 1])"
          subtitle="Drive semantics from runtime/modulation_alloc.cpp (no human emotion labels)"
        >
          {!latestModM ? (
            <EmptyState
              title="No M6 vector in latest snapshot"
              detail="Enable microscope sampling (--microscope-interval-sec 1) or export mod_m in v4_telemetry_latest.json to view raw M0–M5 values."
            />
          ) : (
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
              {MOD_CHANNEL_LABELS.map((ch, idx) => {
                const v = latestModM[idx];
                const pct = Math.min(100, Math.max(0, ((v + 1) / 2) * 100));
                return (
                  <div key={ch.key} className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)]/50 p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[11px] font-semibold">{ch.name}</span>
                      <span className="font-mono text-[11px] tabular-nums">{v.toFixed(4)}</span>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full rounded bg-[var(--border)] relative overflow-hidden">
                      <div className="absolute top-0 bottom-0 left-1/2 w-px bg-[var(--text-muted)]/60" />
                      <div
                        className="absolute top-0 bottom-0 bg-[var(--accent)]"
                        style={{
                          left: `${Math.min(50, pct)}%`,
                          width: `${Math.abs(pct - 50)}%`,
                        }}
                      />
                    </div>
                    <div className="mt-1 text-[9px] text-[var(--text-muted)]">{ch.drives}</div>
                  </div>
                );
              })}
            </div>
          )}
        </Card>
      </div>

      {/* M6 historical curve from retained microscope samples */}
      <Card title="M6 channel trajectory (from retained microscope samples)" subtitle="Neutral raw values bounded in [-1, 1]">
        {modSeries.length < 2 ? (
          <EmptyState
            title="Insufficient microscope samples for M6 trend"
            detail="Need at least 2 retained microscope samples carrying mod_m."
          />
        ) : (
          <div className="h-[220px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={modSeries} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="var(--grid-line)" strokeDasharray="3 3" />
                <XAxis dataKey="t" tickFormatter={(v) => fmtClockTime(v)} stroke="var(--text-muted)" fontSize={10} minTickGap={30} />
                <YAxis domain={[-1, 1]} stroke="var(--text-muted)" fontSize={10} width={44} />
                <Tooltip
                  labelFormatter={(v) => `Wall ${fmtClockTime(Number(v))}`}
                  contentStyle={{ backgroundColor: 'var(--bg-panel)', border: '1px solid var(--border-strong)', fontSize: 11 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {['M0', 'M1', 'M2', 'M3', 'M4', 'M5'].map((k, i) => (
                  <Line
                    key={k}
                    type="monotone"
                    dataKey={k}
                    stroke={['#2dd4bf', '#38bdf8', '#fbbf24', '#a78bfa', '#fb7185', '#4ade80'][i]}
                    strokeWidth={1.5}
                    dot={false}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>

      {/* Prospective error per law */}
      <Card
        title="Prediction error per law (cosine distance: 1 − dot)"
        subtitle="Displayed separately per law — do not interpret pooled incomparable cohorts as a single winner"
      >
        <div className="mb-3 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
          <MetricTile label="P0 cos err" value={fmtNumber(numField('p0_cos_error'), 3)} />
          <MetricTile label="P1 cos err" value={fmtNumber(numField('p1_cos_error'), 3)} />
          <MetricTile label="P2 cos err" value={fmtNumber(numField('p2_cos_error'), 3)} />
          <MetricTile label="Prosp. P0" value={fmtNumber(numField('prospective_p0_cos_error'), 3)} />
          <MetricTile label="Prosp. P1" value={fmtNumber(numField('prospective_p1_cos_error'), 3)} />
          <MetricTile label="Prosp. P2" value={fmtNumber(numField('prospective_p2_cos_error'), 3)} />
        </div>
        {errorData.length === 0 ? (
          <EmptyState title="No error history in current window" detail="Error series appear as telemetry accumulates." />
        ) : (
          <div className="h-[220px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={errorData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="var(--grid-line)" strokeDasharray="3 3" />
                <XAxis dataKey="t" tickFormatter={(v) => fmtClockTime(v)} stroke="var(--text-muted)" fontSize={10} minTickGap={30} />
                <YAxis stroke="var(--text-muted)" fontSize={10} width={48} tickFormatter={(v) => fmtNumber(v, 2)} />
                <Tooltip
                  labelFormatter={(v) => `Wall ${fmtClockTime(Number(v))}`}
                  contentStyle={{ backgroundColor: 'var(--bg-panel)', border: '1px solid var(--border-strong)', fontSize: 11 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="p0_cos_error" name="P0" stroke="var(--stream-stale)" strokeWidth={1.5} dot={false} connectNulls={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="p1_cos_error" name="P1" stroke="var(--stream-imagined)" strokeWidth={1.5} dot={false} connectNulls={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="p2_cos_error" name="P2" stroke="var(--stream-observed)" strokeWidth={1.5} dot={false} connectNulls={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="prospective_p0_cos_error" name="Prosp P0" stroke="var(--stream-stale)" strokeDasharray="4 3" strokeWidth={1.4} dot={false} connectNulls={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="prospective_p1_cos_error" name="Prosp P1" stroke="var(--stream-imagined)" strokeDasharray="4 3" strokeWidth={1.4} dot={false} connectNulls={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="prospective_p2_cos_error" name="Prosp P2" stroke="var(--stream-observed)" strokeDasharray="4 3" strokeWidth={1.4} dot={false} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>

      {/* Safe trusted CLI steering reference */}
      <Card
        title="Trusted local CLI steering (no public web write endpoints)"
        subtitle="Use the local Vivarium CLI for authorized interventions; public API/SSE remain strictly GET/HEAD"
      >
        <pre className="overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg-subtle)] p-2.5 text-[11px] text-[var(--text-primary)]">
          <code>{steerExample}</code>
        </pre>
      </Card>
    </div>
  );
}
