import type { HealthResponse, HostSnapshot, IndividualRecord } from '../types';
import { fmtAgeMs, fmtBytes, fmtDurationMs, fmtInt, fmtNumber, fmtPct } from '../lib/format';
import { Badge, Card, EmptyState, KVRow, MetricTile } from './ui';

interface FleetHealthTabProps {
  health: HealthResponse | null;
  hosts: HostSnapshot[];
  individuals: IndividualRecord[];
  onSelectIndividual: (host: string, id: string) => void;
}

export function FleetHealthTab({
  health,
  hosts,
  individuals,
  onSelectIndividual,
}: FleetHealthTabProps) {
  return (
    <div className="space-y-4">
      {/* Sampler, retention & SSE stats */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card title="Sampler health" subtitle={health ? `bind ${health.bind} · v${health.version}` : undefined}>
          {!health ? (
            <EmptyState title="Waiting for /api/v1/health" />
          ) : (
            <div className="space-y-0.5">
              <KVRow k="Status" v={<Badge tone={health.sampler.stale ? 'stale' : 'ok'}>{health.sampler.stale ? 'stale' : health.sampler.status}</Badge>} />
              <KVRow k="Read-only" v={health.read_only ? 'enforced' : 'false'} mono />
              <KVRow k="Cadence" v={`${health.sampler.cadence_sec.toFixed(1)}s`} mono />
              <KVRow k="Sample age" v={fmtAgeMs(health.sampler.sample_age_ms)} mono />
              <KVRow k="Sample count" v={fmtInt(health.sampler.sample_count)} mono />
              <KVRow k="Error count" v={fmtInt(health.sampler.error_count)} mono />
              <KVRow k="Uptime" v={fmtDurationMs(health.uptime_sec * 1000)} mono />
            </div>
          )}
        </Card>

        <Card title="Telemetry retention" subtitle="Bounded RAM ring + rotating gzip archive">
          {!health ? (
            <EmptyState title="Waiting for retention stats" />
          ) : (
            <div className="space-y-0.5">
              <KVRow k="Ring samples" v={`${fmtInt(health.retention.ring_samples)} / ${fmtInt(health.retention.max_ring_samples)}`} mono />
              <KVRow k="Ring bytes (est)" v={`${fmtBytes(health.retention.ring_bytes_estimate)} / ${fmtBytes(health.retention.max_ring_bytes)}`} mono />
              <KVRow k="Disk chunks" v={fmtInt(health.retention.disk_chunk_count)} mono />
              <KVRow k="Disk usage" v={`${fmtBytes(health.retention.disk_bytes)} / ${fmtBytes(health.retention.max_disk_bytes)}`} mono />
              <KVRow k="Total ingested" v={fmtInt(health.retention.total_ingested)} mono />
              <KVRow k="Evicted / dropped" v={`${fmtInt(health.retention.ring_evicted)} / ${fmtInt(health.retention.dropped_samples)}`} mono />
              <KVRow k="Gaps / flush errs" v={`${fmtInt(health.retention.gaps_detected)} / ${fmtInt(health.retention.flush_errors)}`} mono />
              {health.storage_tier && (
                <div className="mt-2 border-t border-[var(--border)] pt-2 text-[10px] text-[var(--text-muted)]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold uppercase tracking-wider">12TB HDD</span>
                    <Badge tone={health.storage_tier.cold_hdd_attached ? 'ok' : 'stale'}>
                      {health.storage_tier.cold_hdd_attached ? 'attached' : 'not attached'}
                    </Badge>
                  </div>
                  <div className="mt-1 font-mono text-[9px] break-all">scratch: {health.storage_tier.active_scratch}</div>
                </div>
              )}
            </div>
          )}
        </Card>

        <Card title="SSE broadcaster & peers" subtitle="Shared snapshot stream (zero per-client native work)">
          <div className="space-y-0.5">
            {health?.sse ? (
              <>
                <KVRow k="Active streams" v={`${health.sse.active_connections} / ${health.sse.max_connections}`} mono />
                <KVRow k="Broadcast / dropped" v={`${fmtInt(health.sse.events_broadcast)} / ${fmtInt(health.sse.events_dropped)}`} mono />
                <KVRow k="Gap events / rejected" v={`${fmtInt(health.sse.gap_events_emitted)} / ${fmtInt(health.sse.rejected_connections)}`} mono />
                <KVRow k="Replay buffer" v={`${health.sse.replay_buffered} msgs`} mono />
              </>
            ) : (
              <div className="text-[11px] text-[var(--text-muted)] py-1">SSE broadcaster disabled on this listener.</div>
            )}
            <div className="mt-2 border-t border-[var(--border)] pt-2">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Configured peers ({health?.peers?.length ?? 0})
              </div>
              {health?.peers && health.peers.length > 0 ? (
                health.peers.map((p) => (
                  <KVRow
                    key={p.name}
                    k={p.name}
                    v={
                      <Badge tone={p.status === 'ok' && !p.stale ? 'ok' : 'stale'} title={p.last_error}>
                        {p.status}
                      </Badge>
                    }
                  />
                ))
              ) : (
                <div className="text-[11px] text-[var(--text-muted)]">Single-host mode (no peers configured).</div>
              )}
            </div>
          </div>
        </Card>
      </div>

      {/* Host cards */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {hosts.length === 0 ? (
          <EmptyState title="No host snapshots available" />
        ) : (
          hosts.map((h) => (
            <Card
              key={h.host_id}
              title={h.host_id}
              preserveTitleCase
              subtitle={`${h.os}/${h.arch} · ${h.cpu.cores} cores · probe ${h.probe_duration_ms}ms · age ${fmtAgeMs(h.sample_age_ms)}`}
              right={
                <>
                  {h.memory.unified_memory && (
                    <Badge tone="neutral" title="Apple Silicon unified memory: GPU shares system RAM; VRAM is never double-counted">
                      Unified RAM (no GPU add)
                    </Badge>
                  )}
                  <Badge tone={h.stale ? 'stale' : h.status === 'ok' ? 'ok' : 'error'}>
                    {h.stale ? 'stale' : h.status}
                  </Badge>
                </>
              }
            >
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <MetricTile
                  label="CPU util"
                  value={fmtPct(h.cpu.util_pct)}
                  sub={h.cpu.load_1m !== null ? `load ${h.cpu.load_1m.toFixed(2)}` : undefined}
                  missingReason={h.cpu.util_pct === null ? h.cpu.missing_reason || 'unavailable' : undefined}
                />
                <MetricTile
                  label={h.memory.unified_memory ? 'Unified RAM' : 'Physical RAM'}
                  value={fmtPct(h.memory.used_pct)}
                  sub={`${fmtBytes(h.memory.used_bytes)} / ${fmtBytes(h.memory.total_bytes)}`}
                  missingReason={h.memory.used_pct === null ? h.memory.missing_reason || 'unavailable' : undefined}
                />
                <MetricTile
                  label="Thermal max"
                  value={h.thermal.max_temp_c !== null ? `${h.thermal.max_temp_c.toFixed(1)}` : '—'}
                  unit={h.thermal.max_temp_c !== null ? '°C' : undefined}
                  tone={h.thermal.thermal_warning ? 'error' : undefined}
                  missingReason={h.thermal.max_temp_c === null ? h.thermal.missing_reason || 'unavailable' : undefined}
                />
                <MetricTile
                  label="Disk avail"
                  value={fmtBytes(h.disk.available_bytes)}
                  sub={h.disk.total_bytes ? `of ${fmtBytes(h.disk.total_bytes)}` : undefined}
                  missingReason={h.disk.available_bytes === null ? h.disk.missing_reason || 'unavailable' : undefined}
                />
              </div>

              {h.memory.pressure_some_avg10 !== null && (
                <div className="mt-2 text-[10px] text-[var(--text-muted)]">
                  Memory pressure (some avg10): {h.memory.pressure_some_avg10.toFixed(2)}%
                </div>
              )}

              {/* GPU devices — null sensors stay — with missing_reason */}
              <div className="mt-3 space-y-1.5">
                {h.gpus.length === 0 ? (
                  <div className="text-[11px] text-[var(--text-muted)]">
                    GPUs: none detected ({h.gpu_missing_reason || 'unavailable'})
                  </div>
                ) : (
                  h.gpus.map((g) => (
                    <div
                      key={g.device_id}
                      className="rounded border border-[var(--border)] bg-[var(--bg-subtle)]/40 px-2.5 py-1.5 text-[11px]"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-medium">
                          {g.device_id} · {g.name}
                        </span>
                        <div className="flex items-center gap-1">
                          <Badge tone="neutral">{g.backend}</Badge>
                          {g.unified_memory && (
                            <Badge tone="neutral">shared w/ RAM (VRAM null)</Badge>
                          )}
                        </div>
                      </div>
                      <div className="mt-1 grid grid-cols-2 gap-x-4 gap-y-0.5 font-mono text-[10px] text-[var(--text-secondary)] sm:grid-cols-4">
                        <span title={g.util_missing_reason}>
                          util: {fmtPct(g.util_pct)}
                        </span>
                        <span title={g.vram_missing_reason}>
                          vram: {g.unified_memory ? '— (unified)' : `${fmtBytes(g.vram_used_bytes)} / ${fmtBytes(g.vram_total_bytes)}`}
                        </span>
                        <span title={g.temp_missing_reason}>
                          temp: {g.temp_c !== null ? `${g.temp_c.toFixed(0)}°C` : '—'}
                        </span>
                        <span title={g.power_missing_reason}>
                          pwr: {g.power_watts !== null ? `${g.power_watts.toFixed(1)}W` : '—'}
                        </span>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </Card>
          ))
        )}
      </div>

      {/* Read-only host / individual comparison table */}
      <Card
        title={`Fleet individuals (${individuals.length})`}
        subtitle="Read-only comparison · select any row to focus observatory"
      >
        {individuals.length === 0 ? (
          <EmptyState title="No individuals registered in root directory" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[11px] border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-1.5 pr-3">Host</th>
                  <th className="py-1.5 pr-3">Individual</th>
                  <th className="py-1.5 pr-3">Backend</th>
                  <th className="py-1.5 pr-3">State</th>
                  <th className="py-1.5 pr-3">Lifetime</th>
                  <th className="py-1.5 pr-3">Tick</th>
                  <th className="py-1.5 pr-3">RSS</th>
                  <th className="py-1.5 pr-3">Law profile</th>
                  <th className="py-1.5">Age</th>
                </tr>
              </thead>
              <tbody>
                {individuals.map((ind) => (
                  <tr
                    key={`${ind.host}|${ind.individual_id}`}
                    onClick={() => onSelectIndividual(ind.host, ind.individual_id)}
                    className="cursor-pointer border-b border-[var(--border)]/50 hover:bg-[var(--bg-hover)]/60"
                  >
                    <td className="py-1.5 pr-3 font-mono">{ind.host}</td>
                    <td className="py-1.5 pr-3 font-mono font-medium text-[var(--accent)]">{ind.individual_id}</td>
                    <td className="py-1.5 pr-3">{ind.backend}</td>
                    <td className="py-1.5 pr-3">
                      <Badge tone={ind.stale ? 'stale' : ind.state === 'running' ? 'ok' : ind.state === 'faulted' ? 'error' : 'neutral'}>
                        {ind.effective_state || ind.state}
                      </Badge>
                    </td>
                    <td className="py-1.5 pr-3 font-mono">{fmtDurationMs(ind.lifetime_ms)}</td>
                    <td className="py-1.5 pr-3 font-mono">{fmtNumber(ind.tick, 0)}</td>
                    <td className="py-1.5 pr-3 font-mono">{fmtBytes(ind.process_rss_bytes)}</td>
                    <td className="py-1.5 pr-3 font-mono text-[10px]">{ind.law_profile || '—'}</td>
                    <td className="py-1.5 font-mono text-[10px] text-[var(--text-muted)]">{fmtAgeMs(ind.sample_age_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
