import type { OrganEventRecord, OrganEventsCoverage } from '../types';
import { asStrId, fmtClockTime, fmtDurationMs, fmtNumber } from '../lib/format';
import { Badge, Card, EmptyState, type BadgeTone } from './ui';

interface OrganTabProps {
  events: OrganEventRecord[];
  coverage: OrganEventsCoverage | null;
  loading: boolean;
  error: string | null;
  filters: {
    intentId: string;
    phase: string;
    status: string;
    includeDiagnostic: boolean;
  };
  onChangeFilters: (next: Partial<OrganTabProps['filters']>) => void;
  onRefresh: () => void;
  onJumpToActId: (actId: string) => void;
}

function phaseTone(phase?: string): BadgeTone {
  const p = (phase ?? '').toLowerCase();
  if (p === 'resume') return 'ok';
  if (p === 'response') return 'organ';
  if (p === 'dispatch' || p === 'wait') return 'imagined';
  if (p === 'timeout' || p === 'error' || p === 'refusal') return 'error';
  if (p === 'late') return 'recalled';
  return 'neutral';
}

export function OrganTab({
  events,
  coverage,
  loading,
  error,
  filters,
  onChangeFilters,
  onRefresh,
  onJumpToActId,
}: OrganTabProps) {
  return (
    <div className="space-y-4">
      <Card
        title="Organ interaction explorer (/api/v1/organ/events)"
        subtitle="Correlated schema=1 sidecar records · read-only, never dispatches requests"
        right={
          <button
            type="button"
            onClick={onRefresh}
            className="rounded border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[10px] font-medium hover:bg-[var(--bg-hover)]"
          >
            {loading ? 'Loading…' : 'Refresh'}
          </button>
        }
      >
        <div className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
          <input
            type="text"
            value={filters.intentId}
            onChange={(e) => onChangeFilters({ intentId: e.target.value })}
            placeholder="Filter intent_id…"
            className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 font-mono text-[11px] outline-none focus:border-[var(--accent)]"
          />
          <select
            value={filters.phase}
            onChange={(e) => onChangeFilters({ phase: e.target.value })}
            className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] outline-none focus:border-[var(--accent)]"
          >
            <option value="">All phases</option>
            <option value="dispatch">dispatch</option>
            <option value="wait">wait</option>
            <option value="response">response</option>
            <option value="resume">resume</option>
            <option value="refusal">refusal</option>
            <option value="timeout">timeout</option>
            <option value="late">late</option>
            <option value="feedback">feedback</option>
            <option value="error">error</option>
          </select>
          <select
            value={filters.status}
            onChange={(e) => onChangeFilters({ status: e.target.value })}
            className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] outline-none focus:border-[var(--accent)]"
          >
            <option value="">All statuses</option>
            <option value="ok">OK</option>
            <option value="timeout">TIMEOUT</option>
            <option value="refused">REFUSED</option>
            <option value="incompatible">INCOMPATIBLE</option>
            <option value="busy">BUSY</option>
            <option value="error_unknown">ERROR_UNKNOWN</option>
            <option value="late">LATE</option>
            <option value="dropped">DROPPED</option>
          </select>
          <label className="flex items-center gap-2 rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] cursor-pointer">
            <input
              type="checkbox"
              checked={filters.includeDiagnostic}
              onChange={(e) => onChangeFilters({ includeDiagnostic: e.target.checked })}
            />
            <span>Show derived diagnostic text</span>
          </label>
        </div>

        {coverage && (
          <div className="mb-3 flex flex-wrap gap-2 text-[10px] text-[var(--text-muted)]">
            <span>files read: {coverage.files_read}</span>
            <span>·</span>
            <span>bytes: {coverage.bytes_read.toLocaleString()}</span>
            <span>·</span>
            <span>schema: v{coverage.schema_version}</span>
            {coverage.partial_lines > 0 && <Badge tone="recalled">partial lines: {coverage.partial_lines}</Badge>}
            {coverage.corrupt_lines > 0 && <Badge tone="error">corrupt lines: {coverage.corrupt_lines}</Badge>}
            {coverage.duplicate_event_ids > 0 && <Badge tone="neutral">deduped: {coverage.duplicate_event_ids}</Badge>}
            {coverage.truncated_by_cap && <Badge tone="recalled">truncated by scan cap</Badge>}
          </div>
        )}

        {error && (
          <div className="mb-3 rounded border border-[var(--stream-error)]/40 bg-[var(--stream-error)]/10 px-2.5 py-1.5 text-[11px] text-[var(--stream-error)]">
            {error}
          </div>
        )}

        {events.length === 0 ? (
          <EmptyState
            title="No organ events found"
            detail="organ_events.jsonl is emitted when the V4 semantic organ service or episodic hub logs correlated interactions. Missing events are never fabricated."
          />
        ) : (
          <div className="space-y-2">
            {events.map((ev, i) => (
              <div
                key={`${ev.host}-${ev.run_id}-${ev.event_id || i}`}
                className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)]/35 p-2.5 text-[11px]"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Badge tone={phaseTone(ev.phase)}>{ev.phase || 'event'}</Badge>
                    <Badge tone={ev.status === 'OK' ? 'ok' : ev.status === 'TIMEOUT' || ev.status === 'REFUSED' ? 'error' : 'neutral'}>
                      {ev.status || '—'}
                    </Badge>
                    <span className="font-mono font-semibold">intent {ev.intent_id || '—'}</span>
                    <span className="font-mono text-[10px] text-[var(--text-muted)]">
                      gen {ev.wait_generation || '—'}
                    </span>
                    {ev.capability && <Badge tone="neutral">{ev.capability}</Badge>}
                    {ev.provenance ? <Badge tone="neutral">{asStrId(ev.provenance)}</Badge> : null}
                  </div>
                  <div className="font-mono text-[10px] text-[var(--text-muted)]">
                    {fmtClockTime(ev.wall_epoch_ms)} · life {fmtDurationMs(ev.lifetime_ms)}
                    {ev.latency_ms !== null && ev.latency_ms !== undefined ? ` · ${fmtNumber(ev.latency_ms, 1)}ms` : ''}
                  </div>
                </div>

                <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-[var(--text-secondary)]">
                  <span>run: <code className="text-[var(--text-primary)]">{ev.run_id}</code></span>
                  {ev.state_revision && <span>state_rev: <code>{ev.state_revision}</code></span>}
                  {ev.group_id && <span>group: <code>{ev.group_id}</code></span>}
                  {ev.source_act_id && (
                    <span>
                      source:{' '}
                      <button
                        type="button"
                        onClick={() => onJumpToActId(ev.source_act_id as string)}
                        className="font-mono text-[var(--accent)] hover:underline"
                      >
                        {ev.source_act_id}
                      </button>
                    </span>
                  )}
                  {Array.isArray(ev.result_act_ids) && ev.result_act_ids.length > 0 && (
                    <span>
                      results:{' '}
                      {ev.result_act_ids.map((rid, idx) => (
                        <button
                          key={rid}
                          type="button"
                          onClick={() => onJumpToActId(rid)}
                          className="font-mono text-[var(--accent)] hover:underline mr-1"
                        >
                          {rid}
                          {idx < (ev.result_act_ids?.length ?? 0) - 1 ? ',' : ''}
                        </button>
                      ))}
                    </span>
                  )}
                  {ev.reason && <span className="text-[var(--text-muted)]">reason: {ev.reason}</span>}
                </div>

                {ev.derived_diagnostic_text && (
                  <div className="mt-2 rounded border border-dashed border-[var(--stream-organ)]/40 bg-[var(--stream-organ)]/8 px-2.5 py-1.5">
                    <div className="text-[9px] font-semibold uppercase tracking-wider text-[var(--stream-organ)]">
                      Derived external diagnostic text — not core language-free native state or world truth
                    </div>
                    <p className="mt-0.5 text-[11px] text-[var(--text-secondary)] whitespace-pre-wrap break-words">
                      {ev.derived_diagnostic_text}
                    </p>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
