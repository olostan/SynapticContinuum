import { X } from 'lucide-react';
import type { MicroscopeSample } from '../types';
import { asStrId, fmtClockTime, fmtDurationMs, fmtNumber, roleBadgeTone } from '../lib/format';
import { Badge, KVRow } from './ui';

interface MicroscopeDrawerProps {
  sample: MicroscopeSample | null;
  onClose: () => void;
  onSelectActId: (actId: string) => void;
  onSelectTrajId: (trajId: string) => void;
  includeVectors: boolean;
  onRequestVectors: () => void;
}

export function MicroscopeDrawer({
  sample,
  onClose,
  onSelectActId,
  onSelectTrajId,
  includeVectors,
  onRequestVectors,
}: MicroscopeDrawerProps) {
  if (!sample) return null;
  const raw = sample.sample ?? {};
  const role = asStrId(raw.role) || 'UNKNOWN';
  const actId = asStrId(raw.act_id) || '—';
  const trajId = asStrId(sample.traj_id || raw.traj_id) || '—';
  const groupId = asStrId(raw.group_id) || '—';
  const schema = raw.schema ?? 1;
  const anchors = Array.isArray(raw.top3_anchors) ? raw.top3_anchors : [];
  const parents = Array.isArray(raw.parents) ? raw.parents : [];
  const materialParents = Array.isArray(raw.material_parents) ? raw.material_parents : [];
  const history = Array.isArray(raw.history) ? raw.history : [];
  const slots = Array.isArray(raw.context_slots) ? raw.context_slots : [];
  const alts = Array.isArray(raw.alternatives) ? raw.alternatives : [];
  const vec = Array.isArray(raw.primary_z) ? raw.primary_z : null;
  const geom = raw.geometry && typeof raw.geometry === 'object' ? (raw.geometry as Record<string, unknown>) : null;
  const interp = sample.interpretation ?? raw.interpretation;
  const specificEv = raw.specific_evidence && typeof raw.specific_evidence === 'object'
    ? (raw.specific_evidence as Record<string, unknown>)
    : null;
  const hasOrganChain =
    role === 'QUERY_RESULT' ||
    asStrId(raw.member_role) === 'QUERY_RESULT' ||
    (groupId !== '—' && groupId !== '0:0') ||
    (raw.source_id_hash !== undefined && raw.source_id_hash !== null);
  const gapNotes: string[] = [];
  if (raw.history_truncated === true) gapNotes.push('history_truncated (older steps evicted or outside kMaxHistory)');
  if (raw.history_vectors_dropped === true) gapNotes.push('history_vectors_dropped (size cap)');
  if (raw.capture_status === 'partial') {
    gapNotes.push(`partial_capture (${asStrId(raw.capture_reason) || 'size cap'})`);
  }
  if (!specificEv) gapNotes.push('specific_evidence unavailable for this ActId');

  return (
    <aside
      aria-label="Microscope sample details"
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-[var(--border-strong)] bg-[var(--bg-panel)] shadow-xl"
    >
      <header className="flex items-center justify-between gap-2 border-b border-[var(--border)] px-4 py-2.5">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-mono text-[12px] font-semibold truncate">{actId}</span>
            <Badge tone={roleBadgeTone(role)}>{role}</Badge>
            <Badge tone="neutral">v{schema}</Badge>
          </div>
          <div className="truncate text-[10px] text-[var(--text-muted)]">
            {sample.host} / {sample.run_id} · sample {asStrId(raw.sample_id) || 'legacy'}
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close detail drawer"
          className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          <X className="h-4 w-4" />
        </button>
      </header>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {/* Identity & Provenance */}
        <section>
          <h3 className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Identity &amp; provenance
          </h3>
          <div className="rounded border border-[var(--border)] bg-[var(--bg-subtle)]/40 px-2.5 py-1.5">
            <KVRow k="ActId" v={actId} mono />
            <KVRow
              k="TrajId"
              v={
                trajId !== '—' ? (
                  <button
                    type="button"
                    onClick={() => onSelectTrajId(trajId)}
                    className="font-mono text-[var(--accent)] underline hover:opacity-80"
                  >
                    {trajId}
                  </button>
                ) : (
                  '—'
                )
              }
            />
            <KVRow k="GroupId" v={groupId} mono />
            <KVRow k="Wall time" v={fmtClockTime(sample.wall_epoch_ms)} mono />
            <KVRow k="Lifetime" v={fmtDurationMs(sample.lifetime_ms)} mono />
            <KVRow k="Time domain" v={asStrId(raw.time_domain) || 'LIFETIME_MS'} mono />
            <KVRow k="Source time" v={raw.source_time_ms !== undefined && raw.source_time_ms !== null ? String(raw.source_time_ms) : 'null'} mono />
            <KVRow k="In silence" v={raw.in_silence === true ? 'true' : raw.in_silence === false ? 'false' : '—'} mono />
            <KVRow k="Profile" v={asStrId(raw.profile_id_full ?? raw.profile_id) || '—'} mono />
            <KVRow k="Model / H ver" v={`${raw.model_version ?? '—'} / ${raw.h_version ?? '—'}`} mono />
            <KVRow k="Law weights" v={asStrId(raw.active_law_weights) || '—'} mono />
            <KVRow k="Capture status" v={asStrId(raw.capture_status) || 'legacy'} mono />
            <KVRow k="Specific evidence" v={specificEv ? `sup=${asStrId(specificEv.support_count)} con=${asStrId(specificEv.contradiction_count)} cen=${asStrId(specificEv.censored_count)}${specificEv.link_basis ? ` · ${asStrId(specificEv.link_basis)}` : ''}` : `null (${asStrId(raw.specific_evidence_status) || 'unavailable_at_capture'})`} mono />
            {raw.run_global_last_matched_err !== undefined && raw.run_global_last_matched_err !== null && (
              <KVRow
                k="Run-global err (not this act)"
                v={raw.run_global_last_matched_err < 0 ? '— (none)' : fmtNumber(raw.run_global_last_matched_err, 4)}
                mono
              />
            )}
            {raw.matched_obs_cos_err !== undefined && raw.matched_obs_cos_err !== null && (
              <KVRow
                k="Act cos err"
                v={raw.matched_obs_cos_err < 0 ? '— (none)' : fmtNumber(raw.matched_obs_cos_err, 4)}
                mono
              />
            )}
            {hasOrganChain && (
              <KVRow
                k="Organ / group chain"
                v={`group=${groupId}${raw.source_id_hash ? ` · src=${asStrId(raw.source_id_hash)}` : ''}`}
                mono
              />
            )}
            {geom && (
              <KVRow
                k="Geometry"
                v={`space=${asStrId(geom.space_id)} v${asStrId(geom.version)} dim=${asStrId(geom.dim)}`}
                mono
              />
            )}
          </div>
          {gapNotes.length > 0 && (
            <div className="mt-2 rounded border border-[var(--stream-stale)]/50 bg-[var(--stream-stale)]/10 px-2.5 py-1.5 text-[10px] text-[var(--stream-stale)]">
              <div className="font-semibold uppercase tracking-wider text-[9px]">Explicit gaps / omissions</div>
              <ul className="mt-0.5 list-disc pl-4 space-y-0.5">
                {gapNotes.map((g, idx) => (
                  <li key={idx}>{g}</li>
                ))}
              </ul>
            </div>
          )}
        </section>

        {/* Approximate anchor interpretations (never labeled as decoded thought) */}
        <section>
          <h3 className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Approximate anchors (external hypothesis — not decoded thought)
          </h3>
          {anchors.length === 0 ? (
            <div className="text-[11px] text-[var(--text-muted)]">No anchors recorded for this sample.</div>
          ) : (
            <div className="space-y-1.5">
              {anchors.map((a, i) => {
                const score = a.cos ?? a.score;
                const margin =
                  i === 0 && anchors.length > 1 && score !== undefined && (anchors[1].cos ?? anchors[1].score) !== undefined
                    ? score - (anchors[1].cos ?? anchors[1].score ?? 0)
                    : null;
                return (
                  <div
                    key={`${a.anchor_id ?? a.idx ?? i}`}
                    className="rounded border border-[var(--border)] bg-[var(--bg-subtle)]/40 px-2.5 py-1.5 text-[11px]"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-medium truncate">
                        {asStrId(a.label ?? a.text ?? a.anchor_id ?? `anchor_${a.idx}`)}
                      </span>
                      <span className="font-mono text-[10px] text-[var(--text-secondary)] shrink-0">
                        cos {score !== undefined ? score.toFixed(4) : '—'}
                      </span>
                    </div>
                    {margin !== null && (
                      <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">
                        top1−top2 margin: {margin.toFixed(4)} {margin < 0.03 ? '(ambiguous)' : ''}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Optional precomputed interpretation sidecar */}
        {interp && typeof interp === 'object' && (
          <section>
            <h3 className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Precomputed interpretation sidecar (derived hypothesis)
            </h3>
            <pre className="max-h-44 overflow-auto rounded border border-[var(--border)] bg-[var(--bg-subtle)] p-2 text-[10px] text-[var(--text-secondary)]">
              {JSON.stringify(interp, null, 2)}
            </pre>
          </section>
        )}

        {/* Parents */}
        <section>
          <h3 className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Material parents ({materialParents.length || parents.length}) — distinct from context slots
          </h3>
          {materialParents.length > 0 ? (
            <div className="space-y-1">
              {materialParents.map((mp, idx) => {
                const pid = asStrId(mp.act_id);
                return (
                  <div key={`${pid}-${idx}`} className="flex items-center justify-between gap-2 rounded border border-[var(--border-strong)] bg-[var(--bg-subtle)]/40 px-2 py-1 text-[10px]">
                    <button
                      type="button"
                      onClick={() => onSelectActId(pid)}
                      className="font-mono text-[var(--accent)] hover:underline"
                    >
                      {pid}
                    </button>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <Badge tone="observed">{asStrId(mp.kind) || 'material'}</Badge>
                      {mp.score !== undefined && mp.score !== null && (
                        <span className="font-mono text-[var(--text-muted)]">{mp.score.toFixed(3)}</span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          ) : parents.length === 0 ? (
            <div className="text-[11px] text-[var(--text-muted)]">None recorded.</div>
          ) : (
            <div className="flex flex-wrap gap-1.5">
              {parents.map((p) => {
                const pid = asStrId(p);
                return (
                  <button
                    key={pid}
                    type="button"
                    onClick={() => onSelectActId(pid)}
                    className="rounded border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[10px] text-[var(--accent)] hover:bg-[var(--bg-hover)]"
                  >
                    {pid}
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Chronological retained trajectory history */}
        <section>
          <h3 className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Ordered own/ancestor history ({history.length}) {raw.history_newest_first === true ? '· newest→oldest' : ''}
          </h3>
          {history.length === 0 ? (
            <div className="text-[11px] text-[var(--text-muted)]">
              No retained walk_own history array in this sample (legacy v1 or omitted).
            </div>
          ) : (
            <ol className="space-y-1 border-l border-[var(--border-strong)] pl-3 text-[11px]">
              {history.map((h, i) => {
                const hid = asStrId(h.act_id);
                const tCur = typeof h.source_time_ms === 'number' ? h.source_time_ms : (typeof h.receipt_ms === 'number' ? h.receipt_ms : null);
                const prev = i > 0 ? history[i - 1] : null;
                const tPrev = prev ? (typeof prev.source_time_ms === 'number' ? prev.source_time_ms : (typeof prev.receipt_ms === 'number' ? prev.receipt_ms : null)) : null;
                const dt = tCur !== null && tPrev !== null ? Math.abs(tCur - tPrev) : null;
                return (
                  <li key={`${hid}-${i}`} className="flex items-center justify-between gap-2">
                    <div className="min-w-0 truncate">
                      {hid ? (
                        <button
                          type="button"
                          onClick={() => onSelectActId(hid)}
                          className="font-mono text-[var(--accent)] hover:underline"
                        >
                          {hid}
                        </button>
                      ) : (
                        <span className="font-mono text-[var(--text-muted)]">step {i}</span>
                      )}
                      {h.role && <span className="ml-1.5 text-[10px] text-[var(--text-muted)]">{h.role}</span>}
                      {h.has_vec === false && <span className="ml-1 text-[9px] text-[var(--stream-stale)]">[no vec]</span>}
                    </div>
                    <span className="font-mono text-[10px] text-[var(--text-muted)] shrink-0">
                      {dt !== null ? `Δ${dt}ms · ` : ''}
                      {h.rel_time_ms !== undefined && h.rel_time_ms !== null
                        ? `${h.rel_time_ms}ms`
                        : fmtDurationMs(h.lifetime_ms ?? tCur)}
                    </span>
                  </li>
                );
              })}
            </ol>
          )}
        </section>

        {/* Context slots (material vs candidate) */}
        <section>
          <h3 className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Context recipe slots ({slots.length})
          </h3>
          {slots.length === 0 ? (
            <div className="text-[11px] text-[var(--text-muted)]">
              {raw.context_contributors !== undefined
                ? `Legacy count only: ${raw.context_contributors} (slot details unavailable in v1).`
                : 'No context slot metadata recorded.'}
            </div>
          ) : (
            <div className="space-y-1 text-[10px]">
              {slots.map((sl, i) => (
                <div key={i} className="rounded border border-[var(--border)] bg-[var(--bg-subtle)]/30 px-2 py-1 flex items-center justify-between gap-2">
                  <span className="font-mono truncate">
                    {asStrId(sl.act_id || sl.window_id || `slot_${i}`)}
                  </span>
                  <div className="flex items-center gap-1 shrink-0">
                    <Badge tone={sl.material ? 'observed' : 'neutral'}>
                      {sl.material ? 'material' : 'candidate'}
                    </Badge>
                    {sl.discovery_route && <span className="text-[var(--text-muted)]">{sl.discovery_route}</span>}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Alternatives */}
        {alts.length > 0 && (
          <section>
            <h3 className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Alternatives / candidates ({alts.length})
            </h3>
            <div className="space-y-1 text-[10px]">
              {alts.map((alt, i) => (
                <div key={i} className="flex items-center justify-between rounded border border-dashed border-[var(--border-strong)] px-2 py-1">
                  <span className="font-mono truncate">{asStrId(alt.act_id || alt.label || `alt_${i}`)}</span>
                  <span className="text-[var(--text-muted)]">
                    {asStrId(alt.status || alt.kind || 'candidate')}
                    {alt.score !== undefined && alt.score !== null ? ` · ${alt.score.toFixed(3)}` : ''}
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Raw vector preview (on demand) */}
        <section>
          <h3 className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Raw embedding vector (on demand)
          </h3>
          {vec ? (
            <details className="rounded border border-[var(--border)] bg-[var(--bg-subtle)]/40 p-2">
              <summary className="cursor-pointer text-[11px] font-medium text-[var(--text-secondary)]">
                Show primary_z ({vec.length} floats)
              </summary>
              <pre className="mt-2 max-h-40 overflow-auto text-[10px] text-[var(--text-muted)]">
                {vec.map((x) => (typeof x === 'number' ? x.toFixed(5) : String(x))).join(', ')}
              </pre>
            </details>
          ) : (
            <div className="flex items-center justify-between gap-2 rounded border border-dashed border-[var(--border)] px-2.5 py-2 text-[11px] text-[var(--text-muted)]">
              <span>
                {includeVectors
                  ? 'No primary_z vector stored in this sample (v1 or dropped for size cap).'
                  : 'Vectors excluded by default to keep polling lightweight.'}
              </span>
              {!includeVectors && (
                <button
                  type="button"
                  onClick={onRequestVectors}
                  className="shrink-0 rounded border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-[10px] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                >
                  Load vectors
                </button>
              )}
            </div>
          )}
        </section>
      </div>
    </aside>
  );
}
