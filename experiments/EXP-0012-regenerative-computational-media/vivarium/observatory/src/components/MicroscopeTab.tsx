import { useMemo, useState } from 'react';
import {
  Background,
  Controls,
  Handle,
  Position,
  ReactFlow,
  type NodeProps,
  type NodeTypes,
} from '@xyflow/react';
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { MicroscopeSample } from '../types';
import { asStrId, fmtClockTime, fmtDurationMs, roleBadgeTone } from '../lib/format';
import {
  buildBoundedMicroscopeDAG,
  MAX_DAG_NODES,
  sampleKey,
  topAnchorLabel,
  type DagNodeData,
} from '../lib/microscope';
import { computePCA2D } from '../lib/pca';
import { Badge, Card, EmptyState } from './ui';
import { MicroscopeDrawer } from './MicroscopeDrawer';

function MicroscopeNode({ data }: NodeProps) {
  const d = data as unknown as DagNodeData;
  const borderVar = d.missing
    ? 'var(--stream-stale)'
    : d.tone === 'observed'
      ? 'var(--stream-observed)'
      : d.tone === 'imagined'
        ? 'var(--stream-imagined)'
        : d.tone === 'recalled'
          ? 'var(--stream-recalled)'
          : d.tone === 'organ'
            ? 'var(--stream-organ)'
            : d.tone === 'error'
              ? 'var(--stream-error)'
              : 'var(--border-strong)';

  return (
    <div
      style={{
        borderColor: borderVar,
        borderStyle: d.missing ? 'dashed' : 'solid',
        boxShadow: d.selected ? `0 0 0 2px var(--accent)` : undefined,
      }}
      className="w-[178px] rounded-md border bg-[var(--bg-panel)] px-2.5 py-1.5 text-left"
    >
      <Handle type="target" position={Position.Left} style={{ background: borderVar, width: 6, height: 6 }} />
      <div className="flex items-center justify-between gap-1">
        <span className="truncate font-mono text-[10px] font-semibold text-[var(--text-primary)]">{d.label}</span>
        <span
          className="text-[9px] font-medium uppercase shrink-0"
          style={{ color: borderVar }}
        >
          {d.missing ? 'ref?' : d.role.slice(0, 4)}
        </span>
      </div>
      <div className="truncate text-[9px] text-[var(--text-muted)]">traj {d.trajId}</div>
      {d.topAnchor && (
        <div className="mt-0.5 truncate text-[10px] text-[var(--text-secondary)]">{d.topAnchor}</div>
      )}
      <Handle type="source" position={Position.Right} style={{ background: borderVar, width: 6, height: 6 }} />
    </div>
  );
}

const NODE_TYPES: NodeTypes = {
  microscopeNode: MicroscopeNode,
};

interface MicroscopeTabProps {
  samples: MicroscopeSample[];
  loading: boolean;
  error: string | null;
  filters: {
    trajId: string;
    actId: string;
    role: string;
    search: string;
    includeVectors: boolean;
  };
  onChangeFilters: (next: Partial<MicroscopeTabProps['filters']>) => void;
  onRefresh: () => void;
  initialActId?: string;
}

export function MicroscopeTab({
  samples,
  loading,
  error,
  filters,
  onChangeFilters,
  onRefresh,
  initialActId,
}: MicroscopeTabProps) {
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'dag' | 'pca'>('dag');

  const filtered = useMemo(() => {
    const q = filters.search.trim().toLowerCase();
    const roleQ = filters.role.trim().toUpperCase();
    return samples
      .filter((s) => {
        if (roleQ && roleQ !== 'ALL' && (s.sample?.role ?? '').toUpperCase() !== roleQ) return false;
        if (filters.trajId.trim() && !(s.traj_id || s.sample?.traj_id || '').includes(filters.trajId.trim())) {
          return false;
        }
        if (filters.actId.trim() && !asStrId(s.sample?.act_id).includes(filters.actId.trim())) return false;
        if (q) {
          const hay = [
            asStrId(s.sample?.act_id),
            asStrId(s.traj_id || s.sample?.traj_id),
            asStrId(s.sample?.role),
            asStrId(s.sample?.group_id),
            topAnchorLabel(s),
          ]
            .join(' ')
            .toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .slice(0, 200);
  }, [samples, filters]);

  const selectedSample = useMemo(() => {
    if (selectedKey) {
      return filtered.find((s) => sampleKey(s) === selectedKey) ?? samples.find((s) => sampleKey(s) === selectedKey) ?? null;
    }
    if (initialActId) {
      return samples.find((s) => asStrId(s.sample?.act_id) === initialActId) ?? null;
    }
    return null;
  }, [selectedKey, initialActId, filtered, samples]);

  const dag = useMemo(
    () =>
      buildBoundedMicroscopeDAG(
        filtered,
        selectedSample ? asStrId(selectedSample.sample?.act_id) : undefined,
        MAX_DAG_NODES
      ),
    [filtered, selectedSample]
  );

  const pca = useMemo(() => {
    if (!filters.includeVectors) return null;
    const vecItems = filtered
      .filter((s) => Array.isArray(s.sample?.primary_z))
      .slice(0, 100)
      .map((s) => ({
        id: asStrId(s.sample?.act_id) || sampleKey(s),
        label: topAnchorLabel(s) || asStrId(s.sample?.act_id),
        role: asStrId(s.sample?.role) || 'UNKNOWN',
        vec: s.sample.primary_z as number[],
      }));
    return computePCA2D(vecItems);
  }, [filtered, filters.includeVectors]);

  const handleSelectActId = (actId: string) => {
    const found = samples.find((s) => asStrId(s.sample?.act_id) === actId);
    if (found) {
      setSelectedKey(sampleKey(found));
    } else {
      onChangeFilters({ actId });
    }
  };

  return (
    <div className="space-y-4">
      <Card
        title="Semantic microscope (retained samples only)"
        subtitle="Bounded DAG (≤100 nodes) · solid edges = recorded parent/history · dashed = missing ref or candidate alternative"
        right={
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setViewMode('dag')}
              className={`rounded border px-2 py-0.5 text-[10px] font-medium ${
                viewMode === 'dag'
                  ? 'border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--accent)]'
                  : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]'
              }`}
            >
              Trajectory DAG
            </button>
            <button
              type="button"
              onClick={() => {
                setViewMode('pca');
                if (!filters.includeVectors) onChangeFilters({ includeVectors: true });
              }}
              className={`rounded border px-2 py-0.5 text-[10px] font-medium ${
                viewMode === 'pca'
                  ? 'border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--accent)]'
                  : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]'
              }`}
            >
              2D PCA
            </button>
            <button
              type="button"
              onClick={onRefresh}
              className="rounded border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[10px] font-medium hover:bg-[var(--bg-hover)]"
            >
              {loading ? 'Loading…' : 'Refresh'}
            </button>
          </div>
        }
      >
        {/* Filters */}
        <div className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
          <input
            type="text"
            value={filters.search}
            onChange={(e) => onChangeFilters({ search: e.target.value })}
            placeholder="Search anchor / id / role…"
            className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] outline-none focus:border-[var(--accent)]"
          />
          <input
            type="text"
            value={filters.trajId}
            onChange={(e) => onChangeFilters({ trajId: e.target.value })}
            placeholder="TrajId (e.g. 1:34)"
            className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 font-mono text-[11px] outline-none focus:border-[var(--accent)]"
          />
          <input
            type="text"
            value={filters.actId}
            onChange={(e) => onChangeFilters({ actId: e.target.value })}
            placeholder="ActId (e.g. 1:80)"
            className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 font-mono text-[11px] outline-none focus:border-[var(--accent)]"
          />
          <select
            value={filters.role}
            onChange={(e) => onChangeFilters({ role: e.target.value })}
            className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] outline-none focus:border-[var(--accent)]"
          >
            <option value="ALL">All roles</option>
            <option value="OBSERVED_REPORT">OBSERVED_REPORT</option>
            <option value="IMAGINED">IMAGINED</option>
            <option value="RECALLED">RECALLED</option>
            <option value="QUERY_RESULT">QUERY_RESULT</option>
          </select>
          <label className="flex items-center gap-2 rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] cursor-pointer">
            <input
              type="checkbox"
              checked={filters.includeVectors}
              onChange={(e) => onChangeFilters({ includeVectors: e.target.checked })}
            />
            <span>include_vectors=1</span>
          </label>
        </div>

        {error && (
          <div className="mb-3 rounded border border-[var(--stream-error)]/40 bg-[var(--stream-error)]/10 px-2.5 py-1.5 text-[11px] text-[var(--stream-error)]">
            {error}
          </div>
        )}

        {viewMode === 'dag' ? (
          dag.nodes.length === 0 ? (
            <EmptyState
              title="No retained microscope samples match current filters"
              detail="Start a V4 run with --microscope-interval-sec 1 (and --manifest) or clear filters above."
            />
          ) : (
            <>
              <div className="mb-2 flex flex-wrap items-center gap-2 text-[10px] text-[var(--text-muted)]">
                <span>Showing {dag.nodes.length} nodes / {dag.edges.length} edges</span>
                {dag.truncated && <Badge tone="recalled">capped at {MAX_DAG_NODES} nodes</Badge>}
                {dag.missingRefCount > 0 && <Badge tone="stale">{dag.missingRefCount} unretained parent refs</Badge>}
                <span className="ml-auto">Click a node to inspect provenance &amp; anchors</span>
              </div>
              <div className="h-[360px] w-full rounded border border-[var(--border)] bg-[var(--bg-canvas)] overflow-hidden">
                <ReactFlow
                  nodes={dag.nodes}
                  edges={dag.edges}
                  nodeTypes={NODE_TYPES}
                  fitView
                  minZoom={0.25}
                  maxZoom={1.8}
                  onNodeClick={(_, node) => {
                    const d = node.data as unknown as DagNodeData;
                    if (d.sample) {
                      setSelectedKey(sampleKey(d.sample));
                    }
                  }}
                >
                  <Background color="var(--grid-line)" gap={18} />
                  <Controls showInteractive={false} />
                </ReactFlow>
              </div>
            </>
          )
        ) : (
          <div>
            {!pca ? (
              <EmptyState
                title={filters.includeVectors ? 'Need ≥3 compatible primary_z vectors for 2D PCA' : 'Enable include_vectors=1 to load vectors'}
                detail="Legacy v1 microscope JSONL files omit primary_z arrays. V4 microscope v2 records include them on demand."
              />
            ) : (
              <div>
                <div className="mb-2 rounded border border-[var(--stream-recalled)]/40 bg-[var(--stream-recalled)]/10 px-2.5 py-1 text-[10px] text-[var(--stream-recalled)]">
                  {pca.note} (dim={pca.dim}
                  {pca.explainedVar
                    ? `, variance explained: PC1 ${(pca.explainedVar[0] * 100).toFixed(1)}%, PC2 ${(pca.explainedVar[1] * 100).toFixed(1)}%`
                    : ''}
                  )
                </div>
                <div className="h-[320px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 12, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid stroke="var(--grid-line)" strokeDasharray="3 3" />
                      <XAxis type="number" dataKey="x" name="PC1" stroke="var(--text-muted)" fontSize={10} />
                      <YAxis type="number" dataKey="y" name="PC2" stroke="var(--text-muted)" fontSize={10} />
                      <Tooltip
                        cursor={{ strokeDasharray: '3 3' }}
                        content={({ payload }) => {
                          const p = payload?.[0]?.payload;
                          if (!p) return null;
                          return (
                            <div className="rounded border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-[11px]">
                              <div className="font-mono font-semibold">{p.id}</div>
                              <div className="text-[10px] text-[var(--text-muted)]">{p.role}</div>
                              {p.label && <div className="text-[10px]">{p.label}</div>}
                            </div>
                          );
                        }}
                      />
                      <Scatter
                        data={pca.points}
                        fill="var(--stream-imagined)"
                        onClick={(pt) => {
                          if (pt?.id) handleSelectActId(String(pt.id));
                        }}
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        )}
      </Card>

      {/* Retained sample table */}
      <Card
        title={`Retained samples (${filtered.length} / ${samples.length})`}
        subtitle="Newest first · click any row to open full provenance drawer"
      >
        {filtered.length === 0 ? (
          <EmptyState title="No retained rows" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[11px] border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-1.5 pr-3">Time</th>
                  <th className="py-1.5 pr-3">ActId</th>
                  <th className="py-1.5 pr-3">TrajId</th>
                  <th className="py-1.5 pr-3">Role</th>
                  <th className="py-1.5 pr-3">Parents</th>
                  <th className="py-1.5 pr-3">Approx anchor (not truth)</th>
                  <th className="py-1.5">Status</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((s) => {
                  const k = sampleKey(s);
                  const active = selectedSample && sampleKey(selectedSample) === k;
                  const role = asStrId(s.sample?.role) || '—';
                  const parents = Array.isArray(s.sample?.parents) ? s.sample.parents : [];
                  return (
                    <tr
                      key={k}
                      onClick={() => setSelectedKey(k)}
                      className={`cursor-pointer border-b border-[var(--border)]/50 hover:bg-[var(--bg-hover)]/60 ${
                        active ? 'bg-[var(--accent)]/10' : ''
                      }`}
                    >
                      <td className="py-1.5 pr-3 font-mono whitespace-nowrap">
                        {fmtClockTime(s.wall_epoch_ms)}
                        <span className="ml-1 text-[10px] text-[var(--text-muted)]">
                          {fmtDurationMs(s.lifetime_ms)}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3 font-mono whitespace-nowrap">{asStrId(s.sample?.act_id) || '—'}</td>
                      <td className="py-1.5 pr-3 font-mono whitespace-nowrap">{asStrId(s.traj_id || s.sample?.traj_id) || '—'}</td>
                      <td className="py-1.5 pr-3">
                        <Badge tone={roleBadgeTone(role)}>{role}</Badge>
                      </td>
                      <td className="py-1.5 pr-3 font-mono text-[10px] text-[var(--text-muted)]">
                        {parents.length > 0 ? parents.slice(0, 3).map(asStrId).join(', ') : '—'}
                      </td>
                      <td className="py-1.5 pr-3 max-w-[260px] truncate">{topAnchorLabel(s) || '—'}</td>
                      <td className="py-1.5 text-[10px] text-[var(--text-muted)] whitespace-nowrap">
                        {asStrId(s.sample?.capture_status) || (s.sample?.schema ? `v${s.sample.schema}` : 'v1')}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <MicroscopeDrawer
        sample={selectedSample}
        onClose={() => setSelectedKey(null)}
        onSelectActId={handleSelectActId}
        onSelectTrajId={(tid) => onChangeFilters({ trajId: tid })}
        includeVectors={filters.includeVectors}
        onRequestVectors={() => onChangeFilters({ includeVectors: true })}
      />
    </div>
  );
}
