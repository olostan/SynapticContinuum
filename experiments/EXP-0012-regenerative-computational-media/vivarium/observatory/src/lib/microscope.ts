import type { Edge, Node } from '@xyflow/react';
import type { MicroscopeSample } from '../types';
import { asStrId, roleBadgeTone } from './format';

export const MAX_DAG_NODES = 100;

export interface DagNodeData extends Record<string, unknown> {
  label: string;
  actId: string;
  trajId: string;
  role: string;
  tone: 'observed' | 'imagined' | 'recalled' | 'organ' | 'error' | 'neutral';
  topAnchor: string;
  missing: boolean;
  sample?: MicroscopeSample;
  selected?: boolean;
}

export interface MicroscopeGraph {
  nodes: Node<DagNodeData>[];
  edges: Edge[];
  truncated: boolean;
  missingRefCount: number;
  totalSamples: number;
}

/**
 * Returns a stable unique key for a microscope sample.
 */
export function sampleKey(s: MicroscopeSample): string {
  const sid = asStrId(s.sample?.sample_id);
  const act = asStrId(s.sample?.act_id);
  if (sid) return `${s.host}|${s.run_id}|${sid}`;
  if (act) return `${s.host}|${s.run_id}|act:${act}`;
  return `${s.host}|${s.run_id}|t:${s.wall_epoch_ms ?? 0}|tr:${s.traj_id ?? ''}`;
}

/**
 * Extracts best available human-readable approximate anchor label.
 */
export function topAnchorLabel(s: MicroscopeSample): string {
  const interp = s.interpretation ?? s.sample?.interpretation;
  if (interp && typeof interp === 'object') {
    const summary = (interp as Record<string, unknown>).summary ?? (interp as Record<string, unknown>).label;
    if (typeof summary === 'string' && summary.trim() !== '') {
      return summary.trim();
    }
  }
  const hits = s.sample?.top3_anchors;
  if (Array.isArray(hits) && hits.length > 0) {
    const h = hits[0];
    return asStrId(h.label ?? h.text ?? h.anchor_id ?? (h.idx !== undefined ? `anchor_${h.idx}` : ''));
  }
  return '';
}

/**
 * Builds a bounded React Flow DAG (<= maxNodes) purely from retained microscope samples.
 * - Solid edges: recorded parents[] or retained history[] predecessor links
 * - Dashed edges: explicit uncertain/alternative/missing-reference associations
 * Never fabricates causality across missing references.
 */
export function buildBoundedMicroscopeDAG(
  samples: MicroscopeSample[],
  selectedActId?: string,
  maxNodes = MAX_DAG_NODES
): MicroscopeGraph {
  const cappedSamples = samples.slice(0, maxNodes);
  const byAct = new Map<string, MicroscopeSample>();
  const nodeMap = new Map<string, Node<DagNodeData>>();
  const edgeKeys = new Set<string>();
  const edges: Edge[] = [];
  let missingRefCount = 0;

  for (const s of cappedSamples) {
    const act = asStrId(s.sample?.act_id) || asStrId(s.sample?.sample_id) || sampleKey(s);
    if (!byAct.has(act)) {
      byAct.set(act, s);
    }
  }

  // Group columns chronologically by lifetime_ms / wall_epoch_ms for calm layered layout.
  const ordered = Array.from(byAct.entries()).sort((a, b) => {
    const ta = a[1].lifetime_ms ?? a[1].wall_epoch_ms ?? 0;
    const tb = b[1].lifetime_ms ?? b[1].wall_epoch_ms ?? 0;
    return ta - tb;
  });

  // Track row lanes by trajectory ID to minimize crossing edges.
  const trajLane = new Map<string, number>();
  let nextLane = 0;
  const colCounts = new Map<number, number>();

  ordered.forEach(([act, s], idx) => {
    const tid = asStrId(s.traj_id || s.sample?.traj_id || 'none');
    if (!trajLane.has(tid)) {
      trajLane.set(tid, nextLane++);
    }
    const lane = trajLane.get(tid) ?? 0;
    const col = Math.floor(idx / Math.max(1, Math.min(8, Math.ceil(ordered.length / 6))));
    const stackOffset = colCounts.get(col) ?? 0;
    colCounts.set(col, stackOffset + 1);

    const role = asStrId(s.sample?.role) || 'UNKNOWN';
    const anchor = topAnchorLabel(s);
    nodeMap.set(act, {
      id: act,
      type: 'microscopeNode',
      position: {
        x: col * 220,
        y: lane * 104 + (stackOffset % 3) * 18,
      },
      data: {
        label: act,
        actId: act,
        trajId: tid,
        role,
        tone: roleBadgeTone(role),
        topAnchor: anchor,
        missing: false,
        sample: s,
        selected: selectedActId === act,
      },
    });
  });

  const addEdge = (src: string, dst: string, uncertain: boolean, label?: string) => {
    if (!src || !dst || src === dst) return;
    const ek = `${src}->${dst}:${uncertain ? 'u' : 's'}`;
    if (edgeKeys.has(ek)) return;
    edgeKeys.add(ek);
    edges.push({
      id: ek,
      source: src,
      target: dst,
      type: 'smoothstep',
      animated: false,
      label,
      style: uncertain
        ? { stroke: 'var(--stream-stale)', strokeWidth: 1.3, strokeDasharray: '4 4' }
        : { stroke: 'var(--border-strong)', strokeWidth: 1.8 },
    });
  };

  for (const [act, s] of ordered) {
    const parents = Array.isArray(s.sample?.parents) ? s.sample.parents : [];
    for (const pRaw of parents) {
      const pid = asStrId(pRaw);
      if (!pid || pid === '0:0') continue;
      if (nodeMap.has(pid)) {
        addEdge(pid, act, false);
      } else if (nodeMap.size < maxNodes) {
        // Show explicit missing-reference placeholder rather than pretending no parent or fake edge.
        missingRefCount++;
        const ghostId = `missing:${pid}`;
        if (!nodeMap.has(ghostId)) {
          const dstNode = nodeMap.get(act);
          nodeMap.set(ghostId, {
            id: ghostId,
            type: 'microscopeNode',
            position: {
              x: (dstNode?.position.x ?? 0) - 180,
              y: (dstNode?.position.y ?? 0) + 24 * (missingRefCount % 3),
            },
            data: {
              label: pid,
              actId: pid,
              trajId: 'unretained',
              role: 'MISSING_REF',
              tone: 'neutral',
              topAnchor: 'not in retained window',
              missing: true,
              selected: false,
            },
          });
        }
        addEdge(ghostId, act, true);
      } else {
        missingRefCount++;
      }
    }

    // Explicit retained trajectory history predecessor edges (solid if present in window).
    const hist = Array.isArray(s.sample?.history) ? s.sample.history : [];
    for (let i = 1; i < hist.length; i++) {
      const prevId = asStrId(hist[i - 1]?.act_id);
      const curId = asStrId(hist[i]?.act_id);
      if (prevId && curId && nodeMap.has(prevId) && nodeMap.has(curId)) {
        addEdge(prevId, curId, false);
      }
    }

    // Explicit alternatives (dashed, marked as candidate/uncertain).
    const alts = Array.isArray(s.sample?.alternatives) ? s.sample.alternatives : [];
    for (const alt of alts) {
      const aid = asStrId(alt?.act_id);
      if (aid && nodeMap.has(aid)) {
        addEdge(act, aid, true, 'alt');
      }
    }
  }

  return {
    nodes: Array.from(nodeMap.values()),
    edges,
    truncated: samples.length > maxNodes,
    missingRefCount,
    totalSamples: samples.length,
  };
}
