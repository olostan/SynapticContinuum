import { describe, expect, it } from 'vitest';
import { buildBoundedMicroscopeDAG, MAX_DAG_NODES } from '../lib/microscope';
import { computePCA2D } from '../lib/pca';
import type { MicroscopeSample } from '../types';

function makeMicro(actId: string, trajId: string, parents: string[] = [], role = 'IMAGINED'): MicroscopeSample {
  return {
    run_id: 'r1',
    host: 'x299',
    wall_epoch_ms: 1000,
    lifetime_ms: 100,
    traj_id: trajId,
    sample: {
      act_id: actId,
      traj_id: trajId,
      role,
      parents,
      top3_anchors: [{ idx: 1, cos: 0.9, label: 'anchor_1' }],
    },
  };
}

describe('microscope DAG & PCA', () => {
  it('draws solid edges for retained parents and dashed placeholders for missing refs', () => {
    const samples = [
      makeMicro('1:1', '1:10', [], 'OBSERVED_REPORT'),
      makeMicro('1:2', '1:10', ['1:1', '1:999'], 'IMAGINED'),
    ];
    const g = buildBoundedMicroscopeDAG(samples);
    expect(g.missingRefCount).toBe(1);
    const retainedEdge = g.edges.find((e) => e.source === '1:1' && e.target === '1:2');
    expect(retainedEdge).toBeDefined();
    expect(retainedEdge?.style?.strokeDasharray).toBeUndefined();
    const missingEdge = g.edges.find((e) => e.source === 'missing:1:999' && e.target === '1:2');
    expect(missingEdge).toBeDefined();
    expect(missingEdge?.style?.strokeDasharray).toBe('4 4');
  });

  it('bounds DAG node count at MAX_DAG_NODES', () => {
    const samples = Array.from({ length: 150 }, (_, i) => makeMicro(`1:${i}`, `1:${i % 4}`));
    const g = buildBoundedMicroscopeDAG(samples);
    expect(g.nodes.length).toBeLessThanOrEqual(MAX_DAG_NODES);
    expect(g.truncated).toBe(true);
  });

  it('computes 2D PCA projection on compatible vectors', () => {
    const res = computePCA2D([
      { id: 'a', label: 'a', role: 'IMAGINED', vec: [1, 0, 0, 0] },
      { id: 'b', label: 'b', role: 'IMAGINED', vec: [0.9, 0.2, 0, 0] },
      { id: 'c', label: 'c', role: 'OBSERVED_REPORT', vec: [-1, 0.1, 0, 0] },
      { id: 'd', label: 'd', role: 'RECALLED', vec: [0, 1, 0, 0] },
    ]);
    expect(res).not.toBeNull();
    expect(res?.dim).toBe(4);
    expect(res?.points.length).toBe(4);
    expect(res?.note).toContain('NOT equal');
  });
});
