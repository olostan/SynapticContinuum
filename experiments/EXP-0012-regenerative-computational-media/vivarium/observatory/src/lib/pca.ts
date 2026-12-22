export interface PCAPoint {
  id: string;
  label: string;
  role: string;
  x: number;
  y: number;
}

export interface PCAResult {
  points: PCAPoint[];
  dim: number;
  explainedVar: [number, number] | null;
  note: string;
}

/**
 * Lightweight 2D PCA projection for sampled high-D vectors using centered covariance
 * power iteration (no external ML libs). Never claims visual distance == high-D semantic distance.
 */
export function computePCA2D(
  items: Array<{ id: string; label: string; role: string; vec: number[] }>
): PCAResult | null {
  const valid = items.filter(
    (it) => Array.isArray(it.vec) && it.vec.length >= 2 && it.vec.every((v) => typeof v === 'number' && Number.isFinite(v))
  );
  if (valid.length < 3) return null;
  const dim = valid[0].vec.length;
  const compatible = valid.filter((it) => it.vec.length === dim);
  if (compatible.length < 3) return null;

  const n = compatible.length;
  const mean = new Float64Array(dim);
  for (const it of compatible) {
    for (let j = 0; j < dim; j++) mean[j] += it.vec[j];
  }
  for (let j = 0; j < dim; j++) mean[j] /= n;

  const centered: Float64Array[] = compatible.map((it) => {
    const row = new Float64Array(dim);
    for (let j = 0; j < dim; j++) row[j] = it.vec[j] - mean[j];
    return row;
  });

  // Total variance for explained-variance ratio.
  let totalVar = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < dim; j++) totalVar += centered[i][j] * centered[i][j];
  }
  totalVar /= Math.max(1, n - 1);
  if (totalVar <= 1e-12) return null;

  const powerIter = (deflate?: Float64Array): { vec: Float64Array; eig: number } => {
    let v = new Float64Array(dim);
    for (let j = 0; j < dim; j++) v[j] = Math.sin((j + 1) * 1.6180339) + 0.1;
    normalize(v);

    const w = new Float64Array(dim);
    const proj = new Float64Array(n);
    for (let iter = 0; iter < 40; iter++) {
      // w = (X^T X / (n-1)) v
      for (let i = 0; i < n; i++) {
        let dot = 0;
        const r = centered[i];
        for (let j = 0; j < dim; j++) dot += r[j] * v[j];
        proj[i] = dot;
      }
      w.fill(0);
      for (let i = 0; i < n; i++) {
        const r = centered[i];
        const p = proj[i];
        for (let j = 0; j < dim; j++) w[j] += r[j] * p;
      }
      const scale = 1 / Math.max(1, n - 1);
      for (let j = 0; j < dim; j++) w[j] *= scale;

      if (deflate) {
        let dDot = 0;
        for (let j = 0; j < dim; j++) dDot += w[j] * deflate[j];
        for (let j = 0; j < dim; j++) w[j] -= dDot * deflate[j];
      }

      const norm = normalize(w);
      if (norm <= 1e-12) break;
      v = new Float64Array(w);
    }

    // Rayleigh quotient eigenvalue estimate.
    let eig = 0;
    for (let i = 0; i < n; i++) {
      let dot = 0;
      const r = centered[i];
      for (let j = 0; j < dim; j++) dot += r[j] * v[j];
      eig += dot * dot;
    }
    eig /= Math.max(1, n - 1);
    return { vec: v, eig };
  };

  const pc1 = powerIter();
  const pc2 = powerIter(pc1.vec);

  const points: PCAPoint[] = compatible.map((it, i) => {
    let x = 0;
    let y = 0;
    const r = centered[i];
    for (let j = 0; j < dim; j++) {
      x += r[j] * pc1.vec[j];
      y += r[j] * pc2.vec[j];
    }
    return { id: it.id, label: it.label, role: it.role, x, y };
  });

  return {
    points,
    dim,
    explainedVar: [
      Math.min(1, pc1.eig / totalVar),
      Math.min(1, pc2.eig / totalVar),
    ],
    note: '2D PCA projection of sampled compatible vectors — visual proximity does NOT equal high-D semantic distance.',
  };
}

function normalize(v: Float64Array): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const n = Math.sqrt(s);
  if (n > 1e-12) {
    for (let i = 0; i < v.length; i++) v[i] /= n;
  }
  return n;
}
