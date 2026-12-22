export function fmtBytes(bytes: number | null | undefined, digits = 1): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return '—';
  if (bytes === 0) return '0 B';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  const abs = Math.abs(bytes);
  const idx = Math.min(units.length - 1, Math.floor(Math.log(abs) / Math.log(1024)));
  const val = bytes / Math.pow(1024, idx);
  return `${val.toFixed(idx === 0 ? 0 : digits)} ${units[idx]}`;
}

export function fmtNumber(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  if (Math.abs(val) >= 1_000_000) return `${(val / 1_000_000).toFixed(2)}M`;
  if (Math.abs(val) >= 10_000) return `${(val / 1_000).toFixed(1)}k`;
  if (Number.isInteger(val)) return String(val);
  return val.toFixed(digits);
}

export function fmtInt(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return Math.round(val).toLocaleString();
}

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return `${val.toFixed(digits)}%`;
}

export function fmtDurationMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return '—';
  if (ms < 0) return '—';
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const remS = Math.floor(s % 60);
  if (m < 60) return `${m}m ${remS}s`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return `${h}h ${remM}m`;
}

export function fmtAgeMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms) || ms < 0) return '—';
  if (ms < 1500) return `${Math.round(ms)}ms`;
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(0)}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m`;
  return `${(m / 60).toFixed(1)}h`;
}

export function fmtClockTime(epochMs: number | null | undefined): string {
  if (epochMs === null || epochMs === undefined || !Number.isFinite(epochMs) || epochMs <= 0) return '—';
  const d = new Date(epochMs);
  return d.toISOString().slice(11, 19);
}

export function fmtISOShort(isoOrMs: string | number | null | undefined): string {
  if (isoOrMs === null || isoOrMs === undefined || isoOrMs === '') return '—';
  const d = typeof isoOrMs === 'number' ? new Date(isoOrMs) : new Date(isoOrMs);
  if (Number.isNaN(d.getTime())) return String(isoOrMs);
  return d.toISOString().replace('T', ' ').slice(0, 19) + 'Z';
}

export function asStrId(v: unknown): string {
  if (v === null || v === undefined) return '';
  return String(v);
}

export function asFiniteNum(v: unknown): number | null {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

export function roleBadgeTone(role?: string): 'observed' | 'imagined' | 'recalled' | 'organ' | 'error' | 'neutral' {
  const r = (role ?? '').toUpperCase();
  if (r.includes('OBSERVED') || r.includes('GROUNDED') || r.includes('SENSORY')) return 'observed';
  if (r.includes('IMAGINED') || r.includes('COUNTERFACTUAL')) return 'imagined';
  if (r.includes('RECALLED') || r.includes('REVIVED')) return 'recalled';
  if (r.includes('QUERY_RESULT') || r.includes('ORGAN')) return 'organ';
  if (r.includes('CONTRADICT') || r.includes('FAULT') || r.includes('ERROR')) return 'error';
  return 'neutral';
}
