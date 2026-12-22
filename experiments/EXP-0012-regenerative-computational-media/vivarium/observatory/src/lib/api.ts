import type {
  HealthResponse,
  HistoryResponse,
  HostSnapshot,
  IndividualDetailRecord,
  IndividualRecord,
  MetricCatalogEntry,
  MicroscopeResponse,
  OrganEventsResponse,
} from '../types';

export class APIError extends Error {
  status: number;
  code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function getJSON<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
    cache: 'no-store',
  });
  const text = await res.text();
  if (!res.ok) {
    let code = `http_${res.status}`;
    let msg = res.statusText || `HTTP ${res.status}`;
    try {
      const parsed = JSON.parse(text);
      if (parsed?.error) {
        code = parsed.error.code || code;
        msg = parsed.error.message || msg;
      }
    } catch {
      // ignore non-JSON error
    }
    throw new APIError(res.status, code, msg);
  }
  return JSON.parse(text) as T;
}

function buildQS(params: Record<string, string | number | boolean | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === '') continue;
    sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : '';
}

export const api = {
  health: (signal?: AbortSignal) => getJSON<HealthResponse>('/api/v1/health', signal),

  hosts: (signal?: AbortSignal) =>
    getJSON<{ wall_utc: string; count: number; hosts: HostSnapshot[] }>('/api/v1/hosts', signal),

  individuals: (opts: { state?: string; host?: string; backend?: string } = {}, signal?: AbortSignal) =>
    getJSON<{ wall_utc: string; count: number; individuals: IndividualRecord[] }>(
      '/api/v1/individuals' + buildQS({ state: opts.state || 'all', host: opts.host, backend: opts.backend }),
      signal
    ),

  individualDetail: (id: string, host?: string, signal?: AbortSignal) =>
    getJSON<IndividualDetailRecord>(
      `/api/v1/individuals/${encodeURIComponent(id)}` + buildQS({ host }),
      signal
    ),

  catalog: (signal?: AbortSignal) =>
    getJSON<{ count: number; metrics: MetricCatalogEntry[] }>('/api/v1/metrics/catalog', signal),

  history: (
    opts: {
      host?: string;
      run?: string;
      device?: string;
      metric?: string;
      lastSec?: number;
      from?: number;
      to?: number;
      bucketSec?: number;
      limit?: number;
    },
    signal?: AbortSignal
  ) =>
    getJSON<HistoryResponse>(
      '/api/v1/telemetry/history' +
        buildQS({
          host: opts.host,
          run: opts.run,
          device: opts.device,
          metric: opts.metric,
          last_sec: opts.from ? undefined : opts.lastSec,
          from: opts.from,
          to: opts.to,
          bucket_sec: opts.bucketSec,
          limit: opts.limit ?? 600,
        }),
      signal
    ),

  microscope: (
    opts: {
      host?: string;
      runId?: string;
      trajId?: string;
      actId?: string;
      from?: number;
      to?: number;
      lifetimeFromMs?: number;
      lifetimeToMs?: number;
      includeVectors?: boolean;
      limit?: number;
    },
    signal?: AbortSignal
  ) =>
    getJSON<MicroscopeResponse>(
      '/api/v1/microscope' +
        buildQS({
          host: opts.host,
          run_id: opts.runId,
          traj_id: opts.trajId,
          act_id: opts.actId,
          from: opts.from,
          to: opts.to,
          lifetime_from_ms: opts.lifetimeFromMs,
          lifetime_to_ms: opts.lifetimeToMs,
          include_vectors: opts.includeVectors ? '1' : undefined,
          limit: opts.limit ?? 120,
        }),
      signal
    ),

  organEvents: (
    opts: {
      host?: string;
      runId?: string;
      intentId?: string;
      phase?: string;
      status?: string;
      from?: number;
      to?: number;
      includeDiagnostic?: boolean;
      limit?: number;
    },
    signal?: AbortSignal
  ) =>
    getJSON<OrganEventsResponse>(
      '/api/v1/organ/events' +
        buildQS({
          host: opts.host,
          run_id: opts.runId,
          intent_id: opts.intentId,
          phase: opts.phase,
          status: opts.status,
          from: opts.from,
          to: opts.to,
          include_diagnostic: opts.includeDiagnostic ? '1' : undefined,
          limit: opts.limit ?? 100,
        }),
      signal
    ),
};
