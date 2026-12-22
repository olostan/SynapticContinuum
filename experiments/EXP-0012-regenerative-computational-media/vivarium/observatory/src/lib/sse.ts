import type { HealthResponse, HostSnapshot, IndividualRecord, StreamConnectionState } from '../types';

export interface SSEHandlers {
  onState: (state: StreamConnectionState, detail?: string) => void;
  onSnapshot?: (data: {
    wall_utc: string;
    health?: HealthResponse;
    hosts?: HostSnapshot[];
    individuals?: IndividualRecord[];
  }) => void;
  onMetricsDelta?: (data: {
    wall_utc: string;
    hosts?: HostSnapshot[];
    individuals?: IndividualRecord[];
  }) => void;
  onHealth?: (data: HealthResponse) => void;
  onMicroscope?: (data: { wall_utc: string; count: number; samples: unknown[] }) => void;
  onOrganEvent?: (data: { wall_utc: string; count: number; events: unknown[] }) => void;
  onGap?: (data: { reason?: string; resync?: boolean; dropped?: number }) => void;
  onPollTick?: () => Promise<void>;
}

/**
 * Managed SSE client with:
 * - Last-Event-ID reconnect tracking
 * - gap event resync hook
 * - exponential backoff & fallback polling if SSE unavailable
 * - visibility-aware pause (never pauses the native process)
 */
export class ObservatoryStream {
  private es: EventSource | null = null;
  private lastEventId = '';
  private closed = false;
  private paused = false;
  private retryCount = 0;
  private retryTimer: number | null = null;
  private pollTimer: number | null = null;
  private pollInFlight = false;
  private seenKeys = new Set<string>();
  private hostFilter = '';
  private runFilter = '';
  private handlers: SSEHandlers;

  constructor(handlers: SSEHandlers) {
    this.handlers = handlers;
    document.addEventListener('visibilitychange', this.onVisibilityChange);
  }

  private onVisibilityChange = () => {
    if (this.closed || this.paused) return;
    if (document.hidden) {
      this.disconnect();
      this.handlers.onState('paused', 'tab hidden');
    } else {
      this.connect();
    }
  };

  setScope(host: string, runId: string) {
    if (this.hostFilter === host && this.runFilter === runId) return;
    this.hostFilter = host;
    this.runFilter = runId;
    this.lastEventId = '';
    this.seenKeys.clear();
    if (!this.paused && !this.closed && !document.hidden) {
      this.disconnect();
      this.connect();
    }
  }

  setPaused(paused: boolean) {
    this.paused = paused;
    if (paused) {
      this.disconnect();
      this.handlers.onState('paused', 'view paused');
    } else if (!this.closed && !document.hidden) {
      this.connect();
    }
  }

  start() {
    if (this.closed || this.paused) return;
    if (!document.hidden) {
      this.connect();
    }
  }

  stop() {
    this.closed = true;
    document.removeEventListener('visibilitychange', this.onVisibilityChange);
    this.disconnect();
  }

  private disconnect() {
    if (this.es) {
      this.es.close();
      this.es = null;
    }
    if (this.retryTimer !== null) {
      window.clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
    if (this.pollTimer !== null) {
      window.clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  }

  private recordKey(kind: string, id: string): boolean {
    if (!id) return true;
    const key = `${this.hostFilter}|${this.runFilter}|${kind}|${id}`;
    if (this.seenKeys.has(key)) return false;
    this.seenKeys.add(key);
    if (this.seenKeys.size > 500) {
      const first = this.seenKeys.values().next().value;
      if (first) this.seenKeys.delete(first);
    }
    return true;
  }

  private connect() {
    this.disconnect();
    if (this.closed || this.paused || document.hidden) return;

    if (typeof EventSource === 'undefined') {
      this.startFallbackPolling('EventSource unavailable');
      return;
    }

    const sp = new URLSearchParams();
    if (this.hostFilter) sp.set('host', this.hostFilter);
    if (this.runFilter) sp.set('run_id', this.runFilter);
    if (this.lastEventId) sp.set('last_event_id', this.lastEventId);
    const qs = sp.toString();
    const url = `/api/v1/events${qs ? `?${qs}` : ''}`;

    this.handlers.onState('connecting');
    const es = new EventSource(url);
    this.es = es;

    es.onopen = () => {
      this.retryCount = 0;
      this.handlers.onState('live');
    };

    const parseEvent = (e: MessageEvent, kind: string) => {
      if (e.lastEventId) {
        if (!this.recordKey(kind, e.lastEventId)) return;
        this.lastEventId = e.lastEventId;
      }
      try {
        return JSON.parse(e.data);
      } catch {
        return null;
      }
    };

    es.addEventListener('snapshot', (e) => {
      const data = parseEvent(e as MessageEvent, 'snapshot');
      if (data) this.handlers.onSnapshot?.(data);
    });
    es.addEventListener('metrics_delta', (e) => {
      const data = parseEvent(e as MessageEvent, 'metrics_delta');
      if (data) this.handlers.onMetricsDelta?.(data);
    });
    es.addEventListener('health', (e) => {
      const data = parseEvent(e as MessageEvent, 'health');
      if (data) this.handlers.onHealth?.(data);
    });
    es.addEventListener('microscope_sample', (e) => {
      const data = parseEvent(e as MessageEvent, 'microscope_sample');
      if (data) this.handlers.onMicroscope?.(data);
    });
    es.addEventListener('organ_event', (e) => {
      const data = parseEvent(e as MessageEvent, 'organ_event');
      if (data) this.handlers.onOrganEvent?.(data);
    });
    es.addEventListener('gap', (e) => {
      try {
        const data = JSON.parse((e as MessageEvent).data);
        this.handlers.onGap?.(data);
      } catch {
        this.handlers.onGap?.({ resync: true, reason: 'gap' });
      }
    });

    es.onerror = () => {
      if (this.closed || this.paused) return;
      es.close();
      this.es = null;
      this.retryCount++;
      if (this.retryCount >= 3) {
        this.startFallbackPolling('SSE reconnecting (polling fallback)');
      } else {
        this.handlers.onState('error', `retry ${this.retryCount}`);
      }
      const delayMs = Math.min(15000, 1000 * Math.pow(2, Math.min(4, this.retryCount - 1)));
      this.retryTimer = window.setTimeout(() => {
        if (!this.closed && !this.paused && !document.hidden) {
          this.connect();
        }
      }, delayMs);
    };
  }

  private startFallbackPolling(reason: string) {
    this.handlers.onState('polling', reason);
    if (this.pollTimer !== null || !this.handlers.onPollTick) return;
    const tick = async () => {
      if (this.closed || this.paused || document.hidden || this.pollInFlight) return;
      this.pollInFlight = true;
      try {
        await this.handlers.onPollTick?.();
      } finally {
        this.pollInFlight = false;
      }
    };
    void tick();
    this.pollTimer = window.setInterval(() => {
      void tick();
    }, 3000);
  }
}
