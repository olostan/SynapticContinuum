import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Cpu,
  GitBranch,
  Microscope,
  Moon,
  Pause,
  Play,
  Radio,
  Server,
  Sliders,
  Sun,
} from 'lucide-react';
import type {
  HealthResponse,
  HostSnapshot,
  IndividualRecord,
  MetricCatalogEntry,
  MetricSample,
  MicroscopeSample,
  OrganEventRecord,
  OrganEventsCoverage,
  StreamConnectionState,
  TabId,
  TimeWindowKey,
} from './types';
import { api } from './lib/api';
import { ObservatoryStream } from './lib/sse';
import { TIME_WINDOWS } from './lib/metrics';
import { Badge } from './components/ui';
import { OverviewTab } from './components/OverviewTab';
import { TimelineTab } from './components/TimelineTab';
import { LawsModTab } from './components/LawsModTab';
import { MicroscopeTab } from './components/MicroscopeTab';
import { OrganTab } from './components/OrganTab';
import { FleetHealthTab } from './components/FleetHealthTab';

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'overview', label: 'Overview', icon: Activity },
  { id: 'timeline', label: 'Timeline', icon: Cpu },
  { id: 'laws', label: 'Laws & M6', icon: Sliders },
  { id: 'microscope', label: 'Microscope', icon: Microscope },
  { id: 'organ', label: 'Organ', icon: GitBranch },
  { id: 'fleet', label: 'Fleet Health', icon: Server },
];

function readInitialURLParams() {
  const sp = new URLSearchParams(window.location.search);
  const rawTab = sp.get('tab') as TabId | null;
  const tab: TabId =
    rawTab && NAV_ITEMS.some((n) => n.id === rawTab) ? rawTab : 'overview';
  const rawWin = sp.get('window') as TimeWindowKey | null;
  const win: TimeWindowKey =
    rawWin && rawWin in TIME_WINDOWS ? rawWin : '10m';
  return {
    tab,
    host: sp.get('host') || '',
    run: sp.get('run') || '',
    win,
    traj: sp.get('traj') || '',
    act: sp.get('act') || '',
    intent: sp.get('intent') || '',
  };
}

export function App() {
  const init = useMemo(() => readInitialURLParams(), []);

  const [dark, setDark] = useState(() => {
    const saved = window.localStorage.getItem('vivarium_theme');
    return saved ? saved === 'dark' : true;
  });
  const [tab, setTab] = useState<TabId>(init.tab);
  const [selectedHost, setSelectedHost] = useState(init.host);
  const [selectedRun, setSelectedRun] = useState(init.run);
  const [windowKey, setWindowKey] = useState<TimeWindowKey>(init.win);
  const [paused, setPaused] = useState(false);

  const [streamState, setStreamState] = useState<StreamConnectionState>('connecting');
  const [streamDetail, setStreamDetail] = useState('');
  const [globalError, setGlobalError] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [hosts, setHosts] = useState<HostSnapshot[]>([]);
  const [individuals, setIndividuals] = useState<IndividualRecord[]>([]);
  const [catalog, setCatalog] = useState<MetricCatalogEntry[]>([]);

  const [rawHistory, setRawHistory] = useState<MetricSample[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const [microSamples, setMicroSamples] = useState<MicroscopeSample[]>([]);
  const [microLoading, setMicroLoading] = useState(false);
  const [microError, setMicroError] = useState<string | null>(null);
  const [microFilters, setMicroFilters] = useState({
    trajId: init.traj,
    actId: init.act,
    role: 'ALL',
    search: '',
    includeVectors: false,
  });

  const [organEvents, setOrganEvents] = useState<OrganEventRecord[]>([]);
  const [organCoverage, setOrganCoverage] = useState<OrganEventsCoverage | null>(null);
  const [organLoading, setOrganLoading] = useState(false);
  const [organError, setOrganError] = useState<string | null>(null);
  const [organFilters, setOrganFilters] = useState({
    intentId: init.intent,
    phase: '',
    status: '',
    includeDiagnostic: false,
  });

  const streamRef = useRef<ObservatoryStream | null>(null);

  // Sync theme class on document root.
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    window.localStorage.setItem('vivarium_theme', dark ? 'dark' : 'light');
  }, [dark]);

  // Sync scoped URL query params for shareable deep links.
  useEffect(() => {
    const sp = new URLSearchParams();
    if (tab !== 'overview') sp.set('tab', tab);
    if (selectedHost) sp.set('host', selectedHost);
    if (selectedRun) sp.set('run', selectedRun);
    if (windowKey !== '10m') sp.set('window', windowKey);
    if (microFilters.trajId) sp.set('traj', microFilters.trajId);
    if (microFilters.actId) sp.set('act', microFilters.actId);
    if (organFilters.intentId) sp.set('intent', organFilters.intentId);
    const qs = sp.toString();
    const target = `${window.location.pathname}${qs ? `?${qs}` : ''}`;
    if (target !== `${window.location.pathname}${window.location.search}`) {
      window.history.replaceState(null, '', target);
    }
  }, [tab, selectedHost, selectedRun, windowKey, microFilters.trajId, microFilters.actId, organFilters.intentId]);

  // Auto-select first individual if none chosen once data arrives.
  useEffect(() => {
    if (!selectedRun && individuals.length > 0) {
      const running = individuals.find((i) => i.state === 'running');
      const pick = running ?? individuals[0];
      setSelectedRun(pick.individual_id);
      if (!selectedHost) setSelectedHost(pick.host);
    }
  }, [individuals, selectedRun, selectedHost]);

  const activeIndividual = useMemo(() => {
    if (!selectedRun) return undefined;
    return (
      individuals.find((i) => i.individual_id === selectedRun && (!selectedHost || i.host === selectedHost)) ??
      individuals.find((i) => i.individual_id === selectedRun)
    );
  }, [individuals, selectedRun, selectedHost]);

  const activeHost = useMemo(() => {
    const hId = selectedHost || activeIndividual?.host;
    return hosts.find((h) => h.host_id === hId) ?? hosts[0];
  }, [hosts, selectedHost, activeIndividual]);

  const fetchBaseState = useCallback(async (signal?: AbortSignal) => {
    try {
      const [hRes, hostsRes, indRes, catRes] = await Promise.all([
        api.health(signal),
        api.hosts(signal),
        api.individuals({ state: 'all' }, signal),
        catalog.length === 0 ? api.catalog(signal) : Promise.resolve(null),
      ]);
      setHealth(hRes);
      setHosts(hostsRes.hosts ?? []);
      setIndividuals(indRes.individuals ?? []);
      if (catRes) setCatalog(catRes.metrics ?? []);
      setGlobalError(null);
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setGlobalError((err as Error).message || 'Failed to reach Vivarium API');
      }
    }
  }, [catalog.length]);

  const fetchHistory = useCallback(
    async (signal?: AbortSignal) => {
      if (!selectedRun) {
        setRawHistory([]);
        return;
      }
      setLoadingHistory(true);
      try {
        const win = TIME_WINDOWS[windowKey];
        const res = await api.history(
          {
            host: selectedHost || undefined,
            run: selectedRun,
            lastSec: win.seconds,
            limit: 600,
          },
          signal
        );
        setRawHistory(res.samples ?? []);
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          setGlobalError((err as Error).message);
        }
      } finally {
        setLoadingHistory(false);
      }
    },
    [selectedHost, selectedRun, windowKey]
  );

  const fetchMicroscope = useCallback(
    async (signal?: AbortSignal) => {
      setMicroLoading(true);
      setMicroError(null);
      try {
        const res = await api.microscope(
          {
            host: selectedHost || undefined,
            runId: selectedRun || undefined,
            trajId: microFilters.trajId || undefined,
            actId: microFilters.actId || undefined,
            includeVectors: microFilters.includeVectors,
            limit: 120,
          },
          signal
        );
        setMicroSamples(res.samples ?? []);
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          setMicroError((err as Error).message || 'Microscope query failed');
        }
      } finally {
        setMicroLoading(false);
      }
    },
    [selectedHost, selectedRun, microFilters.trajId, microFilters.actId, microFilters.includeVectors]
  );

  const fetchOrganEvents = useCallback(
    async (signal?: AbortSignal) => {
      setOrganLoading(true);
      setOrganError(null);
      try {
        const res = await api.organEvents(
          {
            host: selectedHost || undefined,
            runId: selectedRun || undefined,
            intentId: organFilters.intentId || undefined,
            phase: organFilters.phase || undefined,
            status: organFilters.status || undefined,
            includeDiagnostic: organFilters.includeDiagnostic,
            limit: 100,
          },
          signal
        );
        setOrganEvents(res.events ?? []);
        setOrganCoverage(res.coverage ?? null);
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          setOrganError((err as Error).message || 'Organ events query failed');
        }
      } finally {
        setOrganLoading(false);
      }
    },
    [selectedHost, selectedRun, organFilters.intentId, organFilters.phase, organFilters.status, organFilters.includeDiagnostic]
  );

  // Initial REST load.
  useEffect(() => {
    const ac = new AbortController();
    void fetchBaseState(ac.signal);
    return () => ac.abort();
  }, [fetchBaseState]);

  // Load history when selection or window changes (+ periodic refresh when live).
  useEffect(() => {
    const ac = new AbortController();
    void fetchHistory(ac.signal);
    if (paused) return () => ac.abort();
    const timer = window.setInterval(() => {
      if (!document.hidden) void fetchHistory();
    }, 15000);
    return () => {
      ac.abort();
      window.clearInterval(timer);
    };
  }, [fetchHistory, paused]);

  // Lazy-load microscope samples when Microscope/Laws tab active or filters change.
  useEffect(() => {
    if (tab !== 'microscope' && tab !== 'laws') return;
    const ac = new AbortController();
    void fetchMicroscope(ac.signal);
    return () => ac.abort();
  }, [tab, fetchMicroscope]);

  // Lazy-load organ events when Organ/Timeline tab active or filters change.
  useEffect(() => {
    if (tab !== 'organ' && tab !== 'timeline') return;
    const ac = new AbortController();
    void fetchOrganEvents(ac.signal);
    return () => ac.abort();
  }, [tab, fetchOrganEvents]);

  // Single managed SSE connection for the app view.
  useEffect(() => {
    const stream = new ObservatoryStream({
      onState: (s, detail) => {
        setStreamState(s);
        setStreamDetail(detail || '');
      },
      onSnapshot: (data) => {
        if (data.health) setHealth(data.health);
        if (data.hosts) setHosts(data.hosts);
        if (data.individuals) setIndividuals(data.individuals);
        setGlobalError(null);
      },
      onMetricsDelta: (data) => {
        if (data.hosts) setHosts(data.hosts);
        if (data.individuals) setIndividuals(data.individuals);
      },
      onHealth: (data) => setHealth(data),
      onMicroscope: () => {
        if (tab === 'microscope' || tab === 'laws') void fetchMicroscope();
      },
      onOrganEvent: () => {
        if (tab === 'organ' || tab === 'timeline') void fetchOrganEvents();
      },
      onGap: () => {
        void fetchBaseState();
        void fetchHistory();
      },
      onPollTick: async () => {
        await fetchBaseState();
      },
    });
    streamRef.current = stream;
    stream.setScope(selectedHost, selectedRun);
    stream.setPaused(paused);
    stream.start();
    return () => {
      stream.stop();
      streamRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    streamRef.current?.setScope(selectedHost, selectedRun);
  }, [selectedHost, selectedRun]);

  useEffect(() => {
    streamRef.current?.setPaused(paused);
  }, [paused]);

  const hostOptions = useMemo(() => {
    const set = new Set<string>();
    for (const h of hosts) set.add(h.host_id);
    for (const i of individuals) set.add(i.host);
    return Array.from(set).sort();
  }, [hosts, individuals]);

  const jumpToActInMicroscope = (actId: string) => {
    setMicroFilters((prev) => ({ ...prev, actId }));
    setTab('microscope');
  };

  const streamTone =
    streamState === 'live'
      ? 'ok'
      : streamState === 'polling' || streamState === 'paused'
        ? 'recalled'
        : streamState === 'error'
          ? 'error'
          : 'neutral';

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Sticky compact top bar */}
      <header className="sticky top-0 z-30 border-b border-[var(--border)] bg-[var(--bg-panel)]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-2 px-3 py-2 sm:px-4">
          <div className="flex items-center gap-2 mr-1">
            <Radio className="h-4 w-4 text-[var(--accent)] shrink-0" />
            <span className="text-[13px] font-semibold tracking-tight whitespace-nowrap">
              Vivarium <span className="text-[var(--text-muted)] font-normal">V4</span>
            </span>
            <Badge tone="neutral">GET/HEAD</Badge>
            <Badge tone={streamTone} title={streamDetail || streamState}>
              {streamState}
            </Badge>
          </div>

          {/* Host & Individual selectors */}
          <div className="flex flex-wrap items-center gap-1.5 ml-auto">
            <select
              aria-label="Select host"
              value={selectedHost}
              onChange={(e) => setSelectedHost(e.target.value)}
              className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] outline-none focus:border-[var(--accent)] max-w-[130px]"
            >
              <option value="">All hosts</option>
              {hostOptions.map((h) => (
                <option key={h} value={h}>{h}</option>
              ))}
            </select>

            <select
              aria-label="Select individual"
              value={selectedRun}
              onChange={(e) => {
                const id = e.target.value;
                setSelectedRun(id);
                const found = individuals.find((i) => i.individual_id === id);
                if (found) setSelectedHost(found.host);
              }}
              className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 font-mono text-[11px] outline-none focus:border-[var(--accent)] max-w-[190px]"
            >
              <option value="">Select individual…</option>
              {individuals
                .filter((i) => !selectedHost || i.host === selectedHost)
                .map((i) => (
                  <option key={`${i.host}|${i.individual_id}`} value={i.individual_id}>
                    {i.individual_id} ({i.effective_state})
                  </option>
                ))}
            </select>

            <button
              type="button"
              onClick={() => setPaused((p) => !p)}
              title={paused ? 'Resume live view' : 'Pause live view (native process unaffected)'}
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] hover:bg-[var(--bg-hover)]"
            >
              {paused ? <Play className="h-3 w-3" /> : <Pause className="h-3 w-3" />}
              <span className="hidden sm:inline">{paused ? 'Resume' : 'Pause'}</span>
            </button>

            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              aria-label="Toggle dark or light theme"
              className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] p-1 hover:bg-[var(--bg-hover)]"
            >
              {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>

        {/* Navigation tabs */}
        <nav
          aria-label="Observatory sections"
          className="mx-auto flex max-w-[1600px] overflow-x-auto border-t border-[var(--border)]/60 px-2 sm:px-4"
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3 py-2 text-[11px] font-medium transition-colors ${
                  active
                    ? 'border-[var(--accent)] text-[var(--accent)]'
                    : 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main content */}
      <main className="mx-auto w-full max-w-[1600px] flex-1 p-3 sm:p-4">
        {globalError && (
          <div className="mb-3 rounded border border-[var(--stream-error)]/40 bg-[var(--stream-error)]/10 px-3 py-2 text-[11px] text-[var(--stream-error)]">
            API status: {globalError}
          </div>
        )}

        {tab === 'overview' && (
          <OverviewTab
            host={activeHost}
            individual={activeIndividual}
            rawHistory={rawHistory}
            windowKey={windowKey}
            loadingHistory={loadingHistory}
            onJumpToMicroscope={() => setTab('microscope')}
            onJumpToOrgan={() => setTab('organ')}
          />
        )}

        {tab === 'timeline' && (
          <TimelineTab
            individual={activeIndividual}
            catalog={catalog}
            rawHistory={rawHistory}
            organEvents={organEvents}
            windowKey={windowKey}
            onChangeWindow={setWindowKey}
            paused={paused}
            onTogglePause={() => setPaused((p) => !p)}
          />
        )}

        {tab === 'laws' && (
          <LawsModTab
            individual={activeIndividual}
            rawHistory={rawHistory}
            microscopeSamples={microSamples}
          />
        )}

        {tab === 'microscope' && (
          <MicroscopeTab
            samples={microSamples}
            loading={microLoading}
            error={microError}
            filters={microFilters}
            onChangeFilters={(next) => setMicroFilters((prev) => ({ ...prev, ...next }))}
            onRefresh={() => void fetchMicroscope()}
            initialActId={init.act || undefined}
          />
        )}

        {tab === 'organ' && (
          <OrganTab
            events={organEvents}
            coverage={organCoverage}
            loading={organLoading}
            error={organError}
            filters={organFilters}
            onChangeFilters={(next) => setOrganFilters((prev) => ({ ...prev, ...next }))}
            onRefresh={() => void fetchOrganEvents()}
            onJumpToActId={jumpToActInMicroscope}
          />
        )}

        {tab === 'fleet' && (
          <FleetHealthTab
            health={health}
            hosts={hosts}
            individuals={individuals}
            onSelectIndividual={(host, id) => {
              setSelectedHost(host);
              setSelectedRun(id);
              setTab('overview');
            }}
          />
        )}
      </main>

      <footer className="border-t border-[var(--border)] bg-[var(--bg-panel)] px-4 py-1.5 text-[10px] text-[var(--text-muted)]">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-2">
          <span>Read-only scientific observatory · approximate anchors are hypotheses, never decoded thoughts</span>
          <span className="font-mono">
            {health ? `host=${health.host_id} · samples=${health.sampler.sample_count}` : 'connecting…'}
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
