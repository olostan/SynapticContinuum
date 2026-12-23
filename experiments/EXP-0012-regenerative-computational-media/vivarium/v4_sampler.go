package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

type PeerConfig struct {
	Name string
	URL  string
}

type PeerStatus struct {
	Name        string `json:"name"`
	URL         string `json:"url"`
	Status      string `json:"status"` // "ok" | "unreachable" | "pending"
	Stale       bool   `json:"stale"`
	LastOKUTC   string `json:"last_ok_utc,omitempty"`
	LastError   string `json:"last_error,omitempty"`
	SampleAgeMs int64  `json:"sample_age_ms"`
}

type IndividualRecord struct {
	IndividualID       string             `json:"individual_id"`
	RootID             string             `json:"root_id,omitempty"`
	Host               string             `json:"host"`
	Backend            string             `json:"backend"`
	SubstrateName      string             `json:"substrate_name,omitempty"`
	SubstrateVersion   string             `json:"substrate_version,omitempty"`
	Role               string             `json:"role,omitempty"`
	State              string             `json:"state"`
	EffectiveState     string             `json:"effective_state"`
	PID                *int               `json:"pid"`
	PIDAlive           *bool              `json:"pid_alive"`
	ProcessRSSBytes    *uint64            `json:"process_rss_bytes"`
	RSSMissingReason   string             `json:"rss_missing_reason,omitempty"`
	LeaseUntilUTC      *string            `json:"lease_until_utc"`
	LastHeartbeatUTC   string             `json:"last_heartbeat_utc,omitempty"`
	Tick               *uint64            `json:"tick"`
	FiniteOK           *bool              `json:"finite_ok"`
	LastCkptID         *string            `json:"last_ckpt_id"`
	CheckpointCount    int                `json:"checkpoint_count"`
	LawProfile         string             `json:"law_profile,omitempty"`
	WallUTC            string             `json:"wall_utc,omitempty"`
	WallEpochMs        int64              `json:"wall_epoch_ms,omitempty"`
	LifetimeMs         *int64             `json:"lifetime_ms"`
	SampleAgeMs        int64              `json:"sample_age_ms"`
	Stale              bool               `json:"stale"`
	MissingFields      []string           `json:"missing_fields,omitempty"`
	TelemetryChunks    int                `json:"telemetry_chunks"`
	LatestNative       map[string]any     `json:"latest_native,omitempty"`
	LatestPerf         map[string]float64 `json:"latest_perf,omitempty"`
	Source             string             `json:"source,omitempty"`
}

type IndividualDetailRecord struct {
	IndividualRecord
	Meta            *Meta                `json:"meta,omitempty"`
	Status          *Status              `json:"status,omitempty"`
	Checkpoints     []string             `json:"checkpoints"`
	TelemetrySummary *TelemetrySummary   `json:"telemetry_summary,omitempty"`
	LatestRaw       json.RawMessage      `json:"v4_telemetry_latest,omitempty"`
	PendingCommands int                  `json:"pending_commands"`
}

type MetricCatalogEntry struct {
	Metric      string `json:"metric"`
	Unit        string `json:"unit"`
	Kind        string `json:"kind"` // gauge | counter | rate
	Scope       string `json:"scope"` // host | device | individual
	Source      string `json:"source"`
	Nullable    bool   `json:"nullable"`
	Description string `json:"description"`
}

type SamplerSnapshot struct {
	Status        string `json:"status"`
	CadenceSec    float64 `json:"cadence_sec"`
	LastSampleUTC string `json:"last_sample_utc,omitempty"`
	SampleAgeMs   int64  `json:"sample_age_ms"`
	Stale         bool   `json:"stale"`
	SampleCount   uint64 `json:"sample_count"`
	ErrorCount    uint64 `json:"error_count"`
	LastError     string `json:"last_error,omitempty"`
}

type V4Sampler struct {
	root           string
	hostID         string
	sampleInterval time.Duration
	staleAfter     time.Duration
	probe          *HostProbe
	store          *TelemetryStore
	peers          []PeerConfig
	httpClient     *http.Client

	mu            sync.RWMutex
	startedAt     time.Time
	lastSampleAt  time.Time
	sampleCount   uint64
	errorCount    uint64
	lastError     string
	hostSnap      HostSnapshot
	individuals   map[string]IndividualDetailRecord
	lastSeenKey   map[string]string
	peerStatuses  map[string]PeerStatus
	peerHosts     map[string]HostSnapshot
	peerIndivs    map[string][]IndividualRecord

	stopCh chan struct{}
	wg     sync.WaitGroup
}

func NewV4Sampler(root, hostID string, interval, staleAfter time.Duration, store *TelemetryStore, peers []PeerConfig) *V4Sampler {
	if hostID == "" {
		hostID = currentHost()
	}
	if interval <= 0 {
		interval = 2 * time.Second
	}
	if staleAfter <= 0 {
		staleAfter = 3 * interval
		if staleAfter < 10*time.Second {
			staleAfter = 10 * time.Second
		}
	}
	ps := make(map[string]PeerStatus, len(peers))
	for _, p := range peers {
		ps[p.Name] = PeerStatus{Name: p.Name, URL: p.URL, Status: "pending", Stale: true}
	}
	return &V4Sampler{
		root:           root,
		hostID:         hostID,
		sampleInterval: interval,
		staleAfter:     staleAfter,
		probe:          NewHostProbe(hostID, root),
		store:          store,
		peers:          peers,
		httpClient:     &http.Client{Timeout: 1500 * time.Millisecond},
		startedAt:      time.Now().UTC(),
		individuals:    make(map[string]IndividualDetailRecord),
		lastSeenKey:    make(map[string]string),
		peerStatuses:   ps,
		peerHosts:      make(map[string]HostSnapshot),
		peerIndivs:     make(map[string][]IndividualRecord),
		stopCh:         make(chan struct{}),
	}
}

func (s *V4Sampler) Start(ctx context.Context) {
	// Perform an immediate initial sample before serving steady state.
	s.sampleOnce(ctx)
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		ticker := time.NewTicker(s.sampleInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				_ = s.store.Flush()
				return
			case <-s.stopCh:
				_ = s.store.Flush()
				return
			case <-ticker.C:
				s.sampleOnce(ctx)
			}
		}
	}()
}

func (s *V4Sampler) Stop() {
	select {
	case <-s.stopCh:
	default:
		close(s.stopCh)
	}
	s.wg.Wait()
}

func (s *V4Sampler) sampleOnce(ctx context.Context) {
	now := time.Now().UTC()
	hostSnap := s.probe.Probe(ctx)
	samples := hostSnapToMetrics(hostSnap)

	details, indSamples := s.scanIndividuals(now)
	samples = append(samples, indSamples...)

	s.store.Append(samples)

	s.mu.Lock()
	s.hostSnap = hostSnap
	s.individuals = details
	s.lastSampleAt = now
	s.sampleCount++
	s.mu.Unlock()

	if len(s.peers) > 0 {
		s.pollPeersAsync(ctx)
	}
}

func hostSnapToMetrics(h HostSnapshot) []MetricSample {
	var out []MetricSample
	add := func(scope, device, metric string, val *float64, unit, kind, missing string) {
		out = append(out, MetricSample{
			WallUTC:       h.WallUTC,
			WallEpochMs:   h.WallEpochMs,
			LifetimeMs:    nil,
			Scope:         scope,
			Host:          h.HostID,
			Device:        device,
			Metric:        metric,
			Value:         val,
			Unit:          unit,
			Kind:          kind,
			MissingReason: missing,
			Source:        "host_probe",
		})
	}
	add("host", "", "cpu_util_pct", h.CPU.UtilPct, "pct", "gauge", h.CPU.MissingReason)
	add("host", "", "cpu_load_1m", h.CPU.Load1, "load", "gauge", "")
	add("host", "", "mem_used_pct", h.Memory.UsedPct, "pct", "gauge", h.Memory.MissingReason)
	if h.Memory.UsedBytes != nil {
		v := float64(*h.Memory.UsedBytes)
		add("host", "", "mem_used_bytes", &v, "bytes", "gauge", "")
	} else {
		add("host", "", "mem_used_bytes", nil, "bytes", "gauge", h.Memory.MissingReason)
	}
	if h.Memory.AvailableBytes != nil {
		v := float64(*h.Memory.AvailableBytes)
		add("host", "", "mem_available_bytes", &v, "bytes", "gauge", "")
	}
	if h.Memory.PressureSomeAvg10 != nil {
		add("host", "", "mem_pressure_some_avg10", h.Memory.PressureSomeAvg10, "pct", "gauge", "")
	}
	if h.Disk.AvailableBytes != nil {
		v := float64(*h.Disk.AvailableBytes)
		add("host", "", "disk_available_bytes", &v, "bytes", "gauge", "")
	}
	add("host", "", "thermal_max_c", h.Thermal.MaxTempC, "celsius", "gauge", h.Thermal.MissingReason)
	for _, g := range h.GPUs {
		add("device", g.DeviceID, "gpu_util_pct", g.UtilPct, "pct", "gauge", g.UtilMissingReason)
		if g.VRAMUsedBytes != nil {
			v := float64(*g.VRAMUsedBytes)
			add("device", g.DeviceID, "gpu_vram_used_bytes", &v, "bytes", "gauge", "")
		} else {
			add("device", g.DeviceID, "gpu_vram_used_bytes", nil, "bytes", "gauge", g.VRAMMissingReason)
		}
		if g.VRAMFreeBytes != nil {
			v := float64(*g.VRAMFreeBytes)
			add("device", g.DeviceID, "gpu_vram_free_bytes", &v, "bytes", "gauge", "")
		}
		add("device", g.DeviceID, "gpu_temp_c", g.TempC, "celsius", "gauge", g.TempMissingReason)
		add("device", g.DeviceID, "gpu_power_watts", g.PowerWatts, "watts", "gauge", g.PowerMissingReason)
	}
	return out
}

func (s *V4Sampler) scanIndividuals(now time.Time) (map[string]IndividualDetailRecord, []MetricSample) {
	out := make(map[string]IndividualDetailRecord)
	var samples []MetricSample
	ids, err := discoverIndividualIDs(s.root)
	if err != nil {
		s.mu.Lock()
		s.errorCount++
		s.lastError = "discover_individuals: " + err.Error()
		s.mu.Unlock()
		return out, samples
	}
	nowMs := now.UnixMilli()
	nowUTC := now.Format(time.RFC3339Nano)

	for _, id := range ids {
		indDir := filepath.Join(s.root, id)
		rec := IndividualDetailRecord{
			IndividualRecord: IndividualRecord{
				IndividualID: id,
				Host:         s.hostID,
				Backend:      "unknown",
				State:        "unknown",
				LatestNative: map[string]any{},
				LatestPerf:   map[string]float64{},
			},
			Checkpoints: []string{},
		}
		var missing []string

		if m, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json")); err == nil {
			rec.Meta = &m
			rec.RootID = m.RootID
			rec.SubstrateName = m.SubstrateName
			rec.SubstrateVersion = m.SubstrateVersion
			rec.Role = m.Role
			if m.Host != "" {
				rec.Host = m.Host
			}
			if m.Backend != "" {
				rec.Backend = m.Backend
			}
		} else {
			missing = append(missing, "meta.json")
		}

		if st, err := readJSONFile[Status](filepath.Join(indDir, "status.json")); err == nil {
			rec.Status = &st
			if st.State != "" {
				rec.State = st.State
			}
			if st.Host != "" {
				rec.Host = st.Host
			}
			rec.PID = st.PID
			rec.LeaseUntilUTC = st.LeaseUntilUTC
			rec.LastHeartbeatUTC = st.LastHeartbeatUTC
			rec.Tick = st.Tick
			rec.FiniteOK = st.FiniteOK
			rec.LastCkptID = st.LastCkptID
		} else {
			missing = append(missing, "status.json")
		}

		sameHost := rec.Host == "" || rec.Host == currentHost() || rec.Host == s.hostID
		if sameHost && rec.PID != nil {
			alive := isPIDAlive(rec.PID)
			rec.PIDAlive = &alive
			if alive {
				rss, rssReason := ProbeProcessRSSBytes(*rec.PID)
				rec.ProcessRSSBytes = rss
				rec.RSSMissingReason = rssReason
			}
		}
		rec.EffectiveState = rec.State
		if (rec.State == "running" || rec.State == "paused") && rec.PIDAlive != nil && !*rec.PIDAlive {
			rec.EffectiveState = rec.State + "(DEAD_PID)"
		}

		if ckpts, err := os.ReadDir(filepath.Join(indDir, "checkpoints")); err == nil {
			for _, e := range ckpts {
				if e.IsDir() {
					continue
				}
				name := e.Name()
				if (strings.HasSuffix(name, ".json") && name != "latest.json") || strings.HasSuffix(name, ".v4c") {
					rec.Checkpoints = append(rec.Checkpoints, name)
				}
			}
			sort.Strings(rec.Checkpoints)
			rec.CheckpointCount = len(rec.Checkpoints)
			if rec.LastCkptID == nil && len(rec.Checkpoints) > 0 {
				if vp, verr := verifyV4Checkpoint(filepath.Join(indDir, "checkpoints")); verr == nil {
					b := filepath.Base(vp)
					rec.LastCkptID = &b
				}
			}
		}
		if chunkFiles, err := listTelemetryChunkFiles(indDir); err == nil {
			rec.TelemetryChunks = len(chunkFiles)
		}
		if pending, err := listPendingCommands(indDir); err == nil {
			rec.PendingCommands = len(pending)
		}

		// Preferred V4 sidecar: v4_telemetry_latest.json
		v4LatestP := filepath.Join(indDir, "v4_telemetry_latest.json")
		if raw, err := os.ReadFile(v4LatestP); err == nil && json.Valid(raw) {
			rec.LatestRaw = json.RawMessage(raw)
			rec.Source = "v4_telemetry_latest.json"
			var obj map[string]any
			if err := json.Unmarshal(raw, &obj); err == nil {
				rec.LatestNative = obj
				if wu, ok := obj["wall_utc"].(string); ok && wu != "" {
					rec.WallUTC = wu
					if t, err := parseUTC(wu); err == nil {
						rec.WallEpochMs = t.UnixMilli()
					}
				}
				if lm, ok := asInt64(obj["lifetime_ms"]); ok {
					rec.LifetimeMs = &lm
				}
				if lp, ok := obj["law_profile"].(string); ok && lp != "" {
					rec.LawProfile = lp
				}
				if tk, ok := asInt64(obj["tick"]); ok && tk >= 0 {
					u := uint64(tk)
					rec.Tick = &u
				}
				if fo, ok := obj["finite_ok"].(bool); ok {
					rec.FiniteOK = &fo
				}
				if be, ok := obj["backend"].(string); ok && be != "" {
					rec.Backend = be
				}
				if hid, ok := obj["host_id"].(string); ok && hid != "" {
					rec.Host = hid
				}
				for k, v := range obj {
					if fv, ok := asFloat64(v); ok {
						rec.LatestPerf[k] = fv
					}
				}
			}
		} else if ts, err := readJSONFile[TelemetrySummary](filepath.Join(indDir, "telemetry_summary.json")); err == nil {
			rec.TelemetrySummary = &ts
			rec.Source = "telemetry_summary.json"
			if ts.UpdatedUTC != "" {
				rec.WallUTC = ts.UpdatedUTC
				if t, err := parseUTC(ts.UpdatedUTC); err == nil {
					rec.WallEpochMs = t.UnixMilli()
				}
			}
			if ts.LastRecord != nil {
				lr := ts.LastRecord
				rec.Tick = &lr.Tick
				rec.FiniteOK = &lr.FiniteOK
				if lr.ActiveLaw != "" {
					rec.LawProfile = lr.ActiveLaw
				}
				lm := int64(lr.WallElapsedSec * 1000.0)
				rec.LifetimeMs = &lm
				rec.LatestPerf["mean_act"] = lr.MeanAct
				rec.LatestPerf["max_abs_act"] = lr.MaxAbsAct
				rec.LatestPerf["quiet_frac"] = lr.QuietFrac
				rec.LatestPerf["weight_norm"] = lr.WeightNorm
				if lr.ActiveOpsPerTick != nil {
					rec.LatestPerf["active_ops_per_tick"] = *lr.ActiveOpsPerTick
				}
				if lr.StateBytes != nil {
					rec.LatestPerf["state_bytes"] = float64(*lr.StateBytes)
				}
			}
		} else {
			missing = append(missing, "v4_telemetry_latest.json")
			if rec.LastHeartbeatUTC != "" {
				rec.WallUTC = rec.LastHeartbeatUTC
				if t, err := parseUTC(rec.LastHeartbeatUTC); err == nil {
					rec.WallEpochMs = t.UnixMilli()
				}
			}
		}

		if rec.WallEpochMs > 0 {
			age := nowMs - rec.WallEpochMs
			if age < 0 {
				age = 0
			}
			rec.SampleAgeMs = age
			if rec.State == "running" && age > s.staleAfter.Milliseconds() {
				rec.Stale = true
			}
		} else {
			rec.Stale = rec.State == "running"
		}
		rec.MissingFields = missing
		out[id] = rec

		// Emit store samples for newly seen updates (plus RSS on running individuals).
		dedupKey := rec.WallUTC
		if rec.Tick != nil {
			dedupKey += "|" + intToStr(int64(*rec.Tick))
		}
		if rec.LifetimeMs != nil {
			dedupKey += "|" + intToStr(*rec.LifetimeMs)
		}
		s.mu.RLock()
		prevKey := s.lastSeenKey[id]
		s.mu.RUnlock()

		isNew := dedupKey != "" && dedupKey != prevKey
		if isNew {
			s.mu.Lock()
			s.lastSeenKey[id] = dedupKey
			s.mu.Unlock()
		}

		if rec.ProcessRSSBytes != nil {
			v := float64(*rec.ProcessRSSBytes)
			samples = append(samples, MetricSample{
				WallUTC:     nowUTC,
				WallEpochMs: nowMs,
				LifetimeMs:  rec.LifetimeMs,
				Scope:       "individual",
				Host:        rec.Host,
				RunID:       id,
				Metric:      "process_rss_bytes",
				Value:       &v,
				Unit:        "bytes",
				Kind:        "gauge",
				Source:      "proc_rss",
			})
		}
		if isNew {
			tsMs := rec.WallEpochMs
			tsUTC := rec.WallUTC
			if tsMs <= 0 {
				tsMs = nowMs
				tsUTC = nowUTC
			}
			for mk, mv := range rec.LatestPerf {
				if mk == "wall_epoch_ms" || mk == "lifetime_ms" || mk == "schema_version" {
					continue
				}
				v := mv
				samples = append(samples, MetricSample{
					WallUTC:     tsUTC,
					WallEpochMs: tsMs,
					LifetimeMs:  rec.LifetimeMs,
					Scope:       "individual",
					Host:        rec.Host,
					RunID:       id,
					Metric:      mk,
					Value:       finitePtr(v),
					Kind:        "gauge",
					Source:      rec.Source,
				})
			}
			if reason, ok := rec.LatestNative["ckpt_last_skip_reason"].(string); ok && reason != "" {
				samples = append(samples, MetricSample{
					WallUTC:     tsUTC,
					WallEpochMs: tsMs,
					LifetimeMs:  rec.LifetimeMs,
					Scope:       "individual",
					Host:        rec.Host,
					RunID:       id,
					Metric:      "ckpt_last_skip_reason",
					Value:       nil,
					TextValue:   reason,
					Unit:        "text",
					Kind:        "gauge",
					Source:      rec.Source,
				})
			}
			for _, tk := range []string{"ckpt_last_failure_reason", "law_ramp_state", "active_law_profile", "effective_world_split", "restore_prev_world_split"} {
				if tv, ok := rec.LatestNative[tk].(string); ok && tv != "" {
					samples = append(samples, MetricSample{
						WallUTC:     tsUTC,
						WallEpochMs: tsMs,
						LifetimeMs:  rec.LifetimeMs,
						Scope:       "individual",
						Host:        rec.Host,
						RunID:       id,
						Metric:      tk,
						Value:       nil,
						TextValue:   tv,
						Unit:        "text",
						Kind:        "gauge",
						Source:      rec.Source,
					})
				}
			}
		}
	}
	return out, samples
}

func (s *V4Sampler) pollPeersAsync(ctx context.Context) {
	for _, peer := range s.peers {
		p := peer
		go func() {
			pCtx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
			defer cancel()
			now := time.Now().UTC()
			base := strings.TrimRight(p.URL, "/")

			// Check hosts endpoint
			var hostsResp struct {
				Hosts []HostSnapshot `json:"hosts"`
			}
			err := s.fetchPeerJSON(pCtx, base+"/api/v1/hosts", &hostsResp)
			if err != nil {
				s.mu.Lock()
				st := s.peerStatuses[p.Name]
				st.Status = "unreachable"
				st.Stale = true
				st.LastError = err.Error()
				if st.LastOKUTC != "" {
					if t, err2 := parseUTC(st.LastOKUTC); err2 == nil {
						st.SampleAgeMs = now.Sub(t).Milliseconds()
					}
				}
				s.peerStatuses[p.Name] = st
				s.mu.Unlock()
				return
			}

			var indResp struct {
				Individuals []IndividualRecord `json:"individuals"`
			}
			_ = s.fetchPeerJSON(pCtx, base+"/api/v1/individuals?state=all", &indResp)

			s.mu.Lock()
			s.peerStatuses[p.Name] = PeerStatus{
				Name:        p.Name,
				URL:         p.URL,
				Status:      "ok",
				Stale:       false,
				LastOKUTC:   now.Format(time.RFC3339Nano),
				SampleAgeMs: 0,
			}
			if len(hostsResp.Hosts) > 0 {
				s.peerHosts[p.Name] = hostsResp.Hosts[0]
			}
			s.peerIndivs[p.Name] = indResp.Individuals
			s.mu.Unlock()
		}()
	}
}

func (s *V4Sampler) fetchPeerJSON(ctx context.Context, url string, dst any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := s.httpClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 2*1024*1024))
	if err != nil {
		return err
	}
	return json.Unmarshal(body, dst)
}

func (s *V4Sampler) HealthSnapshot(bind string) map[string]any {
	now := time.Now().UTC()
	s.mu.RLock()
	lastAt := s.lastSampleAt
	sampleCnt := s.sampleCount
	errCnt := s.errorCount
	lastErr := s.lastError
	peers := make([]PeerStatus, 0, len(s.peerStatuses))
	for _, p := range s.peerStatuses {
		if p.LastOKUTC != "" {
			if t, err := parseUTC(p.LastOKUTC); err == nil {
				p.SampleAgeMs = now.Sub(t).Milliseconds()
				if p.SampleAgeMs > s.staleAfter.Milliseconds() {
					p.Stale = true
				}
			}
		}
		peers = append(peers, p)
	}
	started := s.startedAt
	s.mu.RUnlock()

	sort.Slice(peers, func(i, j int) bool { return peers[i].Name < peers[j].Name })

	var ageMs int64
	lastUTC := ""
	stale := true
	if !lastAt.IsZero() {
		ageMs = now.Sub(lastAt).Milliseconds()
		if ageMs < 0 {
			ageMs = 0
		}
		lastUTC = lastAt.Format(time.RFC3339Nano)
		stale = ageMs > s.staleAfter.Milliseconds()
	}

	return map[string]any{
		"status":     "ok",
		"version":    "v4-api-1.0",
		"read_only":  true,
		"host_id":    s.hostID,
		"bind":       bind,
		"uptime_sec": now.Sub(started).Seconds(),
		"wall_utc":   now.Format(time.RFC3339Nano),
		"sampler": SamplerSnapshot{
			Status:        "running",
			CadenceSec:    s.sampleInterval.Seconds(),
			LastSampleUTC: lastUTC,
			SampleAgeMs:   ageMs,
			Stale:         stale,
			SampleCount:   sampleCnt,
			ErrorCount:    errCnt,
			LastError:     lastErr,
		},
		"retention": s.store.Stats(),
		"peers":     peers,
		"storage_tier": map[string]any{
			"cold_hdd_attached": false,
			"cold_hdd_note":     "No 12TB HDD detected via lsblk on x299 (sda1 954G /mnt/data, nvme0n1p1 938G /mnt/work, nvme1n1 238G /). Detect-only; using active SSD scratch caps.",
			"active_scratch":    "/mnt/work/v4_scratch/campaign01/",
		},
	}
}

func (s *V4Sampler) HostsSnapshot() []HostSnapshot {
	nowMs := time.Now().UTC().UnixMilli()
	s.mu.RLock()
	local := s.hostSnap
	if local.WallEpochMs > 0 {
		local.SampleAgeMs = nowMs - local.WallEpochMs
		if local.SampleAgeMs < 0 {
			local.SampleAgeMs = 0
		}
		if local.SampleAgeMs > s.staleAfter.Milliseconds() {
			local.Stale = true
		}
	}
	out := []HostSnapshot{local}
	peerNames := make([]string, 0, len(s.peerHosts))
	for n := range s.peerHosts {
		peerNames = append(peerNames, n)
	}
	sort.Strings(peerNames)
	for _, n := range peerNames {
		ph := s.peerHosts[n]
		if st, ok := s.peerStatuses[n]; ok && st.Stale {
			ph.Stale = true
			ph.Status = st.Status
		}
		out = append(out, ph)
	}
	s.mu.RUnlock()
	return out
}

func (s *V4Sampler) IndividualsSnapshot(stateFilter, hostFilter, backendFilter, runIDFilter string) []IndividualRecord {
	nowMs := time.Now().UTC().UnixMilli()
	sf := strings.ToLower(strings.TrimSpace(stateFilter))
	if sf == "" {
		sf = "all"
	}
	match := func(r IndividualRecord) bool {
		if sf != "all" {
			if strings.ToLower(r.State) != sf {
				return false
			}
		}
		if hostFilter != "" && r.Host != hostFilter {
			return false
		}
		if backendFilter != "" && !strings.EqualFold(r.Backend, backendFilter) {
			return false
		}
		if runIDFilter != "" && r.IndividualID != runIDFilter {
			return false
		}
		return true
	}

	s.mu.RLock()
	out := make([]IndividualRecord, 0, len(s.individuals))
	for _, det := range s.individuals {
		r := det.IndividualRecord
		if r.WallEpochMs > 0 {
			r.SampleAgeMs = nowMs - r.WallEpochMs
			if r.SampleAgeMs < 0 {
				r.SampleAgeMs = 0
			}
		}
		if match(r) {
			out = append(out, r)
		}
	}
	for _, plist := range s.peerIndivs {
		for _, r := range plist {
			if match(r) {
				out = append(out, r)
			}
		}
	}
	s.mu.RUnlock()

	sort.Slice(out, func(i, j int) bool {
		if out[i].Host != out[j].Host {
			return out[i].Host < out[j].Host
		}
		return out[i].IndividualID < out[j].IndividualID
	})
	return out
}

func (s *V4Sampler) IndividualDetail(id string) (IndividualDetailRecord, bool) {
	s.mu.RLock()
	det, ok := s.individuals[id]
	s.mu.RUnlock()
	if !ok {
		return IndividualDetailRecord{}, false
	}
	if det.WallEpochMs > 0 {
		det.SampleAgeMs = time.Now().UTC().UnixMilli() - det.WallEpochMs
		if det.SampleAgeMs < 0 {
			det.SampleAgeMs = 0
		}
	}
	return det, true
}

func MetricsCatalog() []MetricCatalogEntry {
	return []MetricCatalogEntry{
		{Metric: "cpu_util_pct", Unit: "pct", Kind: "gauge", Scope: "host", Source: "host_probe", Nullable: true, Description: "Host CPU utilization delta percentage (0-100); null on first Linux sample or Darwin."},
		{Metric: "cpu_load_1m", Unit: "load", Kind: "gauge", Scope: "host", Source: "host_probe", Nullable: true, Description: "Host 1-minute load average."},
		{Metric: "mem_used_pct", Unit: "pct", Kind: "gauge", Scope: "host", Source: "host_probe", Nullable: true, Description: "Host RAM used percentage (includes unified memory on Apple Silicon)."},
		{Metric: "mem_used_bytes", Unit: "bytes", Kind: "gauge", Scope: "host", Source: "host_probe", Nullable: true, Description: "Host RAM used bytes."},
		{Metric: "mem_available_bytes", Unit: "bytes", Kind: "gauge", Scope: "host", Source: "host_probe", Nullable: true, Description: "Host available/reclaimable RAM bytes."},
		{Metric: "mem_pressure_some_avg10", Unit: "pct", Kind: "gauge", Scope: "host", Source: "host_probe", Nullable: true, Description: "Linux PSI memory pressure some avg10."},
		{Metric: "disk_available_bytes", Unit: "bytes", Kind: "gauge", Scope: "host", Source: "host_probe", Nullable: true, Description: "Available bytes on the Vivarium root filesystem."},
		{Metric: "thermal_max_c", Unit: "celsius", Kind: "gauge", Scope: "host", Source: "host_probe", Nullable: true, Description: "Maximum readable host thermal sensor in Celsius; null when restricted/unavailable."},
		{Metric: "gpu_util_pct", Unit: "pct", Kind: "gauge", Scope: "device", Source: "host_probe", Nullable: true, Description: "Per-GPU utilization percentage (nvidia-smi on CUDA; null on unprivileged Metal)."},
		{Metric: "gpu_vram_used_bytes", Unit: "bytes", Kind: "gauge", Scope: "device", Source: "host_probe", Nullable: true, Description: "Dedicated GPU VRAM used bytes (null for Apple unified memory — never double-counted)."},
		{Metric: "gpu_vram_free_bytes", Unit: "bytes", Kind: "gauge", Scope: "device", Source: "host_probe", Nullable: true, Description: "Dedicated GPU VRAM free bytes (null for Apple unified memory)."},
		{Metric: "gpu_temp_c", Unit: "celsius", Kind: "gauge", Scope: "device", Source: "host_probe", Nullable: true, Description: "GPU temperature in Celsius."},
		{Metric: "gpu_power_watts", Unit: "watts", Kind: "gauge", Scope: "device", Source: "host_probe", Nullable: true, Description: "GPU power draw in Watts."},
		{Metric: "process_rss_bytes", Unit: "bytes", Kind: "gauge", Scope: "individual", Source: "proc_rss", Nullable: true, Description: "Native individual process resident set size (RSS) in bytes."},
		{Metric: "batch_ms", Unit: "ms", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Native V4 batch duration in milliseconds."},
		{Metric: "occurrences_total", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Total published native V4 occurrences."},
		{Metric: "mean_act", Unit: "unitless", Kind: "gauge", Scope: "individual", Source: "telemetry_summary.json", Nullable: true, Description: "Mean activity magnitude from telemetry summary."},
		{Metric: "max_abs_act", Unit: "unitless", Kind: "gauge", Scope: "individual", Source: "telemetry_summary.json", Nullable: true, Description: "Maximum absolute activity magnitude from telemetry summary."},
		{Metric: "quiet_frac", Unit: "fraction", Kind: "gauge", Scope: "individual", Source: "telemetry_summary.json", Nullable: true, Description: "Fraction of quiet updates/ticks."},
		{Metric: "weight_norm", Unit: "norm", Kind: "gauge", Scope: "individual", Source: "telemetry_summary.json", Nullable: true, Description: "Current learned weight norm."},
		{Metric: "active_ops_per_tick", Unit: "ops", Kind: "rate", Scope: "individual", Source: "telemetry_summary.json", Nullable: true, Description: "Active ops per tick when reported by native runtime."},
		{Metric: "state_bytes", Unit: "bytes", Kind: "gauge", Scope: "individual", Source: "telemetry_summary.json", Nullable: true, Description: "Native individual live state size in bytes."},
		{Metric: "items_per_sec", Unit: "items/s", Kind: "rate", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Native V4 throughput in processed items per second."},
		{Metric: "last_batch_ms", Unit: "ms", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Duration of the most recent GPU/CPU batch in milliseconds."},
		{Metric: "observed_ingested", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative OBSERVED_REPORT occurrences ingested."},
		{Metric: "imagined_emitted", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative IMAGINED occurrences emitted."},
		{Metric: "silence_obs_ingested", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Observations ingested during strict silence windows (expected 0)."},
		{Metric: "rdv_centers", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Active derived rendezvous index centers."},
		{Metric: "a1_entries", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Active A1 short-term primed window entries."},
		{Metric: "p0_cos_error", Unit: "cos_dist", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Prospective mean cosine error (1 - dot) for P0 baseline predictor."},
		{Metric: "p1_cos_error", Unit: "cos_dist", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Prospective mean cosine error (1 - dot) for P1 pair-retrieval predictor."},
		{Metric: "p2_cos_error", Unit: "cos_dist", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Prospective mean cosine error (1 - dot) for P2a/P2b ridge predictor."},
		{Metric: "p2_model_version", Unit: "version", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Active uploaded P2a/P2b model snapshot version."},
		{Metric: "h1_dim", Unit: "dims", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Active H1 compact context-state representation dimensionality."},
		{Metric: "a3_bridges", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Active A3 durable associative bridges surviving A1 decay."},
		{Metric: "d1_entries", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Active D1 scoped contingency disposition entries."},
		{Metric: "ckpt_count", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative consistent checkpoints committed."},
		{Metric: "ckpt_bytes_written", Unit: "bytes", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative bytes written by checkpoints (write-cap tracking)."},
		{Metric: "ckpt_skipped_count", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative automatic or manual checkpoints skipped/rejected (e.g. write-credit budget exhaustion or I/O failure)."},
		{Metric: "ckpt_last_skip_reason", Unit: "text", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Human-readable reason for the most recent skipped/rejected checkpoint (exposed via latest_native and text_value; null when none)."},
		{Metric: "law_shadow_evals", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Zero-influence shadow law evaluations completed."},
		{Metric: "slab_demotions", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Hot-to-warm slab demotions completed."},
		{Metric: "slab_reclaims", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Retired slabs reclaimed with bumped generation."},
		{Metric: "organ_queries_dispatched", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative read-only organ inquiry queries dispatched."},
		{Metric: "organ_waits_resumed", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative WAITING_FOR_ORGAN waits resumed with valid responses."},
		{Metric: "organ_timeouts", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative organ waits expired without valid response."},
		{Metric: "g_internal_triggers", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative non-horizon G_internal focus triggers."},
		{Metric: "e0_attempts", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative optional E0 expression attempts emitted."},
		{Metric: "e0_withheld", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative E0 expression candidates lawfully withheld."},
		{Metric: "action_effects_observed", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative bounded action vs no-op world effects observed."},
		{Metric: "fm_pred_err", Unit: "cos_dist", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Self-modulation prediction error (F_m)."},
		// Round 2 honest observability metrics (nullable when absent — never invent 0).
		{Metric: "prospective_p0_cos_error", Unit: "cos_dist", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Strictly prospective cosine error for P0 baseline predictor."},
		{Metric: "prospective_p1_cos_error", Unit: "cos_dist", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Strictly prospective cosine error for P1 pair-retrieval predictor."},
		{Metric: "prospective_p2_cos_error", Unit: "cos_dist", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Strictly prospective cosine error for P2a/P2b ridge predictor."},
		{Metric: "prospective_censored", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Prospective commitments resolved as CENSORED_UNKNOWN."},
		{Metric: "prospective_contradictions", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Prospective commitments revised by CONTRADICTORY_REVISION evidence."},
		{Metric: "learner_fits", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative background learner ridge fits attempted."},
		{Metric: "window_items_per_sec", Unit: "items/s", Kind: "rate", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Sliding-window throughput in processed items per second."},
		{Metric: "prep_ms", Unit: "ms", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Host-side batch preparation time in milliseconds."},
		{Metric: "device_ms", Unit: "ms", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Device kernel execution time in milliseconds."},
		{Metric: "idle_ms", Unit: "ms", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Time spent lawfully idle/quiet in the sampling window."},
		{Metric: "ready_breadth", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Number of ready frontiers eligible in the batch window."},
		{Metric: "useful_candidates", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Distinct useful continuation candidates evaluated by backend."},
		{Metric: "backend_emitted_candidates", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Non-shadow primary+alt candidates emitted by the backend prior to host guards and slab publication."},
		{Metric: "committed_occurrences", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Native host-published primary+alt occurrences actually committed to SlabStore (equals imagined_emitted + alt_emitted)."},
		{Metric: "invalid_identity_discards", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Backend batch items discarded before publication due to invalid TrajId or head ActId."},
		{Metric: "stale_async_discards", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Obsolete async batch completions discarded because frontier head/status changed while in flight."},
		{Metric: "commit_append_failures", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Primary or alt host SlabStore::append_occurrence publication failures."},
		{Metric: "alt_cap_discards", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Emitted alt branch candidates dropped because active frontiers reached max_frontiers."},
		{Metric: "shadow_batches_skipped", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Shadow-only batches withheld from host slab publication and commit accounting."},
		{Metric: "cold_recalls", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Context recalls resolved from cold window summaries."},
		{Metric: "dormant_revivals", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Dormant or cold-summarized trajectories revived by cues."},
		{Metric: "organ_feedback_sent", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Bounded OrganFeedbackHint messages dispatched."},
		{Metric: "active_regime_models", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Active contextual regime model packages resident in ModelBank."},
		{Metric: "control_audit_seq", Unit: "seq", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Monotone sequence number of last applied live control command."},
		{Metric: "lane_drops", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Work items dropped due to bounded lane queue saturation."},
		{Metric: "rdv_visits_dropped", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Rendezvous reverse-index visits dropped under bounded budget."},
		{Metric: "protected_declined", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Protected/frozen items declined from mutation or eviction."},
		{Metric: "e0_deliveries", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "E0 expression attempts actually delivered to external organ."},
		{Metric: "e0_replies", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Delivered E0 expressions that received a reply (tracked separately from attempt)."},
		// Campaign 01 true throughput, batching & queue distribution (laws-b / gpu-d contract)
		{Metric: "submitted_items", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Total ready items submitted to backend batches."},
		{Metric: "evaluated_candidates", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Actual valid candidate branches evaluated inside backend."},
		{Metric: "emitted_primary", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Primary candidates emitted by backend."},
		{Metric: "emitted_alt", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Alternative candidates emitted by backend."},
		{Metric: "committed_primary", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Primary occurrences committed by host to SlabStore."},
		{Metric: "committed_alt", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Alternative occurrences committed by host to SlabStore."},
		{Metric: "discarded_total", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Total discarded items (invalid identity + stale async + append failures + alt cap + nonfinite)."},
		{Metric: "discarded_nonfinite", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Candidates discarded due to NaN/Inf values."},
		{Metric: "discarded_stale", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Candidates discarded as stale before emission/commit."},
		{Metric: "parked_count", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Current parked frontier/item count."},
		{Metric: "ready_queue_depth", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Current ready-queue depth."},
		{Metric: "ready_queue_depth_p50", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Median ready-queue depth."},
		{Metric: "ready_queue_depth_p95", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "95th percentile ready-queue depth."},
		{Metric: "ready_queue_depth_max", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Maximum observed ready-queue depth."},
		{Metric: "batches_submitted", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Total backend batches submitted."},
		{Metric: "batches_completed", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Total backend batches completed."},
		{Metric: "batches_inflight_max", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Peak concurrent in-flight batches."},
		{Metric: "overlap_batches", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Batches submitted while another async batch was already in flight."},
		{Metric: "batch_size_p50", Unit: "items", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Median realized backend batch size."},
		{Metric: "batch_size_p95", Unit: "items", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "95th percentile realized backend batch size."},
		{Metric: "batch_size_max", Unit: "items", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Maximum realized backend batch size."},
		// Campaign 01 stage breakdown timings & idle decomposition
		{Metric: "host_prep_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative host staging/prep/gather time in ms."},
		{Metric: "h2d_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative host-to-device transfer time in ms."},
		{Metric: "h2d_bytes", Unit: "bytes", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative host-to-device transfer bytes."},
		{Metric: "kernel_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative device kernel execution time in ms."},
		{Metric: "d2h_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative device-to-host transfer time in ms."},
		{Metric: "d2h_bytes", Unit: "bytes", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative device-to-host transfer bytes."},
		{Metric: "poll_wait_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative time spent waiting in backend poll/wait."},
		{Metric: "publish_index_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative host publish/index time in ms."},
		{Metric: "learn_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative learning/fit update time in ms."},
		{Metric: "organ_wait_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative time waiting on external organ responses in ms."},
		{Metric: "no_ready_work_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative scheduler time with no ready work."},
		{Metric: "stall_ms", Unit: "ms", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative stalled scheduler time in ms."},
		// Campaign 01 law ramp & M6 modulation actual consumption
		{Metric: "active_law_profile", Unit: "text", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Currently active law profile identifier."},
		{Metric: "law_profile_rev", Unit: "version", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Monotone law profile revision number."},
		{Metric: "law_ramp_state", Unit: "text", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Current law ramp state (idle|ramping|complete|rolled_back)."},
		{Metric: "law_ramp_progress", Unit: "fraction", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Active law ramp progress fraction (0..1)."},
		{Metric: "law_ramp_start_ms", Unit: "ms", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Lifetime timestamp when current law ramp began."},
		{Metric: "law_ramp_end_ms", Unit: "ms", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Lifetime timestamp when current law ramp completed or ended."},
		{Metric: "law_ramp_rollback_count", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative law ramp rollbacks executed."},
		{Metric: "law_ramp_batches_influenced", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Actual backend batches influenced by a ramped law."},
		{Metric: "law_ramp_items_influenced", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Actual items influenced by a ramped law."},
		{Metric: "m6_mod_batches_influenced", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Actual backend batches influenced by M6 modulation feedback."},
		{Metric: "m6_mod_items_influenced", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Actual items influenced by M6 modulation feedback."},
		// Campaign 01 checkpoint failure & storage budget health
		{Metric: "ckpt_failure_count", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative checkpoint I/O, fsync, or rename failures."},
		{Metric: "ckpt_last_failure_reason", Unit: "text", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Reason for most recent checkpoint I/O/fsync/rename failure."},
		{Metric: "ckpt_write_rate_bps", Unit: "bytes/s", Kind: "rate", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Observed checkpoint write rate in bytes per second."},
		{Metric: "ckpt_daily_cap_bytes", Unit: "bytes", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Configured daily SSD checkpoint write cap in bytes."},
		{Metric: "ckpt_available_credits_bytes", Unit: "bytes", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Currently available checkpoint write-credit budget in bytes."},
		{Metric: "ckpt_used_prev_fallback", Unit: "bool", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Whether last checkpoint restore fell back to previous valid root (1=true, 0=false)."},
		// Campaign 01 PI-closure metrics (additive, nullable)
		{Metric: "sample_store_count", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Current number of samples retained in the bounded learner sample store."},
		{Metric: "sample_store_accepted_count", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative samples accepted into the learner sample store."},
		{Metric: "sample_store_evictions", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative samples evicted from the bounded learner sample store."},
		{Metric: "learner_fits_accepted", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative background learner fits accepted into the live model."},
		{Metric: "learner_fits_rejected", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Cumulative background learner fits rejected by validation gates."},
		{Metric: "effective_world_split", Unit: "text", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Effective active world split name after CLI/restore resolution."},
		{Metric: "effective_n_tracks", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Effective active world track count after CLI/restore resolution."},
		{Metric: "restore_transition_applied", Unit: "bool", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Whether a checkpoint restore split/topology transition was applied (1=true, 0=false)."},
		{Metric: "restore_prev_world_split", Unit: "text", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Previous world split name recorded prior to a restore transition."},
		{Metric: "restore_drained_pending_packets", Unit: "count", Kind: "counter", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Pending world packets drained during checkpoint restore transition."},
		{Metric: "restore_transition_release_seq", Unit: "seq", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Public release sequence boundary established by a restore transition."},
		{Metric: "learning_frozen", Unit: "bool", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Whether online learning updates are currently frozen (1=true, 0=false)."},
		{Metric: "rolling_window_batches", Unit: "count", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Window size in batches used to compute rolling batch_size_p50/p95/max quantiles."},
		{Metric: "batch_size_whole_run_max", Unit: "items", Kind: "gauge", Scope: "individual", Source: "v4_telemetry_latest.json", Nullable: true, Description: "Maximum realized backend batch size observed over the entire run (distinct from rolling window max)."},
	}
}

func asFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func asInt64(v any) (int64, bool) {
	switch x := v.(type) {
	case float64:
		return int64(x), true
	case int:
		return int64(x), true
	case int64:
		return x, true
	case json.Number:
		i, err := x.Int64()
		return i, err == nil
	default:
		return 0, false
	}
}

func intToStr(n int64) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}
