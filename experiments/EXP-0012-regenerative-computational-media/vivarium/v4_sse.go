package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	defaultSSEMaxConns      = 16
	defaultSSEQueueSize     = 8
	defaultSSEReplaySize    = 64
	defaultSSEBroadcastInt  = 1500 * time.Millisecond
	defaultSSESidecarInt    = 5 * time.Second
	defaultSSEHeartbeatInt  = 15 * time.Second
	defaultSSEWriteDeadline = 5 * time.Second
	maxSSEEventPayloadBytes = 256 * 1024
)

type SSEConfig struct {
	MaxConns          int
	QueueSize         int
	ReplaySize        int
	BroadcastInterval time.Duration
	SidecarInterval   time.Duration
	HeartbeatInterval time.Duration
	WriteDeadline     time.Duration
}

type sseMessage struct {
	ID    string
	Seq   uint64
	Event string
	Data  []byte
	Host  string
	RunID string
}

type sseSubscriber struct {
	id         uint64
	hostFilter string
	runFilter  string
	ch         chan sseMessage
	needGap    atomic.Bool
	dropped    atomic.Uint64
}

type SSEBroadcasterStats struct {
	Generation        string `json:"generation"`
	ActiveConnections int    `json:"active_connections"`
	MaxConnections    int    `json:"max_connections"`
	TotalConnections  uint64 `json:"total_connections"`
	RejectedConns     uint64 `json:"rejected_connections"`
	EventsBroadcast   uint64 `json:"events_broadcast"`
	EventsDropped     uint64 `json:"events_dropped"`
	GapEventsEmitted  uint64 `json:"gap_events_emitted"`
	ReplayBuffered    int    `json:"replay_buffered"`
}

type SSEBroadcaster struct {
	sampler *V4Sampler
	store   *TelemetryStore
	bind    string
	cfg     SSEConfig

	gen string

	mu            sync.RWMutex
	seq           uint64
	nextSubID     uint64
	subs          map[uint64]*sseSubscriber
	replay        []sseMessage
	lastMicroKey  string
	lastMicroStat string
	lastOrganKey  string
	lastOrganStat string
	lastHealthSeq uint64

	totalConns    atomic.Uint64
	rejectedConns atomic.Uint64
	broadcastCnt  atomic.Uint64
	droppedCnt    atomic.Uint64
	gapCnt        atomic.Uint64

	started atomic.Bool
	stopCh  chan struct{}
	wg      sync.WaitGroup
}

func NewSSEBroadcaster(sampler *V4Sampler, store *TelemetryStore, bind string, cfg SSEConfig) *SSEBroadcaster {
	if cfg.MaxConns <= 0 {
		cfg.MaxConns = defaultSSEMaxConns
	}
	if cfg.QueueSize <= 0 {
		cfg.QueueSize = defaultSSEQueueSize
	}
	if cfg.ReplaySize <= 0 {
		cfg.ReplaySize = defaultSSEReplaySize
	}
	if cfg.BroadcastInterval <= 0 {
		cfg.BroadcastInterval = defaultSSEBroadcastInt
	}
	if cfg.SidecarInterval <= 0 {
		cfg.SidecarInterval = defaultSSESidecarInt
	}
	if cfg.HeartbeatInterval <= 0 {
		cfg.HeartbeatInterval = defaultSSEHeartbeatInt
	}
	if cfg.WriteDeadline <= 0 {
		cfg.WriteDeadline = defaultSSEWriteDeadline
	}
	return &SSEBroadcaster{
		sampler: sampler,
		store:   store,
		bind:    bind,
		cfg:     cfg,
		gen:     fmt.Sprintf("%x", time.Now().UTC().UnixNano()),
		subs:    make(map[uint64]*sseSubscriber),
		replay:  make([]sseMessage, 0, cfg.ReplaySize),
		stopCh:  make(chan struct{}),
	}
}

func (b *SSEBroadcaster) Start(ctx context.Context) {
	if !b.started.CompareAndSwap(false, true) {
		return
	}
	b.wg.Add(1)
	go func() {
		defer b.wg.Done()
		metricsTicker := time.NewTicker(b.cfg.BroadcastInterval)
		sidecarTicker := time.NewTicker(b.cfg.SidecarInterval)
		defer metricsTicker.Stop()
		defer sidecarTicker.Stop()
		for {
			select {
			case <-ctx.Done():
				b.closeAll()
				return
			case <-b.stopCh:
				b.closeAll()
				return
			case <-metricsTicker.C:
				b.publishTick(false)
			case <-sidecarTicker.C:
				b.publishTick(true)
			}
		}
	}()
}

func (b *SSEBroadcaster) Stop() {
	select {
	case <-b.stopCh:
	default:
		close(b.stopCh)
	}
	b.wg.Wait()
}

func (b *SSEBroadcaster) closeAll() {
	b.mu.Lock()
	for id, sub := range b.subs {
		close(sub.ch)
		delete(b.subs, id)
	}
	b.mu.Unlock()
}

func (b *SSEBroadcaster) Stats() SSEBroadcasterStats {
	b.mu.RLock()
	active := len(b.subs)
	replayLen := len(b.replay)
	b.mu.RUnlock()
	return SSEBroadcasterStats{
		Generation:        b.gen,
		ActiveConnections: active,
		MaxConnections:    b.cfg.MaxConns,
		TotalConnections:  b.totalConns.Load(),
		RejectedConns:     b.rejectedConns.Load(),
		EventsBroadcast:   b.broadcastCnt.Load(),
		EventsDropped:     b.droppedCnt.Load(),
		GapEventsEmitted:  b.gapCnt.Load(),
		ReplayBuffered:    replayLen,
	}
}

func (b *SSEBroadcaster) hasSubscribers() bool {
	b.mu.RLock()
	n := len(b.subs)
	b.mu.RUnlock()
	return n > 0
}

func (b *SSEBroadcaster) publishTick(includeSidecars bool) {
	if !b.hasSubscribers() {
		return
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	hosts := b.sampler.HostsSnapshot()
	inds := b.sampler.IndividualsSnapshot("all", "", "", "")

	// Publish compact metrics_delta per tick (reuses cached snapshots only; zero native work).
	deltaPayload := map[string]any{
		"wall_utc":    now,
		"hosts":       hosts,
		"individuals": inds,
	}
	b.Publish("metrics_delta", "", "", deltaPayload)

	b.lastHealthSeq++
	if includeSidecars || b.lastHealthSeq%3 == 0 {
		h := b.sampler.HealthSnapshot(b.bind)
		h["sse"] = b.Stats()
		b.Publish("health", "", "", h)
	}

	if includeSidecars {
		b.publishMicroscopeDelta(now)
		b.publishOrganDelta(now)
	}
}

func compactMicroscopeSummary(s MicroscopeSample) map[string]any {
	out := map[string]any{
		"run_id":        s.RunID,
		"host":          s.Host,
		"wall_utc":      s.WallUTC,
		"wall_epoch_ms": s.WallEpochMs,
		"lifetime_ms":   s.LifetimeMs,
		"traj_id":       s.TrajID,
	}
	if s.Raw != nil {
		// Never broadcast raw 256D vectors in SSE stream.
		for _, k := range []string{
			"schema", "sample_id", "act_id", "group_id", "role",
			"model_version", "h_version", "capture_status", "capture_reason", "in_silence",
			"active_law_weights", "material_parents", "history_truncated", "history_newest_first",
			"specific_evidence", "top3_anchors", "interpretation",
		} {
			if v, ok := s.Raw[k]; ok {
				out[k] = v
			}
		}
	}
	return out
}

func (b *SSEBroadcaster) sidecarFilesFingerprint(filename string) string {
	ids, err := discoverIndividualIDs(b.sampler.root)
	if err != nil {
		return ""
	}
	sort.Strings(ids)
	var sb strings.Builder
	for _, id := range ids {
		p := filepath.Join(b.sampler.root, id, filename)
		if info, serr := os.Stat(p); serr == nil && !info.IsDir() {
			sb.WriteString(id)
			sb.WriteByte(':')
			sb.WriteString(strconv.FormatInt(info.Size(), 10))
			sb.WriteByte(':')
			sb.WriteString(strconv.FormatInt(info.ModTime().UnixNano(), 10))
			sb.WriteByte(';')
		}
	}
	return sb.String()
}

func (b *SSEBroadcaster) publishMicroscopeDelta(now string) {
	// Skip full JSONL re-parse when no microscope file changed (mtime+size check).
	fp := b.sidecarFilesFingerprint("microscope_samples.jsonl")
	b.mu.RLock()
	prevStat := b.lastMicroStat
	b.mu.RUnlock()
	if fp == prevStat {
		return
	}
	b.mu.Lock()
	b.lastMicroStat = fp
	b.mu.Unlock()
	if fp == "" {
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	samples, _ := b.sampler.QueryMicroscope(ctx, MicroscopeFilter{Limit: 10})
	if len(samples) == 0 {
		return
	}
	top := samples[0]
	sampleID := ""
	if top.Raw != nil {
		sampleID = asExactString(top.Raw["sample_id"])
	}
	key := fmt.Sprintf("%s|%s|%d|%s|%s", top.Host, top.RunID, top.WallEpochMs, top.TrajID, sampleID)
	b.mu.RLock()
	prev := b.lastMicroKey
	b.mu.RUnlock()
	if key == prev {
		return
	}
	b.mu.Lock()
	b.lastMicroKey = key
	b.mu.Unlock()

	summaries := make([]map[string]any, 0, len(samples))
	for _, s := range samples {
		summaries = append(summaries, compactMicroscopeSummary(s))
	}
	b.Publish("microscope_sample", top.Host, top.RunID, map[string]any{
		"wall_utc": now,
		"count":    len(summaries),
		"samples":  summaries,
	})
}

func (b *SSEBroadcaster) publishOrganDelta(now string) {
	// Skip full JSONL re-parse when no organ_events file changed (mtime+size check).
	fp := b.sidecarFilesFingerprint("organ_events.jsonl")
	b.mu.RLock()
	prevStat := b.lastOrganStat
	b.mu.RUnlock()
	if fp == prevStat {
		return
	}
	b.mu.Lock()
	b.lastOrganStat = fp
	b.mu.Unlock()
	if fp == "" {
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	events, _, _ := b.sampler.QueryOrganEvents(ctx, OrganEventsFilter{Limit: 10, LocalOnly: true})
	if len(events) == 0 {
		return
	}
	top := events[0]
	key := fmt.Sprintf("%s|%s|%d|%s|%s", top.Host, top.RunID, top.WallEpochMs, top.EventID, top.Phase)
	b.mu.RLock()
	prev := b.lastOrganKey
	b.mu.RUnlock()
	if key == prev {
		return
	}
	b.mu.Lock()
	b.lastOrganKey = key
	b.mu.Unlock()

	// Never push derived diagnostic text or full raw event blobs over SSE by default.
	compact := make([]map[string]any, 0, len(events))
	for _, ev := range events {
		compact = append(compact, map[string]any{
			"run_id":                    ev.RunID,
			"host":                      ev.Host,
			"event_id":                  ev.EventID,
			"wall_utc":                  ev.WallUTC,
			"wall_epoch_ms":             ev.WallEpochMs,
			"lifetime_ms":               ev.LifetimeMs,
			"intent_id":                 ev.IntentID,
			"wait_generation":           ev.WaitGeneration,
			"phase":                     ev.Phase,
			"capability":                ev.Capability,
			"traj_id":                   ev.TrajID,
			"source_act_id":             ev.SourceActID,
			"result_act_ids":            ev.ResultActIDs,
			"group_id":                  ev.GroupID,
			"status":                    ev.Status,
			"latency_ms":                ev.LatencyMs,
			"state_revision":            ev.StateRevision,
			"model_profile_fingerprint": ev.ModelProfile,
			"reason":                    ev.Reason,
		})
	}
	b.Publish("organ_event", top.Host, top.RunID, map[string]any{
		"wall_utc": now,
		"count":    len(compact),
		"events":   compact,
	})
}

func (b *SSEBroadcaster) Publish(event, host, runID string, payload any) bool {
	data, err := json.Marshal(payload)
	if err != nil || len(data) > maxSSEEventPayloadBytes {
		b.droppedCnt.Add(1)
		return false
	}
	b.mu.Lock()
	b.seq++
	msg := sseMessage{
		ID:    fmt.Sprintf("%s:%d", b.gen, b.seq),
		Seq:   b.seq,
		Event: event,
		Data:  data,
		Host:  host,
		RunID: runID,
	}
	if len(b.replay) >= b.cfg.ReplaySize {
		copy(b.replay, b.replay[1:])
		b.replay[len(b.replay)-1] = msg
	} else {
		b.replay = append(b.replay, msg)
	}
	for _, sub := range b.subs {
		if !subMatches(sub, msg) {
			continue
		}
		select {
		case sub.ch <- msg:
		default:
			// Never block producer: drop stale message and flag subscriber for gap event.
			sub.dropped.Add(1)
			sub.needGap.Store(true)
			b.droppedCnt.Add(1)
		}
	}
	b.mu.Unlock()
	b.broadcastCnt.Add(1)
	return true
}

func subMatches(sub *sseSubscriber, msg sseMessage) bool {
	// Global snapshot/metrics_delta/health events are delivered to all (clients filter or display fleet context).
	if msg.Event == "metrics_delta" || msg.Event == "health" || msg.Event == "snapshot" || msg.Event == "gap" {
		return true
	}
	if sub.hostFilter != "" && msg.Host != "" && sub.hostFilter != msg.Host {
		return false
	}
	if sub.runFilter != "" && msg.RunID != "" && sub.runFilter != msg.RunID {
		return false
	}
	return true
}

func (b *SSEBroadcaster) buildSnapshot(hostFilter, runFilter string) ([]byte, error) {
	hosts := b.sampler.HostsSnapshot()
	if hostFilter != "" {
		filtered := make([]HostSnapshot, 0, len(hosts))
		for _, h := range hosts {
			if h.HostID == hostFilter {
				filtered = append(filtered, h)
			}
		}
		hosts = filtered
	}
	inds := b.sampler.IndividualsSnapshot("all", hostFilter, "", runFilter)
	health := b.sampler.HealthSnapshot(b.bind)
	health["sse"] = b.Stats()
	payload := map[string]any{
		"wall_utc":    time.Now().UTC().Format(time.RFC3339Nano),
		"generation":  b.gen,
		"host_filter": hostFilter,
		"run_filter":  runFilter,
		"health":      health,
		"hosts":       hosts,
		"individuals": inds,
	}
	return json.Marshal(payload)
}

func (b *SSEBroadcaster) replaySince(lastID string) (missed []sseMessage, gapReason string) {
	if lastID == "" {
		return nil, ""
	}
	parts := strings.SplitN(lastID, ":", 2)
	if len(parts) != 2 || parts[0] != b.gen {
		return nil, "server_generation_changed"
	}
	lastSeq, err := strconv.ParseUint(parts[1], 10, 64)
	if err != nil {
		return nil, "invalid_last_event_id"
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	if b.seq == lastSeq {
		return nil, ""
	}
	if len(b.replay) == 0 {
		return nil, "replay_buffer_empty"
	}
	oldest := b.replay[0].Seq
	if lastSeq+1 < oldest {
		return nil, "replay_evicted"
	}
	if lastSeq > b.seq {
		return nil, "sequence_ahead_of_server"
	}
	for _, m := range b.replay {
		if m.Seq > lastSeq {
			missed = append(missed, m)
		}
	}
	return missed, ""
}

func (b *SSEBroadcaster) writeFrame(w http.ResponseWriter, rc *http.ResponseController, flusher http.Flusher, id, event string, data []byte) error {
	if rc != nil {
		_ = rc.SetWriteDeadline(time.Now().Add(b.cfg.WriteDeadline))
	}
	var sb strings.Builder
	if id != "" {
		sb.WriteString("id: ")
		sb.WriteString(id)
		sb.WriteByte('\n')
	}
	if event != "" {
		sb.WriteString("event: ")
		sb.WriteString(event)
		sb.WriteByte('\n')
	}
	sb.WriteString("data: ")
	sb.Write(data)
	sb.WriteString("\n\n")
	if _, err := w.Write([]byte(sb.String())); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

func (b *SSEBroadcaster) writeHeartbeat(w http.ResponseWriter, rc *http.ResponseController, flusher http.Flusher) error {
	if rc != nil {
		_ = rc.SetWriteDeadline(time.Now().Add(b.cfg.WriteDeadline))
	}
	if _, err := w.Write([]byte(": keepalive\n\n")); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

func (b *SSEBroadcaster) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		writeAPIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "SSE endpoint is strictly read-only", nil)
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeAPIError(w, http.StatusInternalServerError, "streaming_unsupported", "HTTP streaming not supported by response writer", nil)
		return
	}

	hostFilter := strings.TrimSpace(r.URL.Query().Get("host"))
	runFilter := strings.TrimSpace(r.URL.Query().Get("run_id"))
	if runFilter == "" {
		runFilter = strings.TrimSpace(r.URL.Query().Get("run"))
	}
	if runFilter != "" {
		if err := validateIndividualID(runFilter); err != nil {
			writeAPIError(w, http.StatusBadRequest, "invalid_individual_id", err.Error(), nil)
			return
		}
	}

	b.mu.Lock()
	if len(b.subs) >= b.cfg.MaxConns {
		b.mu.Unlock()
		b.rejectedConns.Add(1)
		writeAPIError(w, http.StatusServiceUnavailable, "too_many_streams", fmt.Sprintf("SSE connection limit (%d) reached; retry or poll REST endpoints", b.cfg.MaxConns), nil)
		return
	}
	b.nextSubID++
	sub := &sseSubscriber{
		id:         b.nextSubID,
		hostFilter: hostFilter,
		runFilter:  runFilter,
		ch:         make(chan sseMessage, b.cfg.QueueSize),
	}
	b.subs[sub.id] = sub
	b.mu.Unlock()
	b.totalConns.Add(1)

	defer func() {
		b.mu.Lock()
		if cur, exists := b.subs[sub.id]; exists && cur == sub {
			delete(b.subs, sub.id)
		}
		b.mu.Unlock()
	}()

	// Explicitly NO permissive CORS header. Same-origin read-only stream.
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusOK)

	if r.Method == http.MethodHead {
		return
	}

	rc := http.NewResponseController(w)
	flusher.Flush()

	lastID := strings.TrimSpace(r.Header.Get("Last-Event-ID"))
	if lastID == "" {
		lastID = strings.TrimSpace(r.URL.Query().Get("last_event_id"))
	}

	// Send initial gap + snapshot or replay missed events.
	if lastID != "" {
		missed, gapReason := b.replaySince(lastID)
		if gapReason != "" {
			b.gapCnt.Add(1)
			gapData, _ := json.Marshal(map[string]any{
				"reason":     gapReason,
				"resync":     true,
				"generation": b.gen,
				"wall_utc":   time.Now().UTC().Format(time.RFC3339Nano),
			})
			if err := b.writeFrame(w, rc, flusher, "", "gap", gapData); err != nil {
				return
			}
			if snapData, err := b.buildSnapshot(hostFilter, runFilter); err == nil {
				b.mu.RLock()
				curID := fmt.Sprintf("%s:%d", b.gen, b.seq)
				b.mu.RUnlock()
				if err := b.writeFrame(w, rc, flusher, curID, "snapshot", snapData); err != nil {
					return
				}
			}
		} else {
			for _, m := range missed {
				if subMatches(sub, m) {
					if err := b.writeFrame(w, rc, flusher, m.ID, m.Event, m.Data); err != nil {
						return
					}
				}
			}
		}
	} else if snapData, err := b.buildSnapshot(hostFilter, runFilter); err == nil {
		b.mu.RLock()
		curID := fmt.Sprintf("%s:%d", b.gen, b.seq)
		b.mu.RUnlock()
		if err := b.writeFrame(w, rc, flusher, curID, "snapshot", snapData); err != nil {
			return
		}
	}

	hbTicker := time.NewTicker(b.cfg.HeartbeatInterval)
	defer hbTicker.Stop()

	for {
		select {
		case <-r.Context().Done():
			return
		case <-b.stopCh:
			return
		case <-hbTicker.C:
			if err := b.writeHeartbeat(w, rc, flusher); err != nil {
				return
			}
		case msg, ok := <-sub.ch:
			if !ok {
				return
			}
			if sub.needGap.Swap(false) {
				b.gapCnt.Add(1)
				dropped := sub.dropped.Swap(0)
				gapData, _ := json.Marshal(map[string]any{
					"reason":     "slow_subscriber_queue_overflow",
					"dropped":    dropped,
					"resync":     true,
					"generation": b.gen,
					"wall_utc":   time.Now().UTC().Format(time.RFC3339Nano),
				})
				if err := b.writeFrame(w, rc, flusher, "", "gap", gapData); err != nil {
					return
				}
			}
			if err := b.writeFrame(w, rc, flusher, msg.ID, msg.Event, msg.Data); err != nil {
				return
			}
		}
	}
}
