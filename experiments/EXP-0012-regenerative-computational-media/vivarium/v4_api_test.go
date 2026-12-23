package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func setupTestV4API(t *testing.T, peers []PeerConfig) (string, *V4Sampler, *TelemetryStore, http.Handler) {
	t.Helper()
	root := t.TempDir()
	store, err := NewTelemetryStore(StoreConfig{
		Dir:                filepath.Join(root, "_v4_api_history"),
		Retention:          6 * time.Hour,
		MaxRingBytes:       16 * 1024 * 1024,
		ChunkRotateSamples: 50,
		MaxDiskBytes:       32 * 1024 * 1024,
	})
	if err != nil {
		t.Fatalf("NewTelemetryStore: %v", err)
	}
	sampler := NewV4Sampler(root, "x299-test", 2*time.Second, 5*time.Second, store, peers)
	// Populate host snapshot synchronously without running background ticker in unit tests.
	sampler.sampleOnce(context.Background())

	cfg := V4APIConfig{
		Bind:           "127.0.0.1:0",
		HostID:         "x299-test",
		SampleInterval: 2 * time.Second,
		History:        6 * time.Hour,
		StaleAfter:     5 * time.Second,
	}
	return root, sampler, store, NewV4APIHandler(sampler, store, cfg)
}

func doReq(handler http.Handler, method, target string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, target, nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	return rec
}

func writeTestIndividual(t *testing.T, root, id, state, backend string, writeV4Latest bool) {
	t.Helper()
	indDir := filepath.Join(root, id)
	if err := os.MkdirAll(filepath.Join(indDir, "checkpoints"), 0o755); err != nil {
		t.Fatal(err)
	}
	meta := Meta{
		SchemaVersion:    SchemaVersion,
		IndividualID:     id,
		RootID:           id,
		SubstrateName:    "CONTINUUM_V4",
		SubstrateVersion: "4.0",
		BinaryPath:       "/bin/true",
		Backend:          backend,
		Host:             "x299-test",
		CreatedUTC:       utcNowISO(),
		Role:             "experimental",
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "meta.json"), meta); err != nil {
		t.Fatal(err)
	}
	tick := uint64(42)
	ok := true
	st := Status{
		SchemaVersion:    SchemaVersion,
		IndividualID:     id,
		Host:             "x299-test",
		State:            state,
		LastHeartbeatUTC: utcNowISO(),
		Tick:             &tick,
		FiniteOK:         &ok,
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "status.json"), st); err != nil {
		t.Fatal(err)
	}
	if writeV4Latest {
		latest := map[string]any{
			"wall_utc":          utcNowISO(),
			"lifetime_ms":       12345,
			"tick":              42,
			"finite_ok":         true,
			"backend":           backend,
			"law_profile":       "P2a+T1+F1",
			"batch_ms":          3.5,
			"occurrences_total": 128,
		}
		if err := writeJSONAtomic(filepath.Join(indDir, "v4_telemetry_latest.json"), latest); err != nil {
			t.Fatal(err)
		}
	} else {
		lr := TelemetryRow{
			WallUTC:        utcNowISO(),
			WallElapsedSec: 9.2,
			Tick:           19,
			MeanAct:        0.25,
			MaxAbsAct:      0.9,
			QuietFrac:      0.1,
			FiniteOK:       true,
			WeightNorm:     1.2,
			ActiveLaw:      "P1+T0",
		}
		ts := TelemetrySummary{
			SchemaVersion: "2.0",
			UpdatedUTC:    lr.WallUTC,
			TotalPushed:   19,
			TotalFlushed:  19,
			LastRecord:    &lr,
		}
		if err := writeJSONAtomic(filepath.Join(indDir, "telemetry_summary.json"), ts); err != nil {
			t.Fatal(err)
		}
	}
}

func TestV4APIRoutesAndReadOnlyEnforcement(t *testing.T) {
	root, sampler, _, h := setupTestV4API(t, nil)
	writeTestIndividual(t, root, "run-cuda-1", "running", "cuda", true)
	writeTestIndividual(t, root, "run-cpu-old", "stopped", "cpu", false)
	sampler.sampleOnce(context.Background())

	// All required GET routes return 200 JSON.
	for _, path := range []string{
		"/api/v1/health",
		"/api/v1/hosts",
		"/api/v1/individuals",
		"/api/v1/individuals/run-cuda-1",
		"/api/v1/individuals/run-cpu-old",
		"/api/v1/metrics/catalog",
		"/api/v1/telemetry/latest",
		"/api/v1/telemetry/history",
	} {
		rec := doReq(h, http.MethodGet, path)
		if rec.Code != http.StatusOK {
			t.Fatalf("GET %s returned %d: %s", path, rec.Code, rec.Body.String())
		}
		if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
			t.Fatalf("GET %s unexpected content-type %q", path, ct)
		}
		if !json.Valid(rec.Body.Bytes()) {
			t.Fatalf("GET %s returned invalid JSON", path)
		}
	}

	// Verify /api/control, /, /ui are NOT mounted.
	for _, unmounted := range []string{"/api/control", "/", "/ui", "/api/v1/control"} {
		rec := doReq(h, http.MethodGet, unmounted)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("GET %s expected 404, got %d", unmounted, rec.Code)
		}
	}

	// Verify POST/PUT/PATCH/DELETE return 405 with typed JSON error.
	for _, method := range []string{http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete} {
		rec := doReq(h, method, "/api/control")
		if rec.Code != http.StatusMethodNotAllowed {
			t.Fatalf("%s /api/control expected 405, got %d", method, rec.Code)
		}
		var env apiErrorEnvelope
		if err := json.Unmarshal(rec.Body.Bytes(), &env); err != nil || env.Error.Code != "method_not_allowed" {
			t.Fatalf("%s /api/control unexpected error body: %s", method, rec.Body.String())
		}
	}

	// Oversized path (414) and oversized query (413).
	longPath := "/api/v1/" + strings.Repeat("a", v4APIMaxPathBytes+10)
	if rec := doReq(h, http.MethodGet, longPath); rec.Code != http.StatusRequestURITooLong {
		t.Fatalf("oversized path expected 414, got %d", rec.Code)
	}
	longQuery := "/api/v1/telemetry/history?metric=" + strings.Repeat("m", v4APIMaxQueryBytes+10)
	if rec := doReq(h, http.MethodGet, longQuery); rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized query expected 413, got %d", rec.Code)
	}

	// Individual filters.
	rec := doReq(h, http.MethodGet, "/api/v1/individuals?state=stopped&backend=cpu")
	if rec.Code != http.StatusOK {
		t.Fatalf("filtered individuals failed: %d", rec.Code)
	}
	var indResp struct {
		Count       int                `json:"count"`
		Individuals []IndividualRecord `json:"individuals"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &indResp); err != nil {
		t.Fatal(err)
	}
	if indResp.Count != 1 || indResp.Individuals[0].IndividualID != "run-cpu-old" {
		t.Fatalf("unexpected filtered individuals: %+v", indResp)
	}
}

func TestV4APITelemetryFiltersPaginationAndSanitization(t *testing.T) {
	_, _, store, h := setupTestV4API(t, nil)

	nowMs := time.Now().UTC().UnixMilli()
	baseMs := nowMs - 60_000
	nanVal := math.NaN()
	infVal := math.Inf(1)

	var batch []MetricSample
	for i := 0; i < 12; i++ {
		ts := baseMs + int64(i*2000)
		v := float64(10 + i)
		lm := int64(i * 500)
		batch = append(batch, MetricSample{
			WallEpochMs: ts,
			LifetimeMs:  &lm,
			Scope:       "individual",
			Host:        "x299-test",
			Device:      "cuda:0",
			RunID:       "run-a",
			Metric:      "batch_ms",
			Value:       &v,
			Unit:        "ms",
			Kind:        "gauge",
		})
	}
	// Inject NaN, Inf, and stale sample.
	staleMs := nowMs - 120_000
	batch = append(batch,
		MetricSample{WallEpochMs: staleMs, Scope: "device", Host: "x299-test", Device: "cuda:9", Metric: "gpu_temp_c", Value: &nanVal, Unit: "celsius"},
		MetricSample{WallEpochMs: staleMs, Scope: "device", Host: "x299-test", Device: "cuda:8", Metric: "gpu_power_watts", Value: &infVal, Unit: "watts"},
	)
	store.Append(batch)

	// Check latest sanitization & stale flag.
	rec := doReq(h, http.MethodGet, "/api/v1/telemetry/latest?device=cuda:9&metric=gpu_temp_c")
	if rec.Code != http.StatusOK {
		t.Fatalf("latest failed: %d", rec.Code)
	}
	var latResp struct {
		Samples []MetricSample `json:"samples"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &latResp); err != nil {
		t.Fatal(err)
	}
	if len(latResp.Samples) != 1 {
		t.Fatalf("expected 1 sample, got %d", len(latResp.Samples))
	}
	s := latResp.Samples[0]
	if s.Value != nil || s.MissingReason != "non_finite" || !s.Stale {
		t.Fatalf("expected null+non_finite+stale, got %+v", s)
	}

	// Pagination across 12 samples with limit=5.
	var seen int
	cursor := ""
	for page := 0; page < 5; page++ {
		target := fmt.Sprintf("/api/v1/telemetry/history?run=run-a&metric=batch_ms&limit=5&last_sec=300")
		if cursor != "" {
			target += "&cursor=" + cursor
		}
		r := doReq(h, http.MethodGet, target)
		if r.Code != http.StatusOK {
			t.Fatalf("history page %d failed %d: %s", page, r.Code, r.Body.String())
		}
		var hr HistoryResult
		if err := json.Unmarshal(r.Body.Bytes(), &hr); err != nil {
			t.Fatal(err)
		}
		seen += hr.Returned
		if !hr.HasMore {
			break
		}
		cursor = hr.NextCursor
	}
	if seen != 12 {
		t.Fatalf("expected 12 paginated samples, got %d", seen)
	}

	// Downsampled bucket_sec query.
	r := doReq(h, http.MethodGet, fmt.Sprintf("/api/v1/telemetry/history?run=run-a&metric=batch_ms&from=%d&to=%d&bucket_sec=10", baseMs, nowMs))
	if r.Code != http.StatusOK {
		t.Fatalf("bucket query failed %d: %s", r.Code, r.Body.String())
	}
	var br HistoryResult
	if err := json.Unmarshal(r.Body.Bytes(), &br); err != nil {
		t.Fatal(err)
	}
	if !br.Downsampled || len(br.Buckets) == 0 {
		t.Fatalf("expected downsampled buckets, got %+v", br)
	}

	// Invalid cursor -> 400.
	if bad := doReq(h, http.MethodGet, "/api/v1/telemetry/history?cursor=!!!notbase64!!!"); bad.Code != http.StatusBadRequest {
		t.Fatalf("invalid cursor expected 400, got %d", bad.Code)
	}
	// Invalid from > to -> 400.
	if bad := doReq(h, http.MethodGet, "/api/v1/telemetry/history?from=2000000000&to=1000000000"); bad.Code != http.StatusBadRequest {
		t.Fatalf("from>to expected 400, got %d", bad.Code)
	}
}

func TestV4StoreGzipHistorySurvivesRestart(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "_v4_api_history")
	store1, err := NewTelemetryStore(StoreConfig{
		Dir:                dir,
		Retention:          6 * time.Hour,
		ChunkRotateSamples: 100,
	})
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Now().UTC().Add(-2 * time.Minute).UnixMilli()
	var rows []MetricSample
	for i := 0; i < 10; i++ {
		v := float64(i) * 1.5
		rows = append(rows, MetricSample{
			WallEpochMs: t0 + int64(i*1000),
			Scope:       "individual",
			Host:        "m5",
			RunID:       "stopped-run-42",
			Metric:      "batch_ms",
			Value:       &v,
			Unit:        "ms",
			Kind:        "gauge",
		})
	}
	store1.Append(rows)
	if err := store1.Flush(); err != nil {
		t.Fatalf("flush: %v", err)
	}

	// Simulate service restart: reopen store from same dir.
	store2, err := NewTelemetryStore(StoreConfig{
		Dir:       dir,
		Retention: 6 * time.Hour,
	})
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	res, err := store2.Query(HistoryFilter{
		RunID:   "stopped-run-42",
		Metrics: map[string]bool{"batch_ms": true},
		Limit:   50,
	})
	if err != nil {
		t.Fatalf("query after restart: %v", err)
	}
	if !res.Retention.DiskRead || res.TotalMatch != 10 {
		t.Fatalf("expected 10 disk-backed samples after restart, got disk_read=%v total=%d", res.Retention.DiskRead, res.TotalMatch)
	}
}

func TestV4UnreachablePeerNonBlocking(t *testing.T) {
	// Closed local port simulates unreachable peer.
	peers := []PeerConfig{{Name: "deadpeer", URL: "http://127.0.0.1:1"}}
	_, sampler, _, h := setupTestV4API(t, peers)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sampler.pollPeersAsync(ctx)

	start := time.Now()
	rec := doReq(h, http.MethodGet, "/api/v1/health")
	elapsed := time.Since(start)
	if rec.Code != http.StatusOK {
		t.Fatalf("health returned %d", rec.Code)
	}
	if elapsed > 250*time.Millisecond {
		t.Fatalf("health blocked on unreachable peer: %v", elapsed)
	}
}

func TestV4APIConcurrentRaceSafety(t *testing.T) {
	root, sampler, store, h := setupTestV4API(t, nil)
	writeTestIndividual(t, root, "race-run", "running", "cpu", true)

	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				v := float64(id*100 + j)
				store.Append([]MetricSample{{
					WallEpochMs: time.Now().UTC().UnixMilli(),
					Scope:       "individual",
					Host:        "x299-test",
					RunID:       "race-run",
					Metric:      "batch_ms",
					Value:       &v,
				}})
				_ = doReq(h, http.MethodGet, "/api/v1/health")
				_ = doReq(h, http.MethodGet, "/api/v1/hosts")
				_ = doReq(h, http.MethodGet, "/api/v1/individuals")
				_ = doReq(h, http.MethodGet, "/api/v1/telemetry/latest?run=race-run")
				_ = doReq(h, http.MethodGet, "/api/v1/telemetry/history?run=race-run&limit=10")
			}
		}(i)
	}
	sampler.sampleOnce(context.Background())
	wg.Wait()
}

func TestV4APIS23MetricsAndHostIDAlignment(t *testing.T) {
	root, sampler, _, h := setupTestV4API(t, nil)
	indDir := filepath.Join(root, "run-s23-m5")
	if err := os.MkdirAll(indDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// meta/status have OS hostname "mac.lan", while v4_telemetry_latest.json sets logical host_id "m5".
	if err := writeJSONAtomic(filepath.Join(indDir, "meta.json"), Meta{
		SchemaVersion: SchemaVersion, IndividualID: "run-s23-m5", RootID: "run-s23-m5",
		SubstrateName: "CONTINUUM_V4", Backend: "metal", Host: "mac.lan", CreatedUTC: utcNowISO(), Role: "experimental",
	}); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "status.json"), Status{
		SchemaVersion: SchemaVersion, IndividualID: "run-s23-m5", Host: "mac.lan", State: "running", LastHeartbeatUTC: utcNowISO(),
	}); err != nil {
		t.Fatal(err)
	}
	latest := map[string]any{
		"wall_utc":           utcNowISO(),
		"lifetime_ms":        90000,
		"tick":               500,
		"finite_ok":          true,
		"backend":            "metal",
		"host_id":            "m5",
		"p0_cos_error":       0.42,
		"p1_cos_error":       0.21,
		"p2_cos_error":       0.14,
		"p2_model_version":   3,
		"h1_dim":             16,
		"a3_bridges":         7,
		"d1_entries":         12,
		"ckpt_count":         2,
		"ckpt_bytes_written": 204800,
		"law_shadow_evals":   5,
		"slab_demotions":     4,
		"slab_reclaims":      3,
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "v4_telemetry_latest.json"), latest); err != nil {
		t.Fatal(err)
	}
	sampler.sampleOnce(context.Background())

	rec := doReq(h, http.MethodGet, "/api/v1/telemetry/latest?host=m5&run=run-s23-m5&metric=p2_cos_error,p2_model_version,a3_bridges,slab_demotions")
	if rec.Code != http.StatusOK {
		t.Fatalf("latest s23 failed: %d %s", rec.Code, rec.Body.String())
	}
	var latResp struct {
		Count   int            `json:"count"`
		Samples []MetricSample `json:"samples"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &latResp); err != nil {
		t.Fatal(err)
	}
	if latResp.Count != 4 {
		t.Fatalf("expected 4 aligned S2/S3 metrics under host=m5, got %d: %+v", latResp.Count, latResp.Samples)
	}

	catRec := doReq(h, http.MethodGet, "/api/v1/metrics/catalog")
	var catResp struct {
		Metrics []MetricCatalogEntry `json:"metrics"`
	}
	if err := json.Unmarshal(catRec.Body.Bytes(), &catResp); err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, m := range catResp.Metrics {
		seen[m.Metric] = true
	}
	for _, want := range []string{
		"p0_cos_error", "p1_cos_error", "p2_cos_error", "p2_model_version",
		"h1_dim", "a3_bridges", "d1_entries", "ckpt_count", "ckpt_bytes_written",
		"ckpt_skipped_count", "ckpt_last_skip_reason",
		"backend_emitted_candidates", "invalid_identity_discards",
		"stale_async_discards", "commit_append_failures",
		"alt_cap_discards", "shadow_batches_skipped",
		"law_shadow_evals", "slab_demotions", "slab_reclaims",
		"organ_queries_dispatched", "organ_waits_resumed", "organ_timeouts",
		"g_internal_triggers", "e0_attempts", "e0_withheld",
		"action_effects_observed", "fm_pred_err",
		// Campaign 01 metrics
		"submitted_items", "evaluated_candidates", "committed_primary", "committed_alt",
		"discarded_total", "parked_count", "ready_queue_depth",
		"batch_size_p50", "batch_size_p95", "batch_size_max",
		"host_prep_ms", "h2d_ms", "h2d_bytes", "kernel_ms", "d2h_ms", "d2h_bytes",
		"poll_wait_ms", "publish_index_ms", "learn_ms", "organ_wait_ms",
		"no_ready_work_ms", "stall_ms",
		"active_law_profile", "law_profile_rev", "law_ramp_state", "law_ramp_progress",
		"law_ramp_rollback_count", "law_ramp_batches_influenced", "law_ramp_items_influenced",
		"m6_mod_batches_influenced", "m6_mod_items_influenced",
		"ckpt_failure_count", "ckpt_last_failure_reason", "ckpt_write_rate_bps",
		"ckpt_daily_cap_bytes", "ckpt_available_credits_bytes", "ckpt_used_prev_fallback",
		// Campaign 01 PI-closure metrics
		"sample_store_count", "sample_store_accepted_count", "sample_store_evictions",
		"learner_fits_accepted", "learner_fits_rejected",
		"effective_world_split", "effective_n_tracks",
		"restore_transition_applied", "restore_prev_world_split",
		"restore_drained_pending_packets", "restore_transition_release_seq",
		"learning_frozen", "rolling_window_batches", "batch_size_whole_run_max",
	} {
		if !seen[want] {
			t.Fatalf("metric %q missing from catalog", want)
		}
	}
	if len(catResp.Metrics) != 144 {
		t.Fatalf("expected 144 cataloged metrics, got %d", len(catResp.Metrics))
	}
}
