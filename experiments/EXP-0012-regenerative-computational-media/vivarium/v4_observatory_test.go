package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestV4ObservatoryStaticAndSecurityHeaders(t *testing.T) {
	_, _, _, apiHandler := setupTestV4API(t, nil)

	// Default API-only mode still returns 404 on "/"
	if rec := doReq(apiHandler, http.MethodGet, "/"); rec.Code != http.StatusNotFound {
		t.Fatalf("default api-only GET / expected 404, got %d", rec.Code)
	}

	obsHandler, err := NewObservatoryHandler(apiHandler)
	if err != nil {
		t.Fatalf("NewObservatoryHandler: %v", err)
	}

	// GET / serves index.html with strict CSP and security headers
	rec := doReq(obsHandler, http.MethodGet, "/")
	if rec.Code != http.StatusOK {
		t.Fatalf("GET / expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, "text/html") {
		t.Fatalf("GET / unexpected content-type %q", ct)
	}
	csp := rec.Header().Get("Content-Security-Policy")
	if !strings.Contains(csp, "default-src 'self'") || !strings.Contains(csp, "script-src 'self'") || strings.Contains(csp, "unsafe-eval") {
		t.Fatalf("unexpected CSP header: %q", csp)
	}
	if strings.Contains(strings.Split(csp, "style-src")[0], "unsafe-inline") {
		t.Fatalf("script-src must not permit unsafe-inline: %q", csp)
	}
	if rec.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("missing nosniff")
	}
	if rec.Header().Get("X-Frame-Options") != "DENY" {
		t.Fatalf("missing X-Frame-Options: DENY")
	}
	if rec.Header().Get("Access-Control-Allow-Origin") != "" {
		t.Fatalf("must not emit permissive CORS header")
	}

	// HEAD / succeeds with empty body
	hrec := doReq(obsHandler, http.MethodHead, "/")
	if hrec.Code != http.StatusOK || hrec.Body.Len() != 0 {
		t.Fatalf("HEAD / expected 200 empty body, got %d len=%d", hrec.Code, hrec.Body.Len())
	}

	// Mutations rejected with 405 on both static and API routes
	for _, m := range []string{http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete} {
		for _, p := range []string{"/", "/api/v1/health", "/api/v1/organ/events", "/api/v1/events"} {
			mr := doReq(obsHandler, m, p)
			if mr.Code != http.StatusMethodNotAllowed {
				t.Fatalf("%s %s expected 405, got %d", m, p, mr.Code)
			}
			if mr.Header().Get("Allow") != "GET, HEAD" {
				t.Fatalf("%s %s expected Allow: GET, HEAD, got %q", m, p, mr.Header().Get("Allow"))
			}
		}
	}

	// Traversal and encoded separators rejected
	for _, bad := range []string{
		"/../etc/passwd",
		"/assets/../../go.mod",
		"/%2e%2e/etc/passwd",
		"/assets%2findex.js",
		"/assets\\foo.js",
		"/.env",
	} {
		br := doReq(obsHandler, http.MethodGet, bad)
		if br.Code != http.StatusBadRequest && br.Code != http.StatusNotFound {
			t.Fatalf("GET %s expected 400/404, got %d", bad, br.Code)
		}
	}

	// /api/* still forwarded properly through observatory wrapper
	apiRec := doReq(obsHandler, http.MethodGet, "/api/v1/health")
	if apiRec.Code != http.StatusOK || !json.Valid(apiRec.Body.Bytes()) {
		t.Fatalf("GET /api/v1/health via observatory failed: %d %s", apiRec.Code, apiRec.Body.String())
	}
}

func TestV4OrganEventsReaderFiltersRotationAndDiagnostics(t *testing.T) {
	root, sampler, _, h := setupTestV4API(t, nil)
	runID := "ind-organ-1"
	indDir := filepath.Join(root, runID)
	if err := os.MkdirAll(indDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeTestIndividual(t, root, runID, "running", "cpu", true)

	// Write primary + rotated .jsonl.1 including duplicate, corrupt, trailing partial, and diagnostic_text
	primary := strings.Join([]string{
		`{"schema":1,"event_id":"ev:2","wall_epoch_ms":1700000002000,"lifetime_ms":2000,"host":"x299-test","run_id":"ind-organ-1","lineage_id":"lin-a","intent_id":"1:10","wait_generation":"1","phase":"resume","capability":"semantic_external","traj_id":"1:5","source_act_id":"1:9","result_act_ids":["1:11","1:12"],"group_id":"1:3","status":"OK","latency_ms":125.5,"state_revision":"4","provenance":"derived_shared","diagnostic_text":"external diagnostic note"}`,
		`{"schema":1,"event_id":"ev:2","wall_epoch_ms":1700000002000,"phase":"resume","intent_id":"1:10","wait_generation":"1","status":"OK"}`, // duplicate
		`{not valid json`,
		`{"schema":1,"event_id":"ev:partial"`, // trailing partial without newline
	}, "\n")
	if err := os.WriteFile(filepath.Join(indDir, "organ_events.jsonl"), []byte(primary), 0o644); err != nil {
		t.Fatal(err)
	}
	rot1 := `{"schema":1,"event_id":"ev:1","wall_epoch_ms":1700000001000,"lifetime_ms":1000,"host":"x299-test","run_id":"ind-organ-1","intent_id":"1:10","wait_generation":"1","phase":"dispatch","capability":"semantic_external","traj_id":"1:5","source_act_id":"1:9","status":"PENDING","provenance":"native"}` + "\n"
	if err := os.WriteFile(filepath.Join(indDir, "organ_events.jsonl.1"), []byte(rot1), 0o644); err != nil {
		t.Fatal(err)
	}
	sampler.sampleOnce(context.Background())

	// Default query strips diagnostic_text and reads both primary and .jsonl.1
	rec := doReq(h, http.MethodGet, "/api/v1/organ/events?run_id=ind-organ-1&intent_id=1:10")
	if rec.Code != http.StatusOK {
		t.Fatalf("organ events failed: %d %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Count    int                 `json:"count"`
		Events   []OrganEventRecord  `json:"events"`
		Coverage OrganEventsCoverage `json:"coverage"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.Count != 2 {
		t.Fatalf("expected 2 deduped events across primary+.jsonl.1, got %d (%+v)", resp.Count, resp.Events)
	}
	if resp.Coverage.FilesRead != 2 || resp.Coverage.DuplicateEventIDs != 1 || resp.Coverage.CorruptLines != 1 || resp.Coverage.PartialLines != 1 {
		t.Fatalf("unexpected coverage diagnostics: %+v", resp.Coverage)
	}
	if resp.Events[0].DiagnosticText != "" || resp.Events[0].Event["diagnostic_text"] != nil {
		t.Fatalf("diagnostic_text must be stripped by default: %+v", resp.Events[0])
	}
	if resp.Events[0].WaitGeneration != "1" || len(resp.Events[0].ResultActIDs) != 2 || resp.Events[0].LineageID != "lin-a" {
		t.Fatalf("unexpected parsed event fields: %+v", resp.Events[0])
	}

	// Opt-in include_diagnostic=1 returns diagnostic separately labeled
	drec := doReq(h, http.MethodGet, "/api/v1/organ/events?run_id=ind-organ-1&phase=resume&include_diagnostic=1")
	if drec.Code != http.StatusOK {
		t.Fatalf("include_diagnostic query failed: %d", drec.Code)
	}
	var dresp struct {
		Count  int                `json:"count"`
		Events []OrganEventRecord `json:"events"`
	}
	if err := json.Unmarshal(drec.Body.Bytes(), &dresp); err != nil {
		t.Fatal(err)
	}
	if dresp.Count != 1 || dresp.Events[0].DiagnosticText != "external diagnostic note" || dresp.Events[0].DiagnosticLabel == "" {
		t.Fatalf("expected labeled diagnostic text, got %+v", dresp.Events)
	}

	// Invalid filters rejected with 400
	if bad := doReq(h, http.MethodGet, "/api/v1/organ/events?from=2000&to=1000"); bad.Code != http.StatusBadRequest {
		t.Fatalf("from>to expected 400, got %d", bad.Code)
	}
	if bad := doReq(h, http.MethodGet, "/api/v1/organ/events?limit=0"); bad.Code != http.StatusBadRequest {
		t.Fatalf("limit=0 expected 400, got %d", bad.Code)
	}
}

func TestV4OrganEventsPeerCyclePrevention(t *testing.T) {
	var hits int
	var mu sync.Mutex
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/organ/events" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"hosts":[],"individuals":[]}`))
			return
		}
		mu.Lock()
		hits++
		mu.Unlock()
		if r.URL.Query().Get("_local") != "1" {
			t.Errorf("expected _local=1 forwarded to peer to prevent cycles")
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"count":1,"events":[{"run_id":"p1","host":"peer-a","event_id":"pe:1","wall_epoch_ms":1700000005000,"phase":"dispatch","status":"PENDING","event":{}}]}`))
	}))
	defer srv.Close()

	_, _, _, h := setupTestV4API(t, []PeerConfig{{Name: "peer-a", URL: srv.URL}})
	rec := doReq(h, http.MethodGet, "/api/v1/organ/events?limit=10")
	if rec.Code != http.StatusOK {
		t.Fatalf("federated organ events failed: %d", rec.Code)
	}
	mu.Lock()
	defer mu.Unlock()
	if hits != 1 {
		t.Fatalf("expected 1 peer hit, got %d", hits)
	}

	// When called with _local=1, must NOT fan out to peers
	recLocal := doReq(h, http.MethodGet, "/api/v1/organ/events?_local=1&limit=10")
	if recLocal.Code != http.StatusOK {
		t.Fatalf("local organ events failed: %d", recLocal.Code)
	}
	if hits != 1 {
		t.Fatalf("expected no peer fanout when _local=1, got %d hits", hits)
	}
}

func TestV4SSEBroadcasterReconnectGapSlowSubscriberAndLimits(t *testing.T) {
	_, sampler, store, _ := setupTestV4API(t, nil)
	sse := NewSSEBroadcaster(sampler, store, "127.0.0.1:0", SSEConfig{
		MaxConns:          2,
		QueueSize:         2,
		ReplaySize:        4,
		BroadcastInterval: 50 * time.Millisecond,
		SidecarInterval:   200 * time.Millisecond,
		HeartbeatInterval: 40 * time.Millisecond,
		WriteDeadline:     2 * time.Second,
	})
	h := NewV4APIHandler(sampler, store, V4APIConfig{
		Bind:           "127.0.0.1:0",
		HostID:         "x299-test",
		SampleInterval: 2 * time.Second,
		StaleAfter:     5 * time.Second,
		SSE:            sse,
	})

	srv := httptest.NewServer(h)
	defer srv.Close()

	// 1. Live connect receives snapshot event with monotonic ID and no CORS header.
	ctx1, cancel1 := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel1()
	req1, _ := http.NewRequestWithContext(ctx1, http.MethodGet, srv.URL+"/api/v1/events", nil)
	resp1, err := http.DefaultClient.Do(req1)
	if err != nil {
		t.Fatalf("SSE connect failed: %v", err)
	}
	defer resp1.Body.Close()
	if ct := resp1.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("unexpected SSE content-type %q", ct)
	}
	if resp1.Header.Get("Access-Control-Allow-Origin") != "" {
		t.Fatalf("SSE must not send permissive CORS header")
	}
	sc1 := bufio.NewScanner(resp1.Body)
	var firstEvent, firstID string
	for sc1.Scan() {
		line := sc1.Text()
		if strings.HasPrefix(line, "id: ") {
			firstID = strings.TrimPrefix(line, "id: ")
		}
		if strings.HasPrefix(line, "event: ") {
			firstEvent = strings.TrimPrefix(line, "event: ")
		}
		if line == "" && firstEvent != "" {
			break
		}
	}
	if firstEvent != "snapshot" || firstID == "" {
		t.Fatalf("expected initial snapshot with id, got event=%q id=%q", firstEvent, firstID)
	}

	// 2. Second stream hits cap; third is rejected with 503.
	ctx2, cancel2 := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel2()
	req2, _ := http.NewRequestWithContext(ctx2, http.MethodGet, srv.URL+"/api/v1/events", nil)
	resp2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatalf("second SSE connect failed: %v", err)
	}
	defer resp2.Body.Close()

	// Wait briefly until both active connections are registered.
	deadline := time.Now().Add(500 * time.Millisecond)
	for sse.Stats().ActiveConnections < 2 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	resp3, err := http.Get(srv.URL + "/api/v1/events")
	if err != nil {
		t.Fatalf("third SSE request error: %v", err)
	}
	_ = resp3.Body.Close()
	if resp3.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 on exceeding MaxConns=2, got %d", resp3.StatusCode)
	}

	// 3. Slow subscriber queue overflow never blocks producer; emits dropped count & gap flag.
	for i := 0; i < 10; i++ {
		ok := sse.Publish("metrics_delta", "x299-test", "r1", map[string]any{"n": i})
		if !ok {
			t.Fatalf("Publish %d failed unexpectedly", i)
		}
	}
	stats := sse.Stats()
	if stats.EventsDropped == 0 {
		t.Fatalf("expected slow subscriber drops to be recorded when QueueSize=2 and 10 events published")
	}

	// Close conn1 & conn2 so reconnect can succeed.
	cancel1()
	cancel2()
	deadline = time.Now().Add(500 * time.Millisecond)
	for sse.Stats().ActiveConnections > 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}

	// 4. Reconnect with evicted Last-Event-ID emits event: gap followed by snapshot.
	ctx4, cancel4 := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel4()
	staleID := fmt.Sprintf("%s:0", sse.gen)
	req4, _ := http.NewRequestWithContext(ctx4, http.MethodGet, srv.URL+"/api/v1/events", nil)
	req4.Header.Set("Last-Event-ID", staleID)
	resp4, err := http.DefaultClient.Do(req4)
	if err != nil {
		t.Fatalf("SSE reconnect failed: %v", err)
	}
	defer resp4.Body.Close()
	sc4 := bufio.NewScanner(resp4.Body)
	var seenGap, seenSnap bool
	for i := 0; i < 12 && sc4.Scan(); i++ {
		line := sc4.Text()
		if line == "event: gap" {
			seenGap = true
		}
		if line == "event: snapshot" {
			seenSnap = true
			break
		}
	}
	if !seenGap || !seenSnap {
		t.Fatalf("expected gap+snapshot on evicted Last-Event-ID, got gap=%v snap=%v", seenGap, seenSnap)
	}
}

func TestV4APICkptSkipTelemetryExposure(t *testing.T) {
	root, sampler, _, h := setupTestV4API(t, nil)
	indDir := filepath.Join(root, "run-ckpt-skip")
	if err := os.MkdirAll(indDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "meta.json"), Meta{
		SchemaVersion: SchemaVersion, IndividualID: "run-ckpt-skip", RootID: "run-ckpt-skip",
		SubstrateName: "CONTINUUM_V4", Backend: "cpu", Host: "x299-test", CreatedUTC: utcNowISO(), Role: "experimental",
	}); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "status.json"), Status{
		SchemaVersion: SchemaVersion, IndividualID: "run-ckpt-skip", Host: "x299-test", State: "running", LastHeartbeatUTC: utcNowISO(),
	}); err != nil {
		t.Fatal(err)
	}
	latest := map[string]any{
		"wall_utc":              utcNowISO(),
		"lifetime_ms":           12000,
		"tick":                  150,
		"finite_ok":             true,
		"backend":               "cpu",
		"host_id":               "x299-test",
		"committed_occurrences": 42,
		"ckpt_count":            0,
		"ckpt_skipped_count":    2,
		"ckpt_last_skip_reason": "checkpoint write-credit budget exhausted",
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "v4_telemetry_latest.json"), latest); err != nil {
		t.Fatal(err)
	}
	sampler.sampleOnce(context.Background())

	detRec := doReq(h, http.MethodGet, "/api/v1/individuals/run-ckpt-skip")
	if detRec.Code != http.StatusOK {
		t.Fatalf("individual detail failed: %d", detRec.Code)
	}
	var det struct {
		LatestNative map[string]any `json:"latest_native"`
	}
	if err := json.Unmarshal(detRec.Body.Bytes(), &det); err != nil {
		t.Fatal(err)
	}
	if det.LatestNative["ckpt_last_skip_reason"] != "checkpoint write-credit budget exhausted" {
		t.Fatalf("expected skip reason in individual detail, got %+v", det.LatestNative)
	}

	latRec := doReq(h, http.MethodGet, "/api/v1/telemetry/latest?run=run-ckpt-skip&metric=ckpt_skipped_count,ckpt_last_skip_reason,committed_occurrences")
	if latRec.Code != http.StatusOK {
		t.Fatalf("latest failed: %d", latRec.Code)
	}
	var lat struct {
		Count   int            `json:"count"`
		Samples []MetricSample `json:"samples"`
	}
	if err := json.Unmarshal(latRec.Body.Bytes(), &lat); err != nil {
		t.Fatal(err)
	}
	if lat.Count != 3 {
		t.Fatalf("expected 3 samples, got %d (%+v)", lat.Count, lat.Samples)
	}
	foundReason := false
	for _, s := range lat.Samples {
		if s.Metric == "ckpt_last_skip_reason" && s.TextValue == "checkpoint write-credit budget exhausted" && s.Value == nil {
			foundReason = true
		}
	}
	if !foundReason {
		t.Fatalf("expected ckpt_last_skip_reason text_value with null numeric value, got %+v", lat.Samples)
	}
}
