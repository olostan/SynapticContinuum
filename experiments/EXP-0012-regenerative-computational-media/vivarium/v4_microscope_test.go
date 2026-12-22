package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestMicroscopeRotationDuplicatesDiagnosticsAndSidecar(t *testing.T) {
	root := t.TempDir()
	indDir := filepath.Join(root, "run_alpha")
	if err := os.MkdirAll(indDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(indDir, "meta.json"), []byte(`{"individual_id":"run_alpha","host":"h1"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	// Primary file: one valid v2 sample with primary_z, one duplicate ID, one corrupt line, one trailing partial line (no newline)
	primary := strings.Join([]string{
		`{"schema":2,"sample_id":"1:20","wall_epoch_ms":2000,"lifetime_ms":500,"act_id":"1:100","traj_id":"1:9","role":"IMAGINED","primary_z":[0.1,0.2],"history":[{"act_id":"1:99","z_256":[0.3,0.4]}],"alternatives":[{"kind":"occurrence","act_id":"1:101","z_256":[0.5,0.6]}]}`,
		`{"schema":2,"sample_id":"1:20","wall_epoch_ms":1999,"lifetime_ms":499,"act_id":"1:100","traj_id":"1:9","role":"IMAGINED"}`,
		`{corrupt-json`,
		`{"schema":2,"sample_id":"1:21","truncated":`,
	}, "\n")
	if err := os.WriteFile(filepath.Join(indDir, "microscope_samples.jsonl"), []byte(primary), 0o644); err != nil {
		t.Fatal(err)
	}

	// Rotated .jsonl.1 file: MUST be read!
	rot1 := `{"schema":2,"sample_id":"1:10","wall_epoch_ms":1000,"lifetime_ms":200,"act_id":"1:50","traj_id":"1:9","role":"OBSERVED_REPORT","primary_z":[0.7,0.8]}` + "\n"
	if err := os.WriteFile(filepath.Join(indDir, "microscope_samples.jsonl.1"), []byte(rot1), 0o644); err != nil {
		t.Fatal(err)
	}

	// Oversize line in .jsonl.2
	oversize := `{"schema":2,"sample_id":"1:5","pad":"` + strings.Repeat("x", microscopeMaxLineBytes+64) + `"}` + "\n"
	if err := os.WriteFile(filepath.Join(indDir, "microscope_samples.jsonl.2"), []byte(oversize), 0o644); err != nil {
		t.Fatal(err)
	}

	// Optional interpretation sidecar keyed by sample_id
	sidecar := `{"sample_id":"1:20","status":"ok","strategy":"nearest_anchors_cosine","top_label":"ball rolling"}` + "\n"
	if err := os.WriteFile(filepath.Join(indDir, "microscope_interpretations.jsonl"), []byte(sidecar), 0o644); err != nil {
		t.Fatal(err)
	}

	sampler := NewV4Sampler(root, "h1", 2*time.Second, 10*time.Second, nil, nil)
	h := NewV4APIHandler(sampler, nil, V4APIConfig{HostID: "h1"})

	// Default include_vectors off -> vectors stripped, sidecar merged, .jsonl.1 included
	req := httptest.NewRequest(http.MethodGet, "/api/v1/microscope?run_id=run_alpha", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Count    int                `json:"count"`
		Samples  []MicroscopeSample `json:"samples"`
		Coverage MicroscopeCoverage `json:"coverage"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.Count != 2 {
		t.Fatalf("expected 2 unique valid samples (including .jsonl.1), got %d", resp.Count)
	}
	if resp.Coverage.FilesRead != 3 {
		t.Fatalf("expected 3 files read, got %d", resp.Coverage.FilesRead)
	}
	if resp.Coverage.DuplicateSampleIDs != 1 {
		t.Fatalf("expected 1 duplicate sample id, got %d", resp.Coverage.DuplicateSampleIDs)
	}
	if resp.Coverage.CorruptLines != 1 {
		t.Fatalf("expected 1 corrupt line, got %d", resp.Coverage.CorruptLines)
	}
	if resp.Coverage.PartialTrailingLines != 1 {
		t.Fatalf("expected 1 partial trailing line, got %d", resp.Coverage.PartialTrailingLines)
	}
	if resp.Coverage.OversizeLines != 1 {
		t.Fatalf("expected 1 oversize line, got %d", resp.Coverage.OversizeLines)
	}
	if !resp.Coverage.SidecarLoaded || resp.Coverage.SidecarCount != 1 {
		t.Fatalf("expected sidecar loaded with count 1, got %+v", resp.Coverage)
	}
	// First sample is newest (1:20)
	s0 := resp.Samples[0]
	if s0.SampleID != "1:20" || s0.ActID != "1:100" {
		t.Fatalf("unexpected first sample: %+v", s0)
	}
	if s0.Raw["primary_z"] != nil {
		t.Fatalf("expected primary_z stripped when include_vectors=0, got %v", s0.Raw["primary_z"])
	}
	if s0.InterpretationStatus != "ok" || s0.Interpretation["top_label"] != "ball rolling" {
		t.Fatalf("expected sidecar merged on 1:20, got status=%q interp=%v", s0.InterpretationStatus, s0.Interpretation)
	}
	// Second sample (1:10 from .jsonl.1) has no sidecar entry -> not_interpreted
	s1 := resp.Samples[1]
	if s1.SampleID != "1:10" || s1.InterpretationStatus != "not_interpreted" {
		t.Fatalf("unexpected second sample: %+v", s1)
	}

	// include_vectors=1 + act_id + lifetime filter
	req2 := httptest.NewRequest(http.MethodGet, "/api/v1/microscope?run_id=run_alpha&act_id=1:100&lifetime_from_ms=400&lifetime_to_ms=600&include_vectors=1", nil)
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec2.Code, rec2.Body.String())
	}
	var resp2 struct {
		Count   int                `json:"count"`
		Samples []MicroscopeSample `json:"samples"`
	}
	if err := json.Unmarshal(rec2.Body.Bytes(), &resp2); err != nil {
		t.Fatal(err)
	}
	if resp2.Count != 1 {
		t.Fatalf("expected 1 filtered sample, got %d", resp2.Count)
	}
	if _, ok := resp2.Samples[0].Raw["primary_z"].([]any); !ok {
		t.Fatalf("expected primary_z array with include_vectors=1, got %T", resp2.Samples[0].Raw["primary_z"])
	}
}

func TestMicroscopePeerCyclePreventionAndFilterForwarding(t *testing.T) {
	var peerHits atomic.Int32
	var gotQuery string

	peerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		peerHits.Add(1)
		gotQuery = r.URL.RawQuery
		if r.URL.Query().Get("local_only") != "1" {
			t.Errorf("peer request missing local_only=1 cycle guard: %s", r.URL.RawQuery)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"count": 1,
			"samples": []map[string]any{
				{
					"run_id":        "remote_run",
					"host":          "peer1",
					"sample_id":     "9:1",
					"wall_epoch_ms": 5000,
					"lifetime_ms":   800,
					"traj_id":       "9:2",
					"act_id":        "9:3",
					"sample":        map[string]any{"schema": 2, "sample_id": "9:1"},
				},
			},
		})
	}))
	defer peerSrv.Close()

	root := t.TempDir()
	sampler := NewV4Sampler(root, "local1", 2*time.Second, 10*time.Second, nil, []PeerConfig{
		{Name: "peer1", URL: peerSrv.URL},
	})

	// local_only=1 MUST NOT hit peers
	fLocal := MicroscopeFilter{LocalOnly: true, Limit: 10}
	sLocal, _ := sampler.QueryMicroscope(context.Background(), fLocal)
	if peerHits.Load() != 0 || len(sLocal) != 0 {
		t.Fatalf("expected 0 peer hits for local_only=1, got %d", peerHits.Load())
	}

	// Normal query forwards time, act_id, lifetime, and include_vectors filters
	from := int64(1000)
	to := int64(9000)
	lf := int64(100)
	lt := int64(900)
	f := MicroscopeFilter{
		TrajID:         "9:2",
		ActID:          "9:3",
		FromMs:         &from,
		ToMs:           &to,
		LifetimeFromMs: &lf,
		LifetimeToMs:   &lt,
		IncludeVectors: true,
		Limit:          25,
	}
	samples, notes := sampler.QueryMicroscope(context.Background(), f)
	if len(notes) != 0 || len(samples) != 1 || peerHits.Load() != 1 {
		t.Fatalf("unexpected peer query result: samples=%d notes=%v hits=%d", len(samples), notes, peerHits.Load())
	}
	for _, want := range []string{"local_only=1", "host=peer1", "traj_id=9%3A2", "act_id=9%3A3", "from=1000", "to=9000", "lifetime_from_ms=100", "lifetime_to_ms=900", "include_vectors=1", "limit=25"} {
		if !strings.Contains(gotQuery, want) {
			t.Errorf("forwarded query %q missing %q", gotQuery, want)
		}
	}
}
