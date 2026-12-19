package main

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestBuildV4LaunchArgs(t *testing.T) {
	meta := &Meta{
		SubstrateName: "CONTINUUM_V4",
		BinaryPath:    "/mnt/work/v4_scratch/builds/continuum_v4_run",
		Backend:       "cuda",
		Seed:          50100,
		ExtraArgs:     []string{"--pred-law", "P2b"},
	}
	if !isV4Individual(meta) {
		t.Fatalf("expected isV4Individual=true")
	}
	opts := launchOpts{
		Mode:              "run",
		TelemetryInterval: 2,
		CkptIntervalSec:   60,
		MaxWallSec:        120,
		MaxTicks:          9999,
	}
	args := buildV4LaunchArgs("/tmp/ind1", meta, opts, "/tmp/ind1/checkpoints")
	joined := strings.Join(args, " ")
	for _, want := range []string{"--individual-dir /tmp/ind1", "--backend cuda", "--seed 50100", "--duration-sec 120", "--obs-interval-sec 2", "--ckpt-interval-sec 60", "--ckpt-out /tmp/ind1/checkpoints", "--ckpt-in /tmp/ind1/checkpoints", "--pred-law P2b"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("missing %q in args: %s", want, joined)
		}
	}
	for _, forbid := range []string{"--resume-ckpt", "--no-ckpt", "--mode", "--max-ticks"} {
		if strings.Contains(joined, forbid) {
			t.Fatalf("unexpected legacy flag %q in args: %s", forbid, joined)
		}
	}
}

func TestVerifyV4CheckpointAndFallback(t *testing.T) {
	ckptDir := t.TempDir()
	// Both missing -> error.
	if _, err := verifyV4Checkpoint(ckptDir); err == nil {
		t.Fatalf("expected error on empty ckptDir")
	}
	// Valid ckpt_prev.v4c + torn ckpt_latest.v4c -> fallback to prev.
	if err := os.WriteFile(filepath.Join(ckptDir, "ckpt_latest.v4c"), []byte("bad"), 0o644); err != nil {
		t.Fatal(err)
	}
	validBytes := []byte("V4CKPT_HEADER_1234567890_PAYLOAD")
	if err := os.WriteFile(filepath.Join(ckptDir, "ckpt_prev.v4c"), validBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := verifyV4Checkpoint(ckptDir)
	if err != nil {
		t.Fatalf("expected fallback to ckpt_prev.v4c, got err: %v", err)
	}
	if filepath.Base(got) != "ckpt_prev.v4c" {
		t.Fatalf("expected ckpt_prev.v4c, got %s", got)
	}
	// Valid ckpt_latest.v4c -> preferred.
	if err := os.WriteFile(filepath.Join(ckptDir, "ckpt_latest.v4c"), validBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err = verifyV4Checkpoint(ckptDir)
	if err != nil || filepath.Base(got) != "ckpt_latest.v4c" {
		t.Fatalf("expected ckpt_latest.v4c, got %s err=%v", got, err)
	}
}

func TestDispatchV4ControlAndReferenceGuard(t *testing.T) {
	root := t.TempDir()
	indID := "v4-exp-1"
	indDir := filepath.Join(root, indID)
	if err := ensureIndividualDirs(indDir); err != nil {
		t.Fatal(err)
	}
	meta := Meta{
		SchemaVersion: SchemaVersion, IndividualID: indID, RootID: indID,
		SubstrateName: "CONTINUUM_V4", BinaryPath: "/bin/continuum_v4_run",
		Backend: "cpu", Role: "experimental", CreatedUTC: utcNowISO(),
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "meta.json"), meta); err != nil {
		t.Fatal(err)
	}

	// Pre-write ACK asynchronously after command lands.
	go func() {
		time.Sleep(60 * time.Millisecond)
		pending, _ := listPendingCommands(indDir)
		for _, p := range pending {
			if cmd, err := readJSONFile[Command](p); err == nil {
				_ = writeJSONAtomic(filepath.Join(indDir, "acks", cmd.CmdID+".ack.json"), Ack{
					SchemaVersion: "4.0", CmdID: cmd.CmdID, Seq: cmd.Seq, Type: cmd.Type,
					AppliedUTC: utcNowISO(), Status: "effective", Detail: "ramped",
				})
			}
		}
	}()

	out, err := dispatchV4Control(context.Background(), root, indID, meta, "install_law", map[string]any{"law": "P2b", "version": 2}, "cmd-v4-test1", 60, true, 2, false)
	if err != nil {
		t.Fatalf("dispatchV4Control: %v", err)
	}
	ack, ok := out["ack"].(*Ack)
	if !ok || ack == nil || ack.Status != "effective" {
		t.Fatalf("expected effective ack, got %+v", out["ack"])
	}

	// Reference guard blocks mutating controls unless overridden.
	refMeta := meta
	refMeta.Role = "reference"
	if _, err := dispatchV4Control(context.Background(), root, indID, refMeta, "pause_lane", map[string]any{"lane": "imagination"}, "", 60, false, 1, false); err == nil {
		t.Fatalf("expected safety guard error for reference individual")
	}
}

func TestRunV4Fork(t *testing.T) {
	root := t.TempDir()
	parentID := "v4-parent"
	childID := "v4-child"
	parentDir := filepath.Join(root, parentID)
	if err := ensureIndividualDirs(parentDir); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(parentDir, "checkpoints", "ckpt_latest.v4c"), []byte("V4CKPT_PARENT_VALID_BYTES_12345"), 0o644); err != nil {
		t.Fatal(err)
	}
	trueSHA, _, err := sha256File("/bin/true")
	if err != nil {
		t.Fatal(err)
	}
	parentMeta := Meta{
		SchemaVersion: SchemaVersion, IndividualID: parentID, RootID: parentID,
		SubstrateName: "CONTINUUM_V4", SubstrateVersion: "4.0",
		BinaryPath: "/bin/true", BinarySHA256: trueSHA,
		Backend: "cpu", Dtype: "f32", Role: "reference", Seed: 42, CreatedUTC: utcNowISO(),
	}
	if err := writeJSONAtomic(filepath.Join(parentDir, "meta.json"), parentMeta); err != nil {
		t.Fatal(err)
	}
	res, err := runV4Fork(root, parentID, childID, parentMeta, false, 5, "", trueSHA, "", "", "", "", "", "", "", "99", "fork")
	if err != nil {
		t.Fatalf("runV4Fork: %v", err)
	}
	if res["status"] != "forked" || res["substrate"] != "continuum_v4" {
		t.Fatalf("unexpected fork result: %+v", res)
	}
	childCkpt := filepath.Join(root, childID, "checkpoints", "ckpt_latest.v4c")
	if _, err := verifyV4Checkpoint(filepath.Dir(childCkpt)); err != nil {
		t.Fatalf("child checkpoint invalid: %v", err)
	}
}

func TestV4MicroscopeEndpoint(t *testing.T) {
	root, _, _, h := setupTestV4API(t, nil)
	indDir := filepath.Join(root, "run-micro-1")
	if err := os.MkdirAll(indDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "meta.json"), Meta{
		SchemaVersion: SchemaVersion, IndividualID: "run-micro-1", RootID: "run-micro-1",
		SubstrateName: "CONTINUUM_V4", Backend: "cuda", Host: "x299-test", CreatedUTC: utcNowISO(), Role: "experimental",
	}); err != nil {
		t.Fatal(err)
	}
	lines := strings.Join([]string{
		`{"wall_utc":"2026-12-19T22:00:01Z","lifetime_ms":1000,"traj_id":"t-alpha","note":"first"}`,
		`{"wall_utc":"2026-12-19T22:00:02Z","lifetime_ms":2000,"traj_id":"t-beta","note":"second"}`,
		`{"wall_utc":"2026-12-19T22:00:03Z","lifetime_ms":3000,"traj_id":"t-alpha","note":"third"}`,
	}, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(indDir, "microscope_samples.jsonl"), []byte(lines), 0o644); err != nil {
		t.Fatal(err)
	}

	// Read-only: POST rejected with 405.
	if rec := doReq(h, http.MethodPost, "/api/v1/microscope"); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /api/v1/microscope expected 405, got %d", rec.Code)
	}

	// Filter by traj_id.
	rec := doReq(h, http.MethodGet, "/api/v1/microscope?run_id=run-micro-1&traj_id=t-alpha&limit=10")
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/v1/microscope returned %d: %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Count   int                `json:"count"`
		Samples []MicroscopeSample `json:"samples"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.Count != 2 {
		t.Fatalf("expected 2 t-alpha microscope samples, got %d", resp.Count)
	}
}
