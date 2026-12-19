package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func makeValidV4Ckpt(schemaVer uint32, payload []byte) []byte {
	buf := make([]byte, 32+len(payload))
	binary.LittleEndian.PutUint32(buf[0:4], v4CkptMagic)
	binary.LittleEndian.PutUint32(buf[4:8], schemaVer)
	binary.LittleEndian.PutUint64(buf[8:16], uint64(len(payload)))
	copy(buf[32:], payload)
	return buf
}

func TestBuildV4LaunchArgsAndForkSeedTransition(t *testing.T) {
	indDir := t.TempDir()
	forkSeed := filepath.Join(indDir, "fork_seed")
	ownCkpts := filepath.Join(indDir, "checkpoints")
	if err := os.MkdirAll(forkSeed, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(ownCkpts, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(forkSeed, "ckpt_latest.v4c"), makeValidV4Ckpt(1, []byte("seed")), 0o644); err != nil {
		t.Fatal(err)
	}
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

	// First start: no checkpoints/ckpt_latest.v4c yet -> emits --fork-from fork_seed.
	args1 := strings.Join(buildV4LaunchArgs(indDir, meta, opts, ""), " ")
	if !strings.Contains(args1, "--fork-from "+forkSeed) {
		t.Fatalf("expected --fork-from on first start, got: %s", args1)
	}
	for _, forbid := range []string{"--resume-ckpt", "--no-ckpt", "--mode", "--max-ticks"} {
		if strings.Contains(args1, forbid) {
			t.Fatalf("unexpected legacy flag %q in args: %s", forbid, args1)
		}
	}

	// After child writes its own checkpoint -> --fork-from must NOT be emitted.
	if err := os.WriteFile(filepath.Join(ownCkpts, "ckpt_latest.v4c"), makeValidV4Ckpt(1, []byte("own")), 0o644); err != nil {
		t.Fatal(err)
	}
	args2 := strings.Join(buildV4LaunchArgs(indDir, meta, opts, ownCkpts), " ")
	if strings.Contains(args2, "--fork-from") || !strings.Contains(args2, "--ckpt-in "+ownCkpts) {
		t.Fatalf("expected resume with --ckpt-in and no --fork-from, got: %s", args2)
	}
}

func TestVerifyV4CheckpointMagicSchemaAndFallback(t *testing.T) {
	ckptDir := t.TempDir()
	if _, err := verifyV4Checkpoint(ckptDir); err == nil {
		t.Fatalf("expected error on empty ckptDir")
	}
	// Bad magic rejected.
	badMagic := make([]byte, 48)
	copy(badMagic[0:4], "NOPE")
	if err := os.WriteFile(filepath.Join(ckptDir, "ckpt_latest.v4c"), badMagic, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyV4Checkpoint(ckptDir); err == nil {
		t.Fatalf("expected bad magic error")
	}
	// Bad schema rejected.
	if err := os.WriteFile(filepath.Join(ckptDir, "ckpt_latest.v4c"), makeValidV4Ckpt(99, []byte("data")), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyV4Checkpoint(ckptDir); err == nil {
		t.Fatalf("expected bad schema error")
	}
	// Truncated payload rejected, valid prev used as fallback.
	trunc := makeValidV4Ckpt(2, []byte("0123456789"))
	trunc = trunc[:36]
	if err := os.WriteFile(filepath.Join(ckptDir, "ckpt_latest.v4c"), trunc, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ckptDir, "ckpt_prev.v4c"), makeValidV4Ckpt(1, []byte("good-prev")), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := verifyV4Checkpoint(ckptDir)
	if err != nil || filepath.Base(got) != "ckpt_prev.v4c" {
		t.Fatalf("expected fallback to ckpt_prev.v4c, got %s err=%v", got, err)
	}
	// Valid latest preferred.
	if err := os.WriteFile(filepath.Join(ckptDir, "ckpt_latest.v4c"), makeValidV4Ckpt(2, []byte("good-latest")), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err = verifyV4Checkpoint(ckptDir)
	if err != nil || filepath.Base(got) != "ckpt_latest.v4c" {
		t.Fatalf("expected ckpt_latest.v4c, got %s err=%v", got, err)
	}
}

func TestDispatchV4ControlAndRunSteerGuard(t *testing.T) {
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
	go func() {
		time.Sleep(50 * time.Millisecond)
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

	// runSteer must block install_law on role="reference" V4 individual.
	refID := "v4-ref-1"
	refDir := filepath.Join(root, refID)
	if err := ensureIndividualDirs(refDir); err != nil {
		t.Fatal(err)
	}
	refMeta := meta
	refMeta.IndividualID = refID
	refMeta.RootID = refID
	refMeta.Role = "reference"
	if err := writeJSONAtomic(filepath.Join(refDir, "meta.json"), refMeta); err != nil {
		t.Fatal(err)
	}
	err = runSteer(root, []string{"--individual-id", refID, "--type", "install_law", "--payload", `{"law":"P2b"}`})
	if err == nil || !strings.Contains(err.Error(), "SAFETY GUARD") {
		t.Fatalf("expected SAFETY GUARD error via runSteer on reference V4, got: %v", err)
	}
}

func TestRunV4CheckpointAndForkSeed(t *testing.T) {
	root := t.TempDir()
	parentID := "v4-parent"
	childID := "v4-child"
	parentDir := filepath.Join(root, parentID)
	if err := ensureIndividualDirs(parentDir); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(parentDir, "checkpoints", "ckpt_latest.v4c"), makeValidV4Ckpt(1, []byte("PARENT_PAYLOAD")), 0o644); err != nil {
		t.Fatal(err)
	}
	truePath, err := exec.LookPath("true")
	if err != nil {
		t.Fatal(err)
	}
	trueSHA, _, err := sha256File(truePath)
	if err != nil {
		t.Fatal(err)
	}
	parentMeta := Meta{
		SchemaVersion: SchemaVersion, IndividualID: parentID, RootID: parentID,
		SubstrateName: "CONTINUUM_V4", SubstrateVersion: "4.0",
		BinaryPath: truePath, BinarySHA256: trueSHA,
		Backend: "cpu", Dtype: "f32", Role: "reference", Seed: 42, CreatedUTC: utcNowISO(),
	}
	if err := writeJSONAtomic(filepath.Join(parentDir, "meta.json"), parentMeta); err != nil {
		t.Fatal(err)
	}

	// Test runCheckpoint V4 path with "effective" ack.
	go func() {
		time.Sleep(50 * time.Millisecond)
		pending, _ := listPendingCommands(parentDir)
		for _, p := range pending {
			if cmd, err := readJSONFile[Command](p); err == nil {
				_ = writeJSONAtomic(filepath.Join(parentDir, "acks", cmd.CmdID+".ack.json"), Ack{
					SchemaVersion: "4.0", CmdID: cmd.CmdID, Seq: cmd.Seq, Type: cmd.Type,
					AppliedUTC: utcNowISO(), Status: "effective", Detail: "ckpt_latest.v4c",
				})
			}
		}
	}()
	if err := runCheckpoint(root, []string{"--individual-id", parentID, "--timeout-sec", "2"}); err != nil {
		t.Fatalf("runCheckpoint V4 failed: %v", err)
	}

	// Test runV4Fork writes to fork_seed/ and keeps checkpoints/ empty & ExtraArgs clean.
	res, err := runV4Fork(root, parentID, childID, parentMeta, false, 5, "", trueSHA, "", "", "", "", "", "", "", "99", "fork", false, launchOpts{}, "", 0, 0)
	if err != nil {
		t.Fatalf("runV4Fork: %v", err)
	}
	if res["status"] != "forked" || res["substrate"] != "continuum_v4" {
		t.Fatalf("unexpected fork result: %+v", res)
	}
	childDir := filepath.Join(root, childID)
	if _, err := verifyV4Checkpoint(filepath.Join(childDir, "fork_seed")); err != nil {
		t.Fatalf("child fork_seed invalid: %v", err)
	}
	if _, err := os.Stat(filepath.Join(childDir, "checkpoints", "ckpt_latest.v4c")); err == nil {
		t.Fatalf("expected child checkpoints/ to remain empty before first child checkpoint")
	}
	childMeta, err := readJSONFile[Meta](filepath.Join(childDir, "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range childMeta.ExtraArgs {
		if a == "--fork-from" {
			t.Fatalf("childMeta.ExtraArgs must not contain --fork-from: %v", childMeta.ExtraArgs)
		}
	}
}

func TestV4SamplerCountsV4CCheckpoints(t *testing.T) {
	root, sampler, _, _ := setupTestV4API(t, nil)
	indID := "v4-ckpt-ind"
	indDir := filepath.Join(root, indID)
	if err := ensureIndividualDirs(indDir); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "meta.json"), Meta{
		SchemaVersion: SchemaVersion, IndividualID: indID, RootID: indID,
		SubstrateName: "CONTINUUM_V4", Backend: "cpu", Host: "x299-test", CreatedUTC: utcNowISO(), Role: "experimental",
	}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(indDir, "checkpoints", "ckpt_latest.v4c"), makeValidV4Ckpt(1, []byte("latest")), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(indDir, "checkpoints", "ckpt_prev.v4c"), makeValidV4Ckpt(1, []byte("prev")), 0o644); err != nil {
		t.Fatal(err)
	}
	sampler.sampleOnce(context.Background())
	det, ok := sampler.IndividualDetail(indID)
	if !ok {
		t.Fatalf("individual %s not found in sampler", indID)
	}
	if det.CheckpointCount != 2 {
		t.Fatalf("expected CheckpointCount=2 for .v4c files, got %d (%v)", det.CheckpointCount, det.Checkpoints)
	}
	if det.LastCkptID == nil || *det.LastCkptID != "ckpt_latest.v4c" {
		t.Fatalf("expected LastCkptID=ckpt_latest.v4c, got %v", det.LastCkptID)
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
	if rec := doReq(h, http.MethodPost, "/api/v1/microscope"); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /api/v1/microscope expected 405, got %d", rec.Code)
	}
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
