package main

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func writeGzipTelemetryChunk(t *testing.T, indDir, filename string, rows []TelemetryRow) {
	t.Helper()
	var buf bytes.Buffer
	gw := gzip.NewWriter(&buf)
	for _, r := range rows {
		b, err := json.Marshal(r)
		if err != nil {
			t.Fatalf("marshal telemetry row: %v", err)
		}
		if _, err := gw.Write(append(b, '\n')); err != nil {
			t.Fatalf("write gzip row: %v", err)
		}
	}
	if err := gw.Close(); err != nil {
		t.Fatalf("close gzip writer: %v", err)
	}
	target := filepath.Join(indDir, "telemetry_chunks", filename)
	if err := writeBytesAtomic(target, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("write chunk %s: %v", target, err)
	}
}

func setupTestV2Individual(t *testing.T, root, indID, role string, parentID *string, seed uint64, ticks []uint64, nodesStart int, activeLaw string, dropped uint64) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	indDir := filepath.Join(root, indID)
	if err := ensureIndividualDirs(indDir); err != nil {
		t.Fatal(err)
	}
	now := utcNowISO()
	rootID := indID
	var parentCkpt *string
	if parentID != nil && *parentID != "" {
		rootID = *parentID
		ck := "ckpt_000001_t100"
		parentCkpt = &ck
	}
	meta := Meta{
		SchemaVersion:      SchemaVersion,
		IndividualID:       indID,
		RootID:             rootID,
		ParentIndividualID: parentID,
		ParentCkptID:       parentCkpt,
		SubstrateName:      "SC19_V2_TEST",
		SubstrateVersion:   "so19-v2",
		BinaryPath:         exe,
		BinarySHA256:       strings.Repeat("a", 64),
		ConfigSHA256:       strings.Repeat("b", 64),
		Backend:            "cpu",
		Dtype:              "f32",
		Compiler:           "clang++",
		Host:               currentHost(),
		CreatedUTC:         now,
		Seed:               seed,
		Role:               role,
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "meta.json"), meta); err != nil {
		t.Fatal(err)
	}

	lastTick := ticks[len(ticks)-1]
	ckptID := "ckpt_000001_t" + strconvFormatUint(lastTick)
	binBytes := []byte("SC19V2_TEST_CKPT_PAYLOAD")
	binName := ckptID + ".bin"
	manName := ckptID + ".manifest.json"
	binSHA := sha256Bytes(binBytes)
	if err := writeBytesAtomic(filepath.Join(indDir, "checkpoints", binName), binBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "checkpoints", manName), CheckpointManifest{
		SchemaVersion:      "2.0",
		EnvelopeFormat:     "SC19V2",
		CkptID:             ckptID,
		Seq:                1,
		Tick:               lastTick,
		IndividualID:       indID,
		RootID:             rootID,
		BinFilename:        binName,
		BinSHA256:          binSHA,
		BinBytes:           int64(len(binBytes)),
		MorphoNodes:        nodesStart + len(ticks) - 1,
		MorphoEdges:        (nodesStart + len(ticks) - 1) * 2,
		CreatedUTC:         now,
		ActiveComputeSec:   1.25,
		WallElapsedSec:     2.50,
		ExperientialEvents: lastTick / 2,
		SubstrateName:      meta.SubstrateName,
		SubstrateVersion:   meta.SubstrateVersion,
		Dtype:              "f32",
		Backend:            "cpu",
		Seed:               seed,
		IsGenesis:          true,
		Reason:             "test",
	}); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "checkpoints", "latest.json"), LatestCheckpoint{
		SchemaVersion:    "2.0",
		CkptID:           ckptID,
		Seq:              1,
		Tick:             lastTick,
		BinFilename:      binName,
		ManifestFilename: manName,
		BinSHA256:        binSHA,
		UpdatedUTC:       now,
	}); err != nil {
		t.Fatal(err)
	}

	fOK := true
	exitR := "completed"
	if err := writeJSONAtomic(filepath.Join(indDir, "status.json"), Status{
		SchemaVersion:    SchemaVersion,
		IndividualID:     indID,
		PID:              nil,
		Host:             currentHost(),
		State:            "stopped",
		LastHeartbeatUTC: now,
		Tick:             &lastTick,
		FiniteOK:         &fOK,
		LastCkptID:       &ckptID,
		ExitReason:       &exitR,
	}); err != nil {
		t.Fatal(err)
	}

	rows := make([]TelemetryRow, 0, len(ticks))
	for i, tk := range ticks {
		nn := nodesStart + i
		ne := nn * 2
		ld := 2.0 + 0.1*float64(i)
		er := 2.5 + 0.25*float64(i)
		sp := int64(i)
		pr := int64(0)
		pm := 0.72 + 0.03*float64(i)
		tv := 1.0
		mg := 1.0
		la := 0.0
		pf := false
		mf := false
		ck := ckptID
		rows = append(rows, TelemetryRow{
			WallUTC:            now,
			ActiveComputeSec:   float64(i+1) * 0.2,
			WallElapsedSec:     float64(i+1) * 0.3,
			Tick:               tk,
			ExperientialEvents: tk / 2,
			QuietFrac:          0.20,
			MeanAct:            0.12 + 0.01*float64(i),
			MaxAbsAct:          0.60 + 0.02*float64(i),
			FiniteOK:           true,
			WeightNorm:         4.2,
			ModSummary:         map[string]any{"mean": 1.0, "max": 1.0},
			LastCkptID:         &ck,
			NumNodes:           &nn,
			NumEdges:           &ne,
			MeanLocalDim:       &ld,
			EffectiveRank:      &er,
			NumSplits:          &sp,
			NumPrunes:          &pr,
			ActiveLaw:          activeLaw,
			LawBlendAlpha:      &la,
			TempoVsTau:         &tv,
			ModulationGain:     &mg,
			PlasticityFrozen:   &pf,
			MorphologyFrozen:   &mf,
			PrimaryMetric:      &pm,
		})
	}
	mid := len(rows) / 2
	if mid > 0 {
		writeGzipTelemetryChunk(t, indDir, "chunk_000001.jsonl.gz", rows[:mid])
		writeGzipTelemetryChunk(t, indDir, "chunk_000002.jsonl.gz", rows[mid:])
	} else {
		writeGzipTelemetryChunk(t, indDir, "chunk_000001.jsonl.gz", rows)
	}

	lastRow := rows[len(rows)-1]
	if err := writeJSONAtomic(filepath.Join(indDir, "telemetry_summary.json"), TelemetrySummary{
		SchemaVersion:   "2.0",
		UpdatedUTC:      now,
		RingCapacity:    4096,
		BufferedRecords: 0,
		TotalPushed:     uint64(len(rows)) + dropped,
		TotalFlushed:    uint64(len(rows)),
		DroppedRecords:  dropped,
		ChunkSeq:        2,
		TotalAnomalies:  0,
		Aggregates: map[string]RunningAggregate{
			"mean_act":       {Count: uint64(len(rows)), Min: 0.12, Max: 0.15, Mean: 0.135, Var: 0.0002},
			"primary_metric": {Count: uint64(len(rows)), Min: 0.72, Max: 0.81, Mean: 0.765, Var: 0.001},
		},
		LastRecord: &lastRow,
	}); err != nil {
		t.Fatal(err)
	}

	finalNodes := nodesStart + len(ticks) - 1
	if err := writeJSONAtomic(filepath.Join(indDir, "capability_manifest.json"), CapabilityManifest{
		SchemaVersion:    "2.0",
		IndividualID:     indID,
		SubstrateName:    meta.SubstrateName,
		SubstrateVersion: meta.SubstrateVersion,
		UpdatedUTC:       now,
		Capabilities:     []string{"set_law", "blend_law", "set_modulation", "set_tempo_vs_tau", "freeze_plasticity", "freeze_morphology", "inspect_summary", "checkpoint", "stop"},
		ControlState: &ControlState{
			ActiveLaw:      activeLaw,
			ModulationGain: 1.0,
			TempoVsTau:     1.0,
		},
		Morphology: &MorphologyStats{
			NodeCount:     finalNodes,
			EdgeCount:     finalNodes * 2,
			MeanLocalDim:  2.3,
			EffectiveRank: 3.25,
			NumSplits:     int64(len(ticks) - 1),
			ActiveLaw:     activeLaw,
		},
	}); err != nil {
		t.Fatal(err)
	}
	_ = updateRegistryEntry(root, indID, func(_ *RegistryEntry) RegistryEntry {
		return metaToRegistryEntry(meta, nil)
	})
}

func strconvFormatUint(v uint64) string {
	return json.Number(strings.TrimSpace(func() string {
		b, _ := json.Marshal(v)
		return string(b)
	}())).String()
}

func TestV2GzipTelemetryAndInspect(t *testing.T) {
	root := t.TempDir()
	setupTestV2Individual(t, root, "ref_so19_01", "reference", nil, 230001, []uint64{100, 200, 300, 400}, 8, "default", 3)

	// readTelemetryTail must read across chunk_000001.jsonl.gz + chunk_000002.jsonl.gz
	tail, err := readTelemetryTail(filepath.Join(root, "ref_so19_01"), 3)
	if err != nil {
		t.Fatalf("readTelemetryTail failed: %v", err)
	}
	if len(tail) != 3 {
		t.Fatalf("expected 3 tail rows from .jsonl.gz chunks, got %d", len(tail))
	}
	if tail[0].Tick != 200 || tail[2].Tick != 400 {
		t.Fatalf("unexpected tail ticks: got [%d..%d], want [200..400]", tail[0].Tick, tail[2].Tick)
	}

	rep, err := collectInspectReport(root, "ref_so19_01", 2)
	if err != nil {
		t.Fatalf("collectInspectReport failed: %v", err)
	}
	if !rep.CheckpointVerified || rep.LatestCheckpoint == nil || rep.LatestCheckpoint.EnvelopeFormat != "SC19V2" {
		t.Fatalf("expected verified SC19V2 checkpoint, got verified=%v ckpt=%+v err=%s", rep.CheckpointVerified, rep.LatestCheckpoint, rep.CheckpointError)
	}
	if len(rep.TelemetryChunks) != 2 || rep.TelemetryRowCount != 4 {
		t.Fatalf("expected 2 chunks and 4 rows, got chunks=%v rows=%d", rep.TelemetryChunks, rep.TelemetryRowCount)
	}
	if rep.TelemetrySummary == nil || rep.TelemetrySummary.DroppedRecords != 3 {
		t.Fatalf("expected explicit dropped_records=3 in summary, got %+v", rep.TelemetrySummary)
	}
	if rep.MorphologyStats == nil || rep.MorphologyStats.NodeCount != 11 || rep.MorphologyStats.EdgeCount != 22 {
		t.Fatalf("unexpected morphology stats: %+v", rep.MorphologyStats)
	}
	if rep.CapabilityManifest == nil || len(rep.CapabilityManifest.Capabilities) < 6 {
		t.Fatalf("unexpected capability manifest: %+v", rep.CapabilityManifest)
	}

	// CLI dispatch for inspect (both text and --json)
	if rc := dispatch([]string{"--root", root, "inspect", "--individual-id", "ref_so19_01"}); rc != 0 {
		t.Fatalf("inspect text exit code=%d", rc)
	}
	if rc := dispatch([]string{"--root", root, "inspect", "--individual-id", "ref_so19_01", "--json"}); rc != 0 {
		t.Fatalf("inspect --json exit code=%d", rc)
	}
}

func TestV2CompareParentVsFork(t *testing.T) {
	root := t.TempDir()
	parent := "ref_parent"
	setupTestV2Individual(t, root, parent, "reference", nil, 230001, []uint64{100, 200, 300}, 8, "default", 0)
	setupTestV2Individual(t, root, "fork_oja", "fork", &parent, 230002, []uint64{100, 200, 300, 400}, 12, "oja_bcm", 1)

	if rc := dispatch([]string{"--root", root, "compare", "--ids", "ref_parent,fork_oja"}); rc != 0 {
		t.Fatalf("compare tabular exit code=%d", rc)
	}
	if rc := dispatch([]string{"--root", root, "compare", "--ids", "ref_parent,fork_oja", "--json"}); rc != 0 {
		t.Fatalf("compare --json exit code=%d", rc)
	}
	if err := runCompare(root, []string{"--ids", "ref_parent,missing_ind"}); err == nil {
		t.Fatal("expected compare error on missing individual")
	}
}

func TestV2ControlTypedAndReferenceGuard(t *testing.T) {
	root := t.TempDir()
	parent := "ref_guard_01"
	setupTestV2Individual(t, root, parent, "reference", nil, 230010, []uint64{50, 100}, 6, "default", 0)
	setupTestV2Individual(t, root, "fork_ctrl_01", "fork", &parent, 230011, []uint64{50, 100}, 6, "default", 0)

	// 1. Reference guard blocks mutation unless --allow-reference is supplied
	if err := runControl(root, []string{
		"--individual-id", parent,
		"--type", "set_law",
		"--payload", `{"law":"oja_bcm"}`,
	}); err == nil || !strings.Contains(err.Error(), "SAFETY GUARD") {
		t.Fatalf("expected SAFETY GUARD error on reference individual, got: %v", err)
	}

	// Verify no command file was written to reference commands/
	if pending, _ := listPendingCommands(filepath.Join(root, parent)); len(pending) != 0 {
		t.Fatalf("expected 0 pending commands on guarded reference, got %d", len(pending))
	}

	// 2. --allow-reference explicitly overrides guard
	if err := runControl(root, []string{
		"--individual-id", parent,
		"--type", "set_law",
		"--payload", `{"law":"oja_bcm"}`,
		"--allow-reference",
	}); err != nil {
		t.Fatalf("expected --allow-reference override to succeed, got: %v", err)
	}

	// 3. Invalid typed payloads rejected before enqueue
	badCases := []struct {
		typ string
		pay string
	}{
		{"set_law", `{}`},
		{"blend_law", `{"target_law":"oja","alpha":1.5}`},
		{"set_modulation", `{}`},
		{"set_tempo_vs_tau", `{"tempo_vs_tau":0}`},
		{"freeze_plasticity", `{"frozen":"yes"}`},
		{"freeze_morphology", `{}`},
		{"unknown_op", `{}`},
	}
	for _, tc := range badCases {
		if err := runControl(root, []string{
			"--individual-id", "fork_ctrl_01",
			"--type", tc.typ,
			"--payload", tc.pay,
		}); err == nil {
			t.Fatalf("expected validation error for type=%s payload=%s", tc.typ, tc.pay)
		}
	}

	// 4. Live fork control dispatch with --wait and simulated ack responder
	forkDir := filepath.Join(root, "fork_ctrl_01")
	doneCh := make(chan struct{})
	go func() {
		defer close(doneCh)
		deadline := time.Now().Add(4 * time.Second)
		for time.Now().Before(deadline) {
			pending, _ := listPendingCommands(forkDir)
			for _, p := range pending {
				cmd, err := readJSONFile[Command](p)
				if err != nil {
					continue
				}
				ack := Ack{
					SchemaVersion: SchemaVersion,
					CmdID:         cmd.CmdID,
					Seq:           cmd.Seq,
					Type:          cmd.Type,
					AppliedTick:   142,
					AppliedUTC:    utcNowISO(),
					Status:        "applied",
					Detail:        "ok",
				}
				_ = writeJSONAtomic(filepath.Join(forkDir, "acks", cmd.CmdID+".ack.json"), ack)
				_ = os.Remove(p)
			}
			if len(pending) == 0 {
				time.Sleep(15 * time.Millisecond)
			}
		}
	}()

	validControls := []struct {
		typ   string
		pay   string
		cmdID string
	}{
		{"set_law", `{"law":"oja_bcm"}`, "ctrl-law-1"},
		{"blend_law", `{"target_law":"predictive_hebb","alpha":0.4}`, "ctrl-blend-1"},
		{"set_modulation", `{"gain":1.5,"bias":0.05}`, "ctrl-mod-1"},
		{"set_tempo_vs_tau", `{"tempo_vs_tau":2.0}`, "ctrl-tempo-1"},
		{"freeze_plasticity", `{"frozen":true}`, "ctrl-fp-1"},
		{"freeze_morphology", `{"frozen":false}`, "ctrl-fm-1"},
	}
	for _, vc := range validControls {
		if err := runControl(root, []string{
			"--individual-id", "fork_ctrl_01",
			"--type", vc.typ,
			"--payload", vc.pay,
			"--cmd-id", vc.cmdID,
			"--wait",
			"--timeout-sec", "3",
		}); err != nil {
			t.Fatalf("control %s failed: %v", vc.typ, err)
		}
	}

	// Idempotent duplicate cmd_id returns existing ack cleanly
	out, err := dispatchControlCommand(root, "fork_ctrl_01", "set_law", map[string]any{"law": "oja_bcm"}, "ctrl-law-1", 300, true, 1, false)
	if err != nil {
		t.Fatalf("idempotent control failed: %v", err)
	}
	hit, _ := out["idempotent_hit"].(*string)
	if hit == nil || *hit != "ack" {
		t.Fatalf("expected idempotent_hit=ack, got %+v", out["idempotent_hit"])
	}
	ackObj, _ := out["ack"].(*Ack)
	if ackObj == nil || ackObj.AppliedTick != 142 {
		t.Fatalf("expected applied_tick=142 provenance, got %+v", ackObj)
	}
}

func TestV2HTTPLabBenchEndpoints(t *testing.T) {
	root := t.TempDir()
	parent := "ref_ui_01"
	setupTestV2Individual(t, root, parent, "reference", nil, 230020, []uint64{100, 200}, 6, "default", 0)
	setupTestV2Individual(t, root, "fork_ui_01", "fork", &parent, 230021, []uint64{100, 200, 300}, 9, "oja_bcm", 2)

	h := newLabBenchHandler(root)

	// 1. GET /
	recRoot := httptest.NewRecorder()
	h.ServeHTTP(recRoot, httptest.NewRequest(http.MethodGet, "/", nil))
	if recRoot.Code != http.StatusOK || !strings.Contains(recRoot.Body.String(), "Vivarium v2 Live Lab Bench") {
		t.Fatalf("unexpected GET / response code=%d", recRoot.Code)
	}

	// 2. GET /api/individuals
	recInds := httptest.NewRecorder()
	h.ServeHTTP(recInds, httptest.NewRequest(http.MethodGet, "/api/individuals", nil))
	if recInds.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/individuals, got %d", recInds.Code)
	}
	var indsPayload struct {
		Count       int             `json:"count"`
		Individuals []InspectReport `json:"individuals"`
	}
	if err := json.Unmarshal(recInds.Body.Bytes(), &indsPayload); err != nil {
		t.Fatalf("unmarshal /api/individuals: %v", err)
	}
	if indsPayload.Count != 2 || len(indsPayload.Individuals) != 2 {
		t.Fatalf("expected 2 individuals, got count=%d len=%d", indsPayload.Count, len(indsPayload.Individuals))
	}

	// 3. GET /api/lineage
	recLin := httptest.NewRecorder()
	h.ServeHTTP(recLin, httptest.NewRequest(http.MethodGet, "/api/lineage", nil))
	if recLin.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/lineage, got %d", recLin.Code)
	}
	var linPayload struct {
		Nodes []map[string]any `json:"nodes"`
		Edges []map[string]any `json:"edges"`
	}
	if err := json.Unmarshal(recLin.Body.Bytes(), &linPayload); err != nil {
		t.Fatalf("unmarshal /api/lineage: %v", err)
	}
	if len(linPayload.Nodes) != 2 || len(linPayload.Edges) != 1 {
		t.Fatalf("expected 2 nodes and 1 fork edge, got nodes=%d edges=%d", len(linPayload.Nodes), len(linPayload.Edges))
	}

	// 4. POST /api/control on reference -> 403 Forbidden (fork-only guard!)
	refBody := strings.NewReader(`{"individual_id":"ref_ui_01","type":"set_law","payload":{"law":"oja_bcm"}}`)
	recRefCtrl := httptest.NewRecorder()
	h.ServeHTTP(recRefCtrl, httptest.NewRequest(http.MethodPost, "/api/control", refBody))
	if recRefCtrl.Code != http.StatusForbidden {
		t.Fatalf("expected 403 Forbidden for control on reference individual, got %d (%s)", recRefCtrl.Code, recRefCtrl.Body.String())
	}

	// 5. POST /api/control on fork -> 200 OK
	forkBody := strings.NewReader(`{"individual_id":"fork_ui_01","type":"set_tempo_vs_tau","payload":{"tempo_vs_tau":1.75},"cmd_id":"ui-cmd-1"}`)
	recForkCtrl := httptest.NewRecorder()
	h.ServeHTTP(recForkCtrl, httptest.NewRequest(http.MethodPost, "/api/control", forkBody))
	if recForkCtrl.Code != http.StatusOK {
		t.Fatalf("expected 200 OK for control on fork individual, got %d (%s)", recForkCtrl.Code, recForkCtrl.Body.String())
	}
	pending, err := listPendingCommands(filepath.Join(root, "fork_ui_01"))
	if err != nil || len(pending) != 1 {
		t.Fatalf("expected 1 enqueued command in fork_ui_01/commands, got %d err=%v", len(pending), err)
	}

	// 6. GET / embeds in-flight polling guard
	if !strings.Contains(recRoot.Body.String(), "let refreshing = false;") {
		t.Fatalf("expected in-flight refreshAll() guard in lab bench HTML")
	}

	// 7. POST /api/control respects request context cancellation even with huge timeout_sec
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(60*time.Millisecond, cancel)
	waitBody := strings.NewReader(`{"individual_id":"fork_ui_01","type":"set_law","payload":{"law":"predictive_hebb"},"wait":true,"timeout_sec":99999}`)
	req := httptest.NewRequest(http.MethodPost, "/api/control", waitBody).WithContext(ctx)
	recWait := httptest.NewRecorder()
	t0 := time.Now()
	h.ServeHTTP(recWait, req)
	if elapsed := time.Since(t0); elapsed > 2*time.Second {
		t.Fatalf("expected cancelled /api/control wait to return promptly, took %v", elapsed)
	}
	if recWait.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on cancelled wait, got %d (%s)", recWait.Code, recWait.Body.String())
	}
}

func TestV2SteerReferenceGuardAndValidation(t *testing.T) {
	root := t.TempDir()
	parent := "ref_steer_guard"
	setupTestV2Individual(t, root, parent, "reference", nil, 230030, []uint64{10, 20}, 6, "default", 0)
	setupTestV2Individual(t, root, "fork_steer_01", "fork", &parent, 230031, []uint64{10, 20}, 6, "default", 0)

	blockedCases := []struct {
		typ string
		pay string
	}{
		{"set_law", `{"law":"oja_bcm"}`},
		{"blend_law", `{"target_law":"predictive_hebb","alpha":0.3}`},
		{"set_modulation", `{"gain":1.4}`},
		{"set_tempo_vs_tau", `{"tempo_vs_tau":1.8}`},
		{"freeze_plasticity", `{"frozen":true}`},
		{"freeze_morphology", `{"frozen":true}`},
		{"attach_organ", `{"organ":"dino"}`},
		{"detach_organ", `{"organ":"dino"}`},
		{"inject_probe", `{"probe":"p1"}`},
	}
	for _, tc := range blockedCases {
		err := runSteer(root, []string{
			"--individual-id", parent,
			"--type", tc.typ,
			"--payload", tc.pay,
		})
		if err == nil || !strings.Contains(err.Error(), "SAFETY GUARD") {
			t.Fatalf("expected SAFETY GUARD for steer --type %s on reference without --allow-reference, got: %v", tc.typ, err)
		}
	}

	if pending, _ := listPendingCommands(filepath.Join(root, parent)); len(pending) != 0 {
		t.Fatalf("expected 0 pending commands on reference after blocked steer attempts, got %d", len(pending))
	}

	// Invalid v2 payload must still fail validation in steer
	if err := runSteer(root, []string{
		"--individual-id", "fork_steer_01",
		"--type", "set_law",
		"--payload", `{}`,
	}); err == nil {
		t.Fatal("expected validateControlPayload failure for steer set_law with empty payload")
	}

	// Valid fork steer succeeds without --allow-reference
	if err := runSteer(root, []string{
		"--individual-id", "fork_steer_01",
		"--type", "set_law",
		"--payload", `{"law":"oja_bcm"}`,
	}); err != nil {
		t.Fatalf("expected steer on fork to succeed, got: %v", err)
	}

	// Explicit --allow-reference permits steer on reference after validation
	if err := runSteer(root, []string{
		"--individual-id", parent,
		"--type", "set_law",
		"--payload", `{"law":"oja_bcm"}`,
		"--allow-reference",
	}); err != nil {
		t.Fatalf("expected steer with --allow-reference to succeed, got: %v", err)
	}
}

func TestV2FastTailDoesNotReadHistoricalChunks(t *testing.T) {
	root := t.TempDir()
	setupTestV2Individual(t, root, "ref_long_01", "reference", nil, 230040, []uint64{100, 200, 300, 400}, 8, "default", 1)

	indDir := filepath.Join(root, "ref_long_01")
	// Overwrite older chunk_000001.jsonl.gz with non-gzip sentinel bytes.
	// Any full-history decompression from tick 0 will fail on this file.
	if err := writeBytesAtomic(filepath.Join(indDir, "telemetry_chunks", "chunk_000001.jsonl.gz"), []byte("CORRUPT_HISTORICAL_CHUNK_SENTINEL"), 0o644); err != nil {
		t.Fatal(err)
	}

	tail, chunks, err := readTelemetryTailFast(indDir, 40)
	if err != nil {
		t.Fatalf("readTelemetryTailFast failed: %v", err)
	}
	if len(chunks) != 2 {
		t.Fatalf("expected 2 chunks listed, got %d", len(chunks))
	}
	if len(tail) != 2 || tail[0].Tick != 300 || tail[1].Tick != 400 {
		t.Fatalf("expected 2 rows [300,400] from newest chunk only, got %+v", tail)
	}

	rep, err := collectInspectReport(root, "ref_long_01", 40)
	if err != nil {
		t.Fatalf("collectInspectReport touched historical chunk: %v", err)
	}
	if rep.TelemetryRowCount != 4 || len(rep.TelemetryChunks) != 2 || len(rep.TelemetryTail) != 2 {
		t.Fatalf("unexpected inspect report counts: rows=%d chunks=%d tail=%d", rep.TelemetryRowCount, len(rep.TelemetryChunks), len(rep.TelemetryTail))
	}

	h := newLabBenchHandler(root)
	recInds := httptest.NewRecorder()
	h.ServeHTTP(recInds, httptest.NewRequest(http.MethodGet, "/api/individuals", nil))
	if recInds.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/individuals with sentinel historical chunk, got %d (%s)", recInds.Code, recInds.Body.String())
	}
	recLin := httptest.NewRecorder()
	h.ServeHTTP(recLin, httptest.NewRequest(http.MethodGet, "/api/lineage", nil))
	if recLin.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/lineage with sentinel historical chunk, got %d (%s)", recLin.Code, recLin.Body.String())
	}
}

func TestV2ContinuumSnapshotInspectAndOrganControl(t *testing.T) {
	root := t.TempDir()
	parent := "ref_cont_01"
	setupTestV2Individual(t, root, parent, "reference", nil, 230100, []uint64{100, 200}, 12, "default", 0)
	setupTestV2Individual(t, root, "fork_cont_01", "fork", &parent, 230101, []uint64{100, 200, 300}, 16, "oja_bcm", 0)

	// 1. Older substrate without continuum_snapshot.json loads with nil snapshot and zero error
	oldRep, err := collectInspectReport(root, parent, 2)
	if err != nil {
		t.Fatalf("collectInspectReport without continuum_snapshot.json failed: %v", err)
	}
	if len(oldRep.ContinuumSnapshot) != 0 {
		t.Fatalf("expected empty ContinuumSnapshot when absent, got %s", string(oldRep.ContinuumSnapshot))
	}

	// 2. Write rich ContinuumCore snapshot for fork_cont_01
	snapPayload := map[string]any{
		"schema_version": "1.0",
		"substrate_name": "SO19_CONTINUUM_V1",
		"tick":           300,
		"geom_version":   5,
		"law_version":    2,
		"metrics": map[string]any{
			"total_activations":        1420,
			"total_trajectories":       18,
			"active_trajectories":      4,
			"interrupted_trajectories": 2,
			"reactivated_trajectories": 3,
			"converged_trajectories":   5,
			"retrospective_revisions":  7,
			"alternative_branches":     6,
			"quiet_recombinations":     3,
			"active_nodes":             18,
			"tentative_nodes":          4,
			"dormant_nodes":            2,
			"tombstone_nodes":          3,
			"active_edges":             44,
			"splits":                   9,
			"merges":                   3,
			"prunes":                   1,
			"dim_expansions":           5,
			"mean_local_dim":           3.45,
			"effective_rank":           6.75,
			"diversity_entropy":        2.18,
			"seg_messages_sent":        84,
			"seg_messages_delivered":   81,
		},
		"seg_q_count": 3,
		"global_mod":  []float64{0.42, 0.31, 0.88, 0.55, 0.27, 0.19},
		"regions": []map[string]any{
			{"region_id": 0, "law_mix": []float64{0.65, 0.12, 0.10, 0.08, 0.05}, "omega": 1.60, "tau_sens": 0.25, "investigator_fixed": false},
			{"region_id": 1, "law_mix": []float64{0.10, 0.62, 0.14, 0.08, 0.06}, "omega": 1.25, "tau_sens": 0.85, "investigator_fixed": true},
			{"region_id": 2, "law_mix": []float64{0.08, 0.10, 0.44, 0.08, 0.30}, "omega": 0.90, "tau_sens": 0.55, "investigator_fixed": false},
			{"region_id": 3, "law_mix": []float64{0.05, 0.07, 0.12, 0.66, 0.10}, "omega": 0.45, "tau_sens": 2.40, "investigator_fixed": false},
		},
		"organs": []map[string]any{
			{"port_id": 0, "attached": true, "role": "sensory", "name": "sensory_stream_v1", "trust_weight": 0.812, "emit_count": 120, "consult_count": 300, "quiet_ticks": 12},
			{"port_id": 1, "attached": true, "role": "associative", "name": "assoc_proposal_v1", "trust_weight": 0.640, "emit_count": 48, "consult_count": 95, "quiet_ticks": 40},
			{"port_id": 2, "attached": false, "role": "none", "name": "", "trust_weight": 0.0, "emit_count": 0, "consult_count": 0, "quiet_ticks": 0},
		},
		"trajectories": []map[string]any{
			{"traj_id": 18, "status": "ACTIVE", "length": 14, "revisions": 2, "branched_from": 1390},
			{"traj_id": 17, "status": "INTERRUPTED", "length": 9, "revisions": 1, "branched_from": 1350},
		},
		"remaps": []map[string]any{
			{"old_node_id": 4, "new_node_id": 2, "from_geom_version": 3, "to_geom_version": 4, "tick": 240},
		},
	}
	if err := writeJSONAtomic(filepath.Join(root, "fork_cont_01", "continuum_snapshot.json"), snapPayload); err != nil {
		t.Fatal(err)
	}

	// 3. collectInspectReport & runInspect text summary
	rep, err := collectInspectReport(root, "fork_cont_01", 2)
	if err != nil {
		t.Fatalf("collectInspectReport with continuum_snapshot.json failed: %v", err)
	}
	if len(rep.ContinuumSnapshot) == 0 {
		t.Fatal("expected populated ContinuumSnapshot")
	}

	oldStdout := os.Stdout
	rPipe, wPipe, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = wPipe
	inspectErr := runInspect(root, []string{"--individual-id", "fork_cont_01"})
	_ = wPipe.Close()
	os.Stdout = oldStdout
	outBytes, _ := io.ReadAll(rPipe)
	_ = rPipe.Close()
	if inspectErr != nil {
		t.Fatalf("runInspect failed: %v", inspectErr)
	}
	outText := string(outBytes)
	for _, want := range []string{
		"ContinuumCore Architecture Summary:",
		"active=4  interrupted=2  reactivated=3  converged=5  retro_rev=7  alt_branches=6  quiet_recomb=3",
		"active=18  tentative=4  dormant=2  tombstone=3  edges=44  remaps=1  splits=9  merges=3  prunes=1  dim_exp=5  eff_rank=6.750",
		"GlobalMod(6D): surprise=0.420  novelty=0.310  salience=0.880  consol_drive=0.550  uncertainty=0.270  habituation=0.190",
		"R0 [learned] omega=1.600  tau_sens=0.250  law_mix=[L0=0.65 L1=0.12 L2=0.10 L3=0.08 L4=0.05]",
		"R1 [fixed] omega=1.250  tau_sens=0.850  law_mix=[L0=0.10 L1=0.62 L2=0.14 L3=0.08 L4=0.06]",
		"Organs(2):",
		"port=1  role=associative  name=assoc_proposal_v1  trust_weight=0.640  emit_count=48  consult_count=95",
		"SegMessages:  sent=84  delivered=81  queued=3",
	} {
		if !strings.Contains(outText, want) {
			t.Fatalf("inspect text missing %q;\ngot:\n%s", want, outText)
		}
	}

	// 4. HTTP Lab Bench /api/individuals & /api/individual & GET /
	h := newLabBenchHandler(root)
	recInds := httptest.NewRecorder()
	h.ServeHTTP(recInds, httptest.NewRequest(http.MethodGet, "/api/individuals", nil))
	if recInds.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/individuals, got %d", recInds.Code)
	}
	var indsResp struct {
		Count       int             `json:"count"`
		Individuals []InspectReport `json:"individuals"`
	}
	if err := json.Unmarshal(recInds.Body.Bytes(), &indsResp); err != nil {
		t.Fatalf("unmarshal /api/individuals: %v", err)
	}
	foundSnap := false
	for _, ind := range indsResp.Individuals {
		if ind.IndividualID == "fork_cont_01" && len(ind.ContinuumSnapshot) > 0 {
			foundSnap = true
		}
		if ind.IndividualID == parent && len(ind.ContinuumSnapshot) != 0 {
			t.Fatalf("expected no continuum_snapshot for %s", parent)
		}
	}
	if !foundSnap {
		t.Fatal("expected continuum_snapshot in /api/individuals for fork_cont_01")
	}

	recHTML := httptest.NewRecorder()
	h.ServeHTTP(recHTML, httptest.NewRequest(http.MethodGet, "/", nil))
	if recHTML.Code != http.StatusOK {
		t.Fatalf("expected 200 on GET /, got %d", recHTML.Code)
	}
	html := recHTML.Body.String()
	for _, wantHTML := range []string{
		"renderContinuumPanels",
		"Trajectory DAG &amp; Retrospective",
		"Morphology, Geometry &amp; Remaps",
		"Overlapping Regions &amp; Local Laws",
		"6D Modulation &amp; Organ Ports",
		"NodeRemaps:",
		"L0 FAST_SENS",
		"L4 RETRO_CREDIT",
		"consol_drive",
		"habituation",
		"quiet_ticks",
		"attach_organ",
		"detach_organ",
		"inspect_summary",
		"freeze_morphology",
	} {
		if !strings.Contains(html, wantHTML) {
			t.Fatalf("lab bench HTML missing %q", wantHTML)
		}
	}
	if strings.Contains(html, "https://") || strings.Contains(html, "http://") {
		t.Fatal("expected zero external CDN/URL references in embedded labBenchHTML")
	}

	// 5. attach_organ & detach_organ validation + reference guard (CLI & HTTP)
	if err := runControl(root, []string{
		"--individual-id", parent,
		"--type", "attach_organ",
		"--payload", `{"role":"associative","name":"assoc_v2"}`,
	}); err == nil || !strings.Contains(err.Error(), "SAFETY GUARD") {
		t.Fatalf("expected SAFETY GUARD for attach_organ on reference, got: %v", err)
	}
	if err := runControl(root, []string{
		"--individual-id", parent,
		"--type", "detach_organ",
		"--payload", `{"port_id":1}`,
	}); err == nil || !strings.Contains(err.Error(), "SAFETY GUARD") {
		t.Fatalf("expected SAFETY GUARD for detach_organ on reference, got: %v", err)
	}
	if pending, _ := listPendingCommands(filepath.Join(root, parent)); len(pending) != 0 {
		t.Fatalf("expected 0 pending commands on reference, got %d", len(pending))
	}

	for _, bad := range []struct {
		typ string
		pay string
	}{
		{"attach_organ", `{}`},
		{"attach_organ", `{"name":"assoc_v2"}`},
		{"attach_organ", `{"role":"invalid_role","name":"assoc_v2"}`},
		{"attach_organ", `{"role":"associative","name":"assoc_v2","port_id":-1}`},
		{"detach_organ", `{}`},
		{"detach_organ", `{"port_id":-2}`},
		{"detach_organ", `{"role":"bad_role"}`},
	} {
		if err := runControl(root, []string{
			"--individual-id", "fork_cont_01",
			"--type", bad.typ,
			"--payload", bad.pay,
		}); err == nil {
			t.Fatalf("expected validation error for %s %s", bad.typ, bad.pay)
		}
	}

	// HTTP 403 on reference for attach_organ & detach_organ
	for _, bodyStr := range []string{
		`{"individual_id":"ref_cont_01","type":"attach_organ","payload":{"role":"associative","name":"assoc_v2"}}`,
		`{"individual_id":"ref_cont_01","type":"detach_organ","payload":{"port_id":1}}`,
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/control", strings.NewReader(bodyStr)))
		if rec.Code != http.StatusForbidden {
			t.Fatalf("expected 403 Forbidden for %s on reference, got %d (%s)", bodyStr, rec.Code, rec.Body.String())
		}
	}

	// HTTP 200 on fork for attach_organ & detach_organ
	for _, bodyStr := range []string{
		`{"individual_id":"fork_cont_01","type":"attach_organ","payload":{"role":"associative","name":"assoc_v2"},"cmd_id":"ui-attach-1"}`,
		`{"individual_id":"fork_cont_01","type":"detach_organ","payload":{"port_id":1},"cmd_id":"ui-detach-1"}`,
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/control", strings.NewReader(bodyStr)))
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 OK for %s on fork, got %d (%s)", bodyStr, rec.Code, rec.Body.String())
		}
	}
	pendingFork, err := listPendingCommands(filepath.Join(root, "fork_cont_01"))
	if err != nil || len(pendingFork) != 2 {
		t.Fatalf("expected 2 pending organ commands on fork_cont_01, got %d err=%v", len(pendingFork), err)
	}

	// CLI --allow-reference override works for attach_organ
	if err := runControl(root, []string{
		"--individual-id", parent,
		"--type", "attach_organ",
		"--payload", `{"role":"associative","name":"assoc_v2"}`,
		"--allow-reference",
	}); err != nil {
		t.Fatalf("expected --allow-reference attach_organ to succeed, got: %v", err)
	}
}
