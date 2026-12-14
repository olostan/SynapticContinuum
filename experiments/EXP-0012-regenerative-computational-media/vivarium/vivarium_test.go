package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestMain(m *testing.M) {
	if os.Getenv("VIVARIUM_TEST_MOCK_RUNTIME") == "1" {
		os.Exit(runMockNativeRuntime(os.Args[1:]))
	}
	os.Exit(m.Run())
}

// runMockNativeRuntime implements the exact Vivarium v1.0 native binary CLI contract for tests.
func runMockNativeRuntime(args []string) int {
	fs := flag.NewFlagSet("mock-runtime", flag.ContinueOnError)
	var (
		indDir            string
		seed              uint64
		mode              string
		telemetryInterval uint64
		ckptIntervalSec   float64
		maxTicks          uint64
		maxWallSec        float64
		resumeCkpt        string
		noTelemetry       bool
		noCkpt            bool
		sc12Variant       string
	)
	fs.StringVar(&indDir, "individual-dir", "", "")
	fs.Uint64Var(&seed, "seed", 0, "")
	fs.StringVar(&mode, "mode", "run", "")
	fs.Uint64Var(&telemetryInterval, "telemetry-interval", 10, "")
	fs.Float64Var(&ckptIntervalSec, "ckpt-interval-sec", 0, "")
	fs.Uint64Var(&maxTicks, "max-ticks", 0, "")
	fs.Float64Var(&maxWallSec, "max-wall-sec", 0, "")
	fs.StringVar(&resumeCkpt, "resume-ckpt", "", "")
	fs.BoolVar(&noTelemetry, "no-telemetry", false, "")
	fs.BoolVar(&noCkpt, "no-ckpt", false, "")
	fs.StringVar(&sc12Variant, "sc12-variant", "", "")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if mode == "qualify" || mode == "verify-parity" {
		return 0
	}

	meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
	if err != nil {
		return 3
	}

	var tick uint64
	var ckptSeq uint64
	var lastCkptID *string

	if resumeCkpt != "" {
		ckptID := strings.TrimSuffix(filepath.Base(resumeCkpt), ".bin")
		v, err := verifyCheckpoint(filepath.Dir(resumeCkpt), ckptID)
		if err != nil {
			return 4
		}
		tick = v.Manifest.Tick
		ckptSeq = v.Manifest.Seq
		id := v.CkptID
		lastCkptID = &id
	}

	leaseEnv := os.Getenv("VIVARIUM_LEASE_UNTIL_UTC")
	var leasePtr *string
	if leaseEnv != "" {
		leasePtr = &leaseEnv
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGTERM, syscall.SIGINT)

	writeCkpt := func(reason string, milestone bool) string {
		if noCkpt {
			return ""
		}
		ckptSeq++
		id := fmt.Sprintf("ckpt_%06d_t%d", ckptSeq, tick)
		binName := id + ".bin"
		manName := id + ".manifest.json"
		binP := filepath.Join(indDir, "checkpoints", binName)
		manP := filepath.Join(indDir, "checkpoints", manName)
		payload := []byte(fmt.Sprintf("MOCKBIN|tick=%d|seed=%d|seq=%d", tick, seed, ckptSeq))
		_ = writeBytesAtomic(binP, payload, 0o644)
		sha := sha256Bytes(payload)
		man := CheckpointManifest{
			SchemaVersion:      SchemaVersion,
			CkptID:             id,
			Seq:                ckptSeq,
			Tick:               tick,
			IndividualID:       meta.IndividualID,
			RootID:             meta.RootID,
			BinFilename:        binName,
			BinSHA256:          sha,
			BinBytes:           int64(len(payload)),
			CreatedUTC:         utcNowISO(),
			ActiveComputeSec:   float64(tick) * 0.001,
			WallElapsedSec:     float64(tick) * 0.002,
			ExperientialEvents: tick / 2,
			SubstrateName:      meta.SubstrateName,
			SubstrateVersion:   meta.SubstrateVersion,
			Dtype:              meta.Dtype,
			Backend:            meta.Backend,
			Seed:               seed,
			IsGenesis:          ckptSeq == 1,
			IsMilestone:        milestone,
			Reason:             reason,
		}
		_ = writeJSONAtomic(manP, man)
		_ = writeJSONAtomic(filepath.Join(indDir, "checkpoints", "latest.json"), LatestCheckpoint{
			SchemaVersion:    SchemaVersion,
			CkptID:           id,
			Seq:              ckptSeq,
			Tick:             tick,
			BinFilename:      binName,
			ManifestFilename: manName,
			BinSHA256:        sha,
			UpdatedUTC:       utcNowISO(),
		})
		lastCkptID = &id
		return id
	}

	updateStatus := func(state string, exitReason *string) {
		pid := os.Getpid()
		fOK := true
		t := tick
		_ = writeJSONAtomic(filepath.Join(indDir, "status.json"), Status{
			SchemaVersion:    SchemaVersion,
			IndividualID:     meta.IndividualID,
			PID:              &pid,
			Host:             currentHost(),
			State:            state,
			LeaseUntilUTC:    leasePtr,
			LastHeartbeatUTC: utcNowISO(),
			Tick:             &t,
			FiniteOK:         &fOK,
			LastCkptID:       lastCkptID,
			ExitReason:       exitReason,
		})
	}

	updateStatus("running", nil)
	start := time.Now()
	for {
		select {
		case <-sigCh:
			writeCkpt("sigterm", false)
			r := "sigterm"
			updateStatus("stopped", &r)
			return 0
		default:
		}

		tick++
		pending, _ := listPendingCommands(indDir)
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
				AppliedTick:   tick,
				AppliedUTC:    utcNowISO(),
				Status:        "applied",
			}
			shouldStop := false
			stopCkpt := true
			switch cmd.Type {
			case "checkpoint":
				ms, _ := cmd.Payload["milestone"].(bool)
				reason, _ := cmd.Payload["reason"].(string)
				if reason == "" {
					reason = "command"
				}
				ack.Detail = writeCkpt(reason, ms)
			case "stop":
				if v, ok := cmd.Payload["checkpoint"].(bool); ok {
					stopCkpt = v
				}
				if stopCkpt {
					ack.Detail = writeCkpt("stop", false)
				}
				shouldStop = true
			case "steer_env", "noop", "inject_probe", "attach_organ", "detach_organ":
				ack.Detail = "ok"
			default:
				ack.Status = "rejected_unsupported"
			}
			ackP := filepath.Join(indDir, "acks", cmd.CmdID+".ack.json")
			_ = writeJSONAtomic(ackP, ack)
			_ = os.Remove(p)
			if shouldStop {
				r := "command_stop"
				updateStatus("stopped", &r)
				return 0
			}
		}

		if !noTelemetry && telemetryInterval > 0 && tick%telemetryInterval == 0 {
			row := TelemetryRow{
				WallUTC:            utcNowISO(),
				ActiveComputeSec:   float64(tick) * 0.001,
				WallElapsedSec:     time.Since(start).Seconds(),
				PausedSec:          0,
				Tick:               tick,
				ExperientialEvents: tick / 2,
				QuietFrac:          0.25,
				MeanAct:            0.15,
				MaxAbsAct:          0.65,
				FiniteOK:           true,
				WeightNorm:         12.5,
				ModSummary:         map[string]any{"mean": 0.1},
				PendingCmds:        len(pending),
				LastCkptID:         lastCkptID,
			}
			if b, err := jsonMarshalLine(row); err == nil {
				if f, err := os.OpenFile(filepath.Join(indDir, "telemetry.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
					_, _ = f.Write(b)
					_ = f.Close()
				}
			}
			updateStatus("running", nil)
		}

		if maxTicks > 0 && tick >= maxTicks {
			writeCkpt("max_ticks", false)
			r := "max_ticks"
			updateStatus("stopped", &r)
			return 0
		}
		if maxWallSec > 0 && time.Since(start).Seconds() >= maxWallSec {
			writeCkpt("max_wall_sec", false)
			r := "max_wall_sec"
			updateStatus("stopped", &r)
			return 0
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func jsonMarshalLine(v any) ([]byte, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

func TestVivariumLifecycleAndFork(t *testing.T) {
	t.Setenv("VIVARIUM_TEST_MOCK_RUNTIME", "1")
	root := t.TempDir()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}

	if err := runInit(root, []string{
		"--individual-id", "ref_01",
		"--substrate-name", "MockContinuum",
		"--substrate-version", "v1",
		"--binary-path", exe,
		"--seed", "228001",
		"--role", "reference",
	}); err != nil {
		t.Fatalf("init failed: %v", err)
	}

	if err := runLaunch(root, []string{
		"--individual-id", "ref_01",
		"--telemetry-interval", "2",
		"--ckpt-interval-sec", "0",
		"--lease-sec", "120",
	}); err != nil {
		t.Fatalf("launch failed: %v", err)
	}
	defer func() {
		_ = runStop(root, []string{"--individual-id", "ref_01", "--timeout-sec", "5", "--force-kill"})
	}()

	// Wait briefly for telemetry
	time.Sleep(120 * time.Millisecond)

	if err := runSteer(root, []string{
		"--individual-id", "ref_01",
		"--type", "steer_env",
		"--payload", `{"gain":1.2}`,
		"--cmd-id", "steer-idem-1",
		"--wait",
		"--timeout-sec", "5",
	}); err != nil {
		t.Fatalf("steer failed: %v", err)
	}

	// Idempotent duplicate cmd-id should succeed cleanly
	if err := runSteer(root, []string{
		"--individual-id", "ref_01",
		"--type", "steer_env",
		"--cmd-id", "steer-idem-1",
	}); err != nil {
		t.Fatalf("idempotent steer failed: %v", err)
	}

	if err := runCheckpoint(root, []string{
		"--individual-id", "ref_01",
		"--milestone",
		"--reason", "test_cp",
		"--timeout-sec", "5",
	}); err != nil {
		t.Fatalf("checkpoint failed: %v", err)
	}

	// Fork while parent keeps running, and immediately launch child!
	if err := runFork(root, []string{
		"--parent-id", "ref_01",
		"--child-id", "fork_01",
		"--seed", "228002",
		"--launch",
		"--telemetry-interval", "2",
		"--ckpt-interval-sec", "0",
		"--timeout-sec", "5",
	}); err != nil {
		t.Fatalf("fork failed: %v", err)
	}
	defer func() {
		_ = runStop(root, []string{"--individual-id", "fork_01", "--timeout-sec", "5", "--force-kill"})
	}()

	time.Sleep(80 * time.Millisecond)

	if err := runStatus(root, []string{"--json"}); err != nil {
		t.Fatalf("status failed: %v", err)
	}
	if err := runObserve(root, []string{"--individual-id", "ref_01", "--last", "3", "--json"}); err != nil {
		t.Fatalf("observe failed: %v", err)
	}

	manifestOut := filepath.Join(root, "lineage_manifest.json")
	if err := runLineage(root, []string{"--out", manifestOut}); err != nil {
		t.Fatalf("lineage failed: %v", err)
	}
	if _, err := os.Stat(manifestOut); err != nil {
		t.Fatalf("missing lineage manifest: %v", err)
	}

	// Verify child meta lineage
	childMeta, err := readJSONFile[Meta](filepath.Join(root, "fork_01", "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	if childMeta.RootID != "ref_01" || childMeta.ParentIndividualID == nil || *childMeta.ParentIndividualID != "ref_01" {
		t.Fatalf("unexpected child lineage meta: %+v", childMeta)
	}

	// Stop both cleanly
	if err := runStop(root, []string{"--individual-id", "fork_01", "--timeout-sec", "5"}); err != nil {
		t.Fatalf("stop fork failed: %v", err)
	}
	if err := runStop(root, []string{"--individual-id", "ref_01", "--timeout-sec", "5"}); err != nil {
		t.Fatalf("stop ref failed: %v", err)
	}
}

func TestQueueCapAndCorruptCheckpointRejection(t *testing.T) {
	root := t.TempDir()
	indDir := filepath.Join(root, "cap_test")
	if err := ensureIndividualDirs(indDir); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < MaxPendingCommands; i++ {
		if _, err := enqueueCommand(indDir, "noop", nil, "", 300, false); err != nil {
			t.Fatalf("enqueue %d failed: %v", i, err)
		}
	}
	if _, err := enqueueCommand(indDir, "noop", nil, "", 300, false); err == nil {
		t.Fatal("expected queue full error at 65th command")
	}

	// Corrupt checkpoint SHA-256 rejection
	ckptDir := filepath.Join(indDir, "checkpoints")
	binP := filepath.Join(ckptDir, "ckpt_000001_t10.bin")
	manP := filepath.Join(ckptDir, "ckpt_000001_t10.manifest.json")
	if err := writeBytesAtomic(binP, []byte("REAL_DATA"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(manP, CheckpointManifest{
		SchemaVersion: SchemaVersion,
		CkptID:        "ckpt_000001_t10",
		Seq:           1,
		Tick:          10,
		BinFilename:   "ckpt_000001_t10.bin",
		BinSHA256:     strings.Repeat("0", 64),
		BinBytes:      9,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyCheckpoint(ckptDir, "ckpt_000001_t10"); err == nil {
		t.Fatal("expected SHA-256 mismatch error")
	}
}

func TestWatchdogSafetyTriggers(t *testing.T) {
	t.Setenv("VIVARIUM_TEST_MOCK_RUNTIME", "1")
	root := t.TempDir()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}

	// 1. Dead PID -> marked faulted, not restarted
	if err := runInit(root, []string{
		"--individual-id", "dead_01",
		"--substrate-name", "MockContinuum",
		"--substrate-version", "v1",
		"--binary-path", exe,
		"--seed", "228010",
	}); err != nil {
		t.Fatal(err)
	}
	deadPID := 99999999
	_ = writeJSONAtomic(filepath.Join(root, "dead_01", "status.json"), Status{
		SchemaVersion:    SchemaVersion,
		IndividualID:     "dead_01",
		PID:              &deadPID,
		Host:             currentHost(),
		State:            "running",
		LastHeartbeatUTC: utcNowISO(),
	})

	// 2. Expired lease on live process -> graceful stop
	if err := runInit(root, []string{
		"--individual-id", "lease_01",
		"--substrate-name", "MockContinuum",
		"--substrate-version", "v1",
		"--binary-path", exe,
		"--seed", "228011",
	}); err != nil {
		t.Fatal(err)
	}
	pastLease := time.Now().UTC().Add(-10 * time.Second).Format(time.RFC3339)
	if err := runLaunch(root, []string{
		"--individual-id", "lease_01",
		"--telemetry-interval", "5",
		"--ckpt-interval-sec", "0",
		"--lease-until-utc", pastLease,
	}); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = runStop(root, []string{"--individual-id", "lease_01", "--timeout-sec", "3", "--force-kill"})
	}()

	time.Sleep(80 * time.Millisecond)

	summary := runWatchdogPass(root, WatchdogConfig{
		StopTimeoutSec:      5.0,
		MaxAbsAct:           1000.0,
		SeizureConsecutive:  3,
		HeartbeatTimeoutSec: 300.0,
		IgnoreHostHeadroom:  true,
	})
	actions := summary["actions"].([]map[string]any)
	if len(actions) != 2 {
		t.Fatalf("expected 2 watchdog actions, got %d: %+v", len(actions), actions)
	}

	deadSt, _ := readJSONFile[Status](filepath.Join(root, "dead_01", "status.json"))
	if deadSt.State != "faulted" {
		t.Fatalf("expected dead_01 state=faulted, got %s", deadSt.State)
	}
	leaseSt, _ := readJSONFile[Status](filepath.Join(root, "lease_01", "status.json"))
	if leaseSt.State != "stopped" {
		t.Fatalf("expected lease_01 state=stopped, got %s", leaseSt.State)
	}

	// Ensure dead_01 is NEVER auto-restarted on subsequent pass
	summary2 := runWatchdogPass(root, WatchdogConfig{
		StopTimeoutSec:     5.0,
		IgnoreHostHeadroom: true,
	})
	if got := len(summary2["actions"].([]map[string]any)); got != 0 {
		t.Fatalf("expected 0 actions on second watchdog pass, got %d (should never auto-restart faulted)", got)
	}
	_ = strconv.Itoa(0)
}

func TestSC12VariantAndWatchdogLog(t *testing.T) {
	t.Setenv("VIVARIUM_TEST_MOCK_RUNTIME", "1")
	root := t.TempDir()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	if err := runInit(root, []string{
		"--individual-id", "sc12_var_01",
		"--substrate-name", "SC12_V2_SINGLE_SCALE",
		"--substrate-version", "so12-single-scale-v1",
		"--binary-path", exe,
		"--seed", "228020",
		"--sc12-variant", "single_scale",
	}); err != nil {
		t.Fatalf("init failed: %v", err)
	}
	meta, err := readJSONFile[Meta](filepath.Join(root, "sc12_var_01", "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(meta.ExtraArgs) != 2 || meta.ExtraArgs[0] != "--sc12-variant" || meta.ExtraArgs[1] != "single_scale" {
		t.Fatalf("unexpected meta.ExtraArgs: %+v", meta.ExtraArgs)
	}
	if err := runLaunch(root, []string{
		"--individual-id", "sc12_var_01",
		"--sc12-variant", "single_scale",
		"--telemetry-interval", "2",
		"--ckpt-interval-sec", "0",
		"--lease-sec", "60",
	}); err != nil {
		t.Fatalf("launch failed: %v", err)
	}
	defer func() {
		_ = runStop(root, []string{"--individual-id", "sc12_var_01", "--timeout-sec", "5", "--force-kill"})
	}()
	time.Sleep(60 * time.Millisecond)

	logPath := filepath.Join(root, "watchdog.log")
	if err := runWatchdog(root, []string{"--once", "--ignore-host-headroom", "--log", logPath}); err != nil {
		t.Fatalf("watchdog --once --log failed: %v", err)
	}
	logBytes, err := os.ReadFile(logPath)
	if err != nil || !strings.Contains(string(logBytes), "watchdog_started") {
		t.Fatalf("expected watchdog.log with watchdog_started, got err=%v content=%q", err, string(logBytes))
	}
	if err := runStop(root, []string{"--individual-id", "sc12_var_01", "--timeout-sec", "5"}); err != nil {
		t.Fatalf("stop failed: %v", err)
	}
}

func TestLaunchRefusesDestructiveModeOnRegisteredIndividual(t *testing.T) {
	t.Setenv("VIVARIUM_TEST_MOCK_RUNTIME", "1")
	root := t.TempDir()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}

	indID := "protected_01"
	if err := runInit(root, []string{
		"--individual-id", indID,
		"--substrate-name", "MockContinuum",
		"--substrate-version", "v1",
		"--binary-path", exe,
		"--seed", "228099",
		"--role", "reference",
	}); err != nil {
		t.Fatalf("init failed: %v", err)
	}

	indDir := filepath.Join(root, indID)
	sentinelPath := filepath.Join(indDir, "checkpoints", "sentinel_keep.bin")
	sentinelWant := []byte("SO18-SENTINEL-DO-NOT-DELETE-0123456789ABCDEF\n")
	if err := writeBytesAtomic(sentinelPath, sentinelWant, 0o644); err != nil {
		t.Fatalf("write sentinel failed: %v", err)
	}

	metaPath := filepath.Join(indDir, "meta.json")
	metaWant, err := os.ReadFile(metaPath)
	if err != nil {
		t.Fatalf("read meta.json failed: %v", err)
	}

	for _, mode := range []string{"verify-parity", "test-recovery", "diag-custom"} {
		rc := dispatch([]string{
			"--root", root,
			"launch",
			"--individual-id", indID,
			"--mode", mode,
		})
		if rc == 0 {
			t.Fatalf("expected non-zero exit code for mode=%q on registered individual, got 0", mode)
		}

		err := runLaunch(root, []string{
			"--individual-id", indID,
			"--mode", mode,
		})
		if err == nil {
			t.Fatalf("expected runLaunch error for mode=%q on registered individual, got nil", mode)
		}
		if !strings.Contains(err.Error(), "remove_all") || !strings.Contains(err.Error(), "scratch directory") {
			t.Fatalf("expected safety error mentioning remove_all and scratch directory for mode=%q, got: %v", mode, err)
		}
	}

	sentinelGot, err := os.ReadFile(sentinelPath)
	if err != nil {
		t.Fatalf("sentinel file missing after refused launches: %v", err)
	}
	if !bytes.Equal(sentinelGot, sentinelWant) {
		t.Fatalf("sentinel file modified: got %q, want %q", sentinelGot, sentinelWant)
	}

	metaGot, err := os.ReadFile(metaPath)
	if err != nil {
		t.Fatalf("meta.json missing after refused launches: %v", err)
	}
	if !bytes.Equal(metaGot, metaWant) {
		t.Fatalf("meta.json modified: got %q, want %q", metaGot, metaWant)
	}

	if _, err := os.Stat(filepath.Join(indDir, "runtime.log")); !os.IsNotExist(err) {
		t.Fatalf("expected binary not to execute (no runtime.log), stat err=%v", err)
	}
}
