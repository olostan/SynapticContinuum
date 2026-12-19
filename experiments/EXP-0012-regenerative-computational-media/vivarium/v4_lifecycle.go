package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	v4CkptMagic  uint32 = 0x5634434B // "V4CK" little-endian (kCkptMagic in checkpoint_store.cpp)
	v4CkptHdrLen int64  = 32
)

var v4ValidControlTypes = map[string]bool{
	"install_law":    true,
	"ramp_law":       true,
	"pause_law":      true,
	"resume_law":     true,
	"drain_law":      true,
	"retire_law":     true,
	"rollback_law":   true,
	"set_param":      true,
	"set_modulation": true,
	"pause_lane":     true,
	"resume_lane":    true,
	"checkpoint":     true,
	"fork":           true,
	"stop":           true,
}

var v4ValidAckStatuses = map[string]bool{
	"queued":    true,
	"effective": true,
	"rejected":  true,
	"drained":   true,
	"applied":   true,
}

func isV4Individual(meta *Meta) bool {
	if meta == nil {
		return false
	}
	if strings.EqualFold(meta.SubstrateName, "continuum_v4") {
		return true
	}
	base := strings.ToLower(filepath.Base(meta.BinaryPath))
	return strings.Contains(base, "continuum_v4_run")
}

// verifyV4Checkpoint validates ckpt_latest.v4c (falling back to ckpt_prev.v4c)
// checks exact little-endian magic 0x5634434B ("V4CK"), schema_version (1 or 2),
// and file_size >= 32 + payload_len.
func verifyV4Checkpoint(ckptDir string) (string, error) {
	candidates := []string{"ckpt_latest.v4c", "ckpt_prev.v4c"}
	var errs []string
	for _, name := range candidates {
		p := filepath.Join(ckptDir, name)
		info, err := os.Stat(p)
		if err != nil {
			errs = append(errs, name+": "+err.Error())
			continue
		}
		if info.IsDir() || info.Size() < v4CkptHdrLen {
			errs = append(errs, fmt.Sprintf("%s: invalid size %d (need >=%d bytes)", name, info.Size(), v4CkptHdrLen))
			continue
		}
		f, err := os.Open(p)
		if err != nil {
			errs = append(errs, name+": "+err.Error())
			continue
		}
		var hdr [32]byte
		_, rerr := io.ReadFull(f, hdr[:])
		_ = f.Close()
		if rerr != nil {
			errs = append(errs, name+": unreadable header: "+rerr.Error())
			continue
		}
		magic := binary.LittleEndian.Uint32(hdr[0:4])
		if magic != v4CkptMagic {
			errs = append(errs, fmt.Sprintf("%s: bad magic 0x%08x (expected 0x%08x)", name, magic, v4CkptMagic))
			continue
		}
		schemaVer := binary.LittleEndian.Uint32(hdr[4:8])
		if schemaVer != 1 && schemaVer != 2 {
			errs = append(errs, fmt.Sprintf("%s: unsupported schema_version %d", name, schemaVer))
			continue
		}
		payloadLen := binary.LittleEndian.Uint64(hdr[8:16])
		if uint64(info.Size()) < uint64(v4CkptHdrLen)+payloadLen {
			errs = append(errs, fmt.Sprintf("%s: truncated file size %d < %d", name, info.Size(), uint64(v4CkptHdrLen)+payloadLen))
			continue
		}
		return p, nil
	}
	return "", fmt.Errorf("no valid V4 checkpoint in %s (%s)", ckptDir, strings.Join(errs, "; "))
}

// buildV4LaunchArgs emits ONLY V4-compatible CLI flags for continuum_v4_run.
// No legacy --resume-ckpt, --no-ckpt, --mode, or --max-ticks flags are emitted.
func buildV4LaunchArgs(indDir string, meta *Meta, opts launchOpts, resolvedCkptDir string) []string {
	backend := "cpu"
	if meta != nil && meta.Backend != "" {
		backend = meta.Backend
	}
	seed := uint64(0)
	if meta != nil {
		seed = meta.Seed
	}
	args := []string{
		"--individual-dir", indDir,
		"--backend", backend,
		"--seed", strconv.FormatUint(seed, 10),
	}
	if opts.MaxWallSec > 0 {
		args = append(args, "--duration-sec", strconv.FormatFloat(opts.MaxWallSec, 'f', -1, 64))
	}
	if opts.TelemetryInterval > 0 {
		obsSec := float64(opts.TelemetryInterval)
		if obsSec >= 100 {
			obsSec = 2.0
		}
		args = append(args, "--obs-interval-sec", strconv.FormatFloat(obsSec, 'f', -1, 64))
	}
	if opts.NoTelemetry {
		args = append(args, "--no-telemetry")
	}
	if !opts.NoCkpt {
		ckptOut := filepath.Join(indDir, "checkpoints")
		args = append(args, "--ckpt-out", ckptOut)
		if opts.CkptIntervalSec > 0 {
			args = append(args, "--ckpt-interval-sec", strconv.FormatFloat(opts.CkptIntervalSec, 'f', -1, 64))
		}
	}
	if resolvedCkptDir != "" {
		args = append(args, "--ckpt-in", resolvedCkptDir)
	} else {
		// Pass --fork-from ONLY on first start when checkpoints/ckpt_latest.v4c does not exist
		// and fork_seed/ckpt_latest.v4c is present.
		ownCkpt := filepath.Join(indDir, "checkpoints", "ckpt_latest.v4c")
		forkSeedDir := filepath.Join(indDir, "fork_seed")
		forkSeedFile := filepath.Join(forkSeedDir, "ckpt_latest.v4c")
		if _, errOwn := os.Stat(ownCkpt); errors.Is(errOwn, os.ErrNotExist) {
			if _, errSeed := os.Stat(forkSeedFile); errSeed == nil {
				args = append(args, "--fork-from", forkSeedDir)
			}
		}
	}
	if meta != nil && len(meta.ExtraArgs) > 0 {
		args = append(args, meta.ExtraArgs...)
	}
	return args
}

func validateV4ControlPayload(cmdType string, payload map[string]any) error {
	if !v4ValidControlTypes[cmdType] {
		return fmt.Errorf("unsupported V4 control type %q", cmdType)
	}
	switch cmdType {
	case "install_law", "ramp_law", "pause_law", "resume_law", "drain_law", "retire_law", "rollback_law":
		if _, ok := payload["law"]; !ok {
			if _, ok2 := payload["family"]; !ok2 {
				return fmt.Errorf("%s requires payload.law or payload.family", cmdType)
			}
		}
	case "set_param":
		if _, ok := payload["key"]; !ok {
			if _, ok2 := payload["name"]; !ok2 {
				return errors.New("set_param requires payload.key (or payload.name)")
			}
		}
	case "pause_lane", "resume_lane":
		if _, ok := payload["lane"]; !ok {
			return fmt.Errorf("%s requires payload.lane", cmdType)
		}
	case "fork":
		if _, ok := payload["child_id"]; !ok {
			return errors.New("fork requires payload.child_id")
		}
	}
	return nil
}

func enqueueV4Command(indDir, cmdType string, payload map[string]any, cmdID string, ttlSec float64) (EnqueueResult, error) {
	if !v4ValidControlTypes[cmdType] {
		return EnqueueResult{}, fmt.Errorf("unsupported V4 command type %q", cmdType)
	}
	if payload == nil {
		payload = map[string]any{}
	}
	if err := ensureIndividualDirs(indDir); err != nil {
		return EnqueueResult{}, err
	}
	var res EnqueueResult
	lockP := filepath.Join(indDir, ".commands.lock")
	err := withFileLock(lockP, func() error {
		if cmdID != "" {
			ackP := filepath.Join(indDir, "acks", cmdID+".ack.json")
			if ack, err := readJSONFile[Ack](ackP); err == nil {
				hit := "ack"
				res = EnqueueResult{IdempotentHit: &hit, CmdID: cmdID, Path: ackP, Ack: &ack}
				return nil
			}
			pending, _ := listPendingCommands(indDir)
			for _, p := range pending {
				if cmd, err := readJSONFile[Command](p); err == nil && cmd.CmdID == cmdID {
					hit := "pending"
					res = EnqueueResult{IdempotentHit: &hit, CmdID: cmdID, Path: p, Command: &cmd}
					return nil
				}
			}
		}
		pending, err := listPendingCommands(indDir)
		if err != nil {
			return err
		}
		if len(pending) >= MaxPendingCommands && cmdType != "stop" {
			return fmt.Errorf("command queue full for %s: %d/%d pending", filepath.Base(indDir), len(pending), MaxPendingCommands)
		}
		seq, err := nextCommandSeq(indDir)
		if err != nil {
			return err
		}
		resolvedID := cmdID
		if resolvedID == "" {
			resolvedID = fmt.Sprintf("v4cmd-%06d-%s", seq, randomHex(4))
		}
		cmd := Command{
			SchemaVersion: "4.0",
			CmdID:         resolvedID,
			Seq:           seq,
			Type:          cmdType,
			IssuedUTC:     utcNowISO(),
			TTLSec:        ttlSec,
			Payload:       payload,
		}
		cmdPath := filepath.Join(indDir, "commands", fmt.Sprintf("%06d_%s.cmd.json", seq, resolvedID))
		if err := writeJSONAtomic(cmdPath, cmd); err != nil {
			return err
		}
		res = EnqueueResult{CmdID: resolvedID, Path: cmdPath, Command: &cmd}
		return nil
	})
	return res, err
}

func dispatchV4Control(
	ctx context.Context,
	root, indID string,
	meta Meta,
	cmdType string,
	payload map[string]any,
	cmdID string,
	ttlSec float64,
	wait bool,
	timeoutSec float64,
	allowReference bool,
) (map[string]any, error) {
	if err := validateV4ControlPayload(cmdType, payload); err != nil {
		return nil, err
	}
	indDir := filepath.Join(root, indID)
	refOverride := false
	if meta.Role == "reference" && cmdType != "checkpoint" {
		if !allowReference {
			return nil, fmt.Errorf(
				"SAFETY GUARD: individual %q has role=\"reference\"; V4 control %q is blocked on reference individuals (fork or pass --allow-reference)",
				indID, cmdType,
			)
		}
		refOverride = true
	}
	res, err := enqueueV4Command(indDir, cmdType, payload, cmdID, ttlSec)
	if err != nil {
		return nil, err
	}
	if wait && (res.IdempotentHit == nil || *res.IdempotentHit != "ack") {
		ack, err := waitForAckContext(ctx, indDir, res.CmdID, time.Duration(timeoutSec*float64(time.Second)))
		if err != nil {
			return nil, err
		}
		if ack != nil && ack.Status != "" && !v4ValidAckStatuses[strings.ToLower(ack.Status)] {
			return nil, fmt.Errorf("unexpected V4 ack status %q for %s", ack.Status, res.CmdID)
		}
		res.Ack = ack
	}
	return map[string]any{
		"individual_id":            indID,
		"substrate":                "continuum_v4",
		"role":                     meta.Role,
		"reference_guard_override": refOverride,
		"idempotent_hit":           res.IdempotentHit,
		"cmd_id":                   res.CmdID,
		"path":                     res.Path,
		"command":                  res.Command,
		"ack":                      res.Ack,
	}, nil
}

func copyFileSimple(src, dst string) error {
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return writeBytesAtomic(dst, data, 0o644)
}

func runV4Fork(
	root, parentID, childID string,
	parentMeta Meta,
	parentRunning bool,
	timeoutSec float64,
	binPath, binSHA, cfgPath, cfgSHA, subName, subVer, backend, dtype, compiler, seedStr, role string,
	doLaunch bool,
	lOpts launchOpts,
	leaseUntil string,
	leaseHours, leaseSec float64,
) (map[string]any, error) {
	parentDir := filepath.Join(root, parentID)
	childDir := filepath.Join(root, childID)
	if parentRunning {
		enq, err := enqueueV4Command(parentDir, "checkpoint", map[string]any{"reason": "fork:" + childID}, "", maxFloat(60.0, timeoutSec+30.0))
		if err != nil {
			return nil, err
		}
		ack, err := waitForAck(parentDir, enq.CmdID, time.Duration(timeoutSec*float64(time.Second)))
		if err != nil {
			return nil, err
		}
		if ack == nil || (ack.Status != "applied" && ack.Status != "effective" && ack.Status != "ok") {
			return nil, fmt.Errorf("parent %q checkpoint before fork failed (ack=%+v)", parentID, ack)
		}
	}

	parentCkptDir := filepath.Join(parentDir, "checkpoints")
	verifiedFile, err := verifyV4Checkpoint(parentCkptDir)
	if err != nil {
		return nil, fmt.Errorf("verify parent V4 checkpoint: %w", err)
	}
	ckptSHA, _, err := sha256File(verifiedFile)
	if err != nil {
		return nil, err
	}

	if err := ensureIndividualDirs(childDir); err != nil {
		return nil, err
	}
	// Stage parent checkpoint in fork_seed/, leaving childDir/checkpoints/ empty
	// until the child writes its own first checkpoint.
	forkSeedDir := filepath.Join(childDir, "fork_seed")
	if err := os.MkdirAll(forkSeedDir, 0o755); err != nil {
		return nil, err
	}
	if err := copyFileSimple(verifiedFile, filepath.Join(forkSeedDir, "ckpt_latest.v4c")); err != nil {
		return nil, err
	}

	chosenBin := parentMeta.BinaryPath
	expectedBinSHA := parentMeta.BinarySHA256
	if binPath != "" {
		chosenBin = binPath
		expectedBinSHA = binSHA
	} else if binSHA != "" {
		expectedBinSHA = binSHA
	}
	resolvedBin, resolvedBinSHA, err := resolveBinary(chosenBin, expectedBinSHA)
	if err != nil {
		return nil, err
	}
	resolvedCfgSHA := parentMeta.ConfigSHA256
	if cfgPath != "" || cfgSHA != "" {
		resolvedCfgSHA, err = resolveConfigSHA256(cfgPath, cfgSHA)
		if err != nil {
			return nil, err
		}
	}
	childSeed := parentMeta.Seed
	if seedStr != "" {
		v, err := strconv.ParseUint(seedStr, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid --seed %q: %w", seedStr, err)
		}
		childSeed = v
	}

	ckptBase := filepath.Base(verifiedFile)
	now := utcNowISO()
	// Keep childMeta.ExtraArgs clean of --fork-from (buildV4LaunchArgs adds it only on first start).
	extra := append([]string(nil), parentMeta.ExtraArgs...)

	childMeta := Meta{
		SchemaVersion:      SchemaVersion,
		IndividualID:       childID,
		RootID:             parentMeta.RootID,
		ParentIndividualID: &parentID,
		ParentCkptID:       &ckptBase,
		ParentCkptSHA256:   &ckptSHA,
		SubstrateName:      firstNonEmpty(subName, parentMeta.SubstrateName),
		SubstrateVersion:   firstNonEmpty(subVer, parentMeta.SubstrateVersion),
		BinaryPath:         resolvedBin,
		BinarySHA256:       resolvedBinSHA,
		ConfigSHA256:       resolvedCfgSHA,
		Backend:            firstNonEmpty(backend, parentMeta.Backend),
		Dtype:              firstNonEmpty(dtype, parentMeta.Dtype),
		Compiler:           firstNonEmpty(compiler, parentMeta.Compiler),
		Host:               currentHost(),
		CreatedUTC:         now,
		Seed:               childSeed,
		Role:               role,
		ExtraArgs:          extra,
	}
	if err := writeJSONAtomic(filepath.Join(childDir, "meta.json"), childMeta); err != nil {
		return nil, err
	}

	fOK := true
	exitFork := "forked_from_parent_v4"
	childStatus := Status{
		SchemaVersion:    SchemaVersion,
		IndividualID:     childID,
		Host:             currentHost(),
		State:            "stopped",
		LastHeartbeatUTC: now,
		FiniteOK:         &fOK,
		LastCkptID:       &ckptBase,
		ExitReason:       &exitFork,
	}
	if err := writeJSONAtomic(filepath.Join(childDir, "status.json"), childStatus); err != nil {
		return nil, err
	}
	if err := updateRegistryEntry(root, childID, func(_ *RegistryEntry) RegistryEntry {
		return metaToRegistryEntry(childMeta, &childStatus)
	}); err != nil {
		return nil, err
	}

	out := map[string]any{
		"status":             "forked",
		"substrate":          "continuum_v4",
		"parent_id":          parentID,
		"child_id":           childID,
		"child_dir":          childDir,
		"fork_from_ckpt_dir": forkSeedDir,
		"parent_ckpt_file":   verifiedFile,
		"parent_ckpt_sha256": ckptSHA,
		"child_meta":         childMeta,
		"launch_hint":        buildV4LaunchArgs(childDir, &childMeta, launchOpts{Mode: "run", CkptIntervalSec: 120}, ""),
	}
	if doLaunch {
		lease, err := computeLeaseUntil(leaseUntil, leaseHours, leaseSec)
		if err != nil {
			return nil, err
		}
		lOpts.LeaseUntilUTC = lease
		lOpts.ResumeCkpt = ""
		lRes, err := launchIndividual(root, childID, lOpts)
		if err != nil {
			return nil, err
		}
		out["launch"] = lRes
	}
	return out, nil
}

// readV4StatusFallback populates tick/finite_ok from v4_telemetry_latest.json when present.
func readV4StatusFallback(indDir string, st *Status) {
	raw, err := os.ReadFile(filepath.Join(indDir, "v4_telemetry_latest.json"))
	if err != nil || !json.Valid(raw) {
		return
	}
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		return
	}
	if st.Tick == nil {
		if tk, ok := asInt64(obj["tick"]); ok && tk >= 0 {
			u := uint64(tk)
			st.Tick = &u
		}
	}
	if st.FiniteOK == nil {
		if fo, ok := obj["finite_ok"].(bool); ok {
			st.FiniteOK = &fo
		}
	}
	if st.LastHeartbeatUTC == "" {
		if wu, ok := obj["wall_utc"].(string); ok && wu != "" {
			st.LastHeartbeatUTC = wu
		}
	}
	if st.LastCkptID == nil {
		if p, err := verifyV4Checkpoint(filepath.Join(indDir, "checkpoints")); err == nil {
			b := filepath.Base(p)
			st.LastCkptID = &b
		}
	}
}
