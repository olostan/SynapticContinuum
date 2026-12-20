package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func addRootFlag(fs *flag.FlagSet, rootPtr *string) {
	fs.StringVar(rootPtr, "root", *rootPtr, "Durable vivarium root directory (default: $VIVARIUM_ROOT or ~/.local/share/synaptic-continuum/vivarium)")
}

func computeLeaseUntil(leaseUntilUTC string, leaseHours, leaseSec float64) (*string, error) {
	if leaseUntilUTC != "" {
		t, err := parseUTC(leaseUntilUTC)
		if err != nil {
			return nil, err
		}
		s := t.Format(time.RFC3339)
		return &s, nil
	}
	totalSec := leaseHours*3600.0 + leaseSec
	if totalSec > 0 {
		s := time.Now().UTC().Add(time.Duration(totalSec * float64(time.Second))).Format(time.RFC3339)
		return &s, nil
	}
	return nil, nil
}

func resolveConfigSHA256(configPath, configSHA string) (string, error) {
	if configPath != "" {
		abs, err := filepath.Abs(expandUser(configPath))
		if err != nil {
			return "", err
		}
		actual, _, err := sha256File(abs)
		if err != nil {
			return "", fmt.Errorf("hash config %s: %w", abs, err)
		}
		if configSHA != "" && configSHA != actual {
			return "", fmt.Errorf("config SHA-256 mismatch: actual %s != %s", actual, configSHA)
		}
		return actual, nil
	}
	if configSHA != "" {
		return configSHA, nil
	}
	return sha256Bytes([]byte("{}")), nil
}

func resolveBinary(binPath, expectedSHA string) (string, string, error) {
	abs, err := filepath.Abs(expandUser(binPath))
	if err != nil {
		return "", "", err
	}
	st, err := os.Stat(abs)
	if err == nil && !st.IsDir() {
		actual, _, err := sha256File(abs)
		if err != nil {
			return "", "", err
		}
		if expectedSHA != "" && expectedSHA != actual {
			return "", "", fmt.Errorf("binary SHA-256 mismatch: actual %s != %s", actual, expectedSHA)
		}
		return abs, actual, nil
	}
	if expectedSHA != "" {
		return abs, expectedSHA, nil
	}
	return "", "", fmt.Errorf("native binary not found: %s", abs)
}

func metaToRegistryEntry(meta Meta, st *Status) RegistryEntry {
	e := RegistryEntry{
		IndividualID:       meta.IndividualID,
		RootID:             meta.RootID,
		ParentIndividualID: meta.ParentIndividualID,
		ParentCkptID:       meta.ParentCkptID,
		ParentCkptSHA256:   meta.ParentCkptSHA256,
		SubstrateName:      meta.SubstrateName,
		SubstrateVersion:   meta.SubstrateVersion,
		BinaryPath:         meta.BinaryPath,
		BinarySHA256:       meta.BinarySHA256,
		ConfigSHA256:       meta.ConfigSHA256,
		Backend:            meta.Backend,
		Dtype:              meta.Dtype,
		Compiler:           meta.Compiler,
		Host:               meta.Host,
		CreatedUTC:         meta.CreatedUTC,
		Seed:               meta.Seed,
		Role:               meta.Role,
	}
	if st != nil {
		e.LastKnownState = st.State
		e.LastPID = st.PID
		e.LastHost = st.Host
		e.LeaseUntilUTC = st.LeaseUntilUTC
		e.LastHeartbeatUTC = st.LastHeartbeatUTC
	}
	return e
}

func printJSON(v any) {
	b, _ := json.MarshalIndent(v, "", "  ")
	fmt.Println(string(b))
}

func runInit(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("init", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		indID      string
		rootID     string
		subName    string
		subVer     string
		binPath    string
		binSHA     string
		cfgPath    string
		cfgSHA     string
		backend    string
		dtype      string
		compiler   string
		host       string
		seed        uint64
		hasSeed     bool
		role        string
		sc12Variant string
	)
	fs.StringVar(&indID, "individual-id", "", "Unique individual ID (required)")
	fs.StringVar(&rootID, "root-id", "", "Ancestral root ID (defaults to individual-id)")
	fs.StringVar(&subName, "substrate-name", "", "Substrate name (required)")
	fs.StringVar(&subVer, "substrate-version", "", "Substrate version (required)")
	fs.StringVar(&binPath, "binary-path", "", "Path to native binary (required)")
	fs.StringVar(&binSHA, "binary-sha256", "", "Optional expected/offline binary SHA-256")
	fs.StringVar(&cfgPath, "config-path", "", "Optional config file to hash")
	fs.StringVar(&cfgSHA, "config-sha256", "", "Optional config SHA-256")
	fs.StringVar(&backend, "backend", "cpu", "Compute backend (cpu|metal|cuda)")
	fs.StringVar(&dtype, "dtype", "f64", "Numeric dtype (f32|f64|bf16)")
	fs.StringVar(&compiler, "compiler", "unknown", "Compiler identity")
	fs.StringVar(&host, "host", "", "Host name (defaults to local hostname)")
	fs.Func("seed", "Initial uint64 seed (required)", func(s string) error {
		v, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			return err
		}
		seed = v
		hasSeed = true
		return nil
	})
	fs.StringVar(&role, "role", "experimental", "Individual role: reference|experimental|fork")
	fs.StringVar(&sc12Variant, "sc12-variant", "", "Optional SC12 variant (default|single_scale|bounded_wmat) stored in extra_args")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if indID == "" || subName == "" || subVer == "" || binPath == "" || !hasSeed {
		return errors.New("init requires --individual-id, --substrate-name, --substrate-version, --binary-path, and --seed")
	}
	if err := validateIndividualID(indID); err != nil {
		return err
	}
	if rootID == "" {
		rootID = indID
	} else if err := validateIndividualID(rootID); err != nil {
		return err
	}
	if !validRoles[role] {
		return fmt.Errorf("invalid --role %q; expected reference|experimental|fork", role)
	}

	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	indDir := filepath.Join(root, indID)
	metaP := filepath.Join(indDir, "meta.json")
	if _, err := os.Stat(metaP); err == nil {
		return fmt.Errorf("individual %q already exists at %s", indID, indDir)
	}

	resolvedBin, resolvedBinSHA, err := resolveBinary(binPath, binSHA)
	if err != nil {
		return err
	}
	resolvedCfgSHA, err := resolveConfigSHA256(cfgPath, cfgSHA)
	if err != nil {
		return err
	}
	if host == "" {
		host = currentHost()
	}

	if err := ensureIndividualDirs(indDir); err != nil {
		return err
	}
	var extraArgs []string
	if sc12Variant != "" {
		extraArgs = append(extraArgs, "--sc12-variant", sc12Variant)
	}
	now := utcNowISO()
	meta := Meta{
		SchemaVersion:    SchemaVersion,
		IndividualID:     indID,
		RootID:           rootID,
		SubstrateName:    subName,
		SubstrateVersion: subVer,
		BinaryPath:       resolvedBin,
		BinarySHA256:     resolvedBinSHA,
		ConfigSHA256:     resolvedCfgSHA,
		Backend:          backend,
		Dtype:            dtype,
		Compiler:         compiler,
		Host:             host,
		CreatedUTC:       now,
		Seed:             seed,
		Role:             role,
		ExtraArgs:        extraArgs,
	}
	if err := writeJSONAtomic(metaP, meta); err != nil {
		return err
	}

	zTick := uint64(0)
	fOK := true
	exitInit := "initialized"
	initStatus := Status{
		SchemaVersion:    SchemaVersion,
		IndividualID:     indID,
		PID:              nil,
		Host:             host,
		State:            "stopped",
		LeaseUntilUTC:    nil,
		LastHeartbeatUTC: now,
		Tick:             &zTick,
		FiniteOK:         &fOK,
		LastCkptID:       nil,
		ExitReason:       &exitInit,
	}
	if err := writeJSONAtomic(filepath.Join(indDir, "status.json"), initStatus); err != nil {
		return err
	}
	if err := updateRegistryEntry(root, indID, func(_ *RegistryEntry) RegistryEntry {
		return metaToRegistryEntry(meta, &initStatus)
	}); err != nil {
		return err
	}

	printJSON(map[string]any{
		"status":         "initialized",
		"individual_dir": indDir,
		"meta":           meta,
	})
	return nil
}

type launchOpts struct {
	Mode                string
	TelemetryInterval   uint64
	CkptIntervalSec     float64
	MaxTicks            uint64
	MaxWallSec          float64
	ResumeCkpt          string
	Fresh               bool
	NoTelemetry         bool
	NoCkpt              bool
	LeaseUntilUTC       *string
	AllowFaultedResume  bool
	AllowBinaryMismatch bool
	SC12Variant         string
}

func launchIndividual(root, indID string, opts launchOpts) (map[string]any, error) {
	indDir := filepath.Join(root, indID)
	if opts.Mode != "run" && opts.Mode != "qualify" {
		protected := false
		if _, err := os.Stat(filepath.Join(indDir, "meta.json")); err == nil {
			protected = true
		} else if _, err := os.Stat(filepath.Join(indDir, "checkpoints")); err == nil {
			protected = true
		} else if reg, err := loadRegistry(root); err == nil {
			if _, ok := reg.Individuals[indID]; ok {
				protected = true
			}
		}
		if protected || opts.Mode == "verify-parity" || opts.Mode == "test-recovery" {
			return nil, fmt.Errorf(
				"SAFETY REFUSAL: refusing --mode %q on individual %q (%s); diagnostic modes (verify-parity, test-recovery, or any mode other than run/qualify) invoke remove_all on --individual-dir and must only be run on an isolated temporary scratch directory",
				opts.Mode, indID, indDir,
			)
		}
		return nil, fmt.Errorf("invalid --mode %q; expected run|qualify (diagnostic modes invoke remove_all on --individual-dir and must only be run on an isolated temporary scratch directory)", opts.Mode)
	}
	if !validModes[opts.Mode] {
		return nil, fmt.Errorf("invalid --mode %q; expected run|qualify", opts.Mode)
	}
	meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
	if err != nil {
		return nil, fmt.Errorf("read meta.json for %q: %w", indID, err)
	}

	statusP := filepath.Join(indDir, "status.json")
	curStatus, _ := readJSONFile[Status](statusP)
	if (curStatus.State == "running" || curStatus.State == "paused") &&
		(curStatus.Host == "" || curStatus.Host == currentHost()) &&
		isPIDAlive(curStatus.PID) {
		return nil, fmt.Errorf("individual %q is already running (pid=%d)", indID, *curStatus.PID)
	}
	if curStatus.State == "faulted" && !opts.AllowFaultedResume {
		return nil, fmt.Errorf("refusing to launch faulted individual %q (pass --allow-faulted-resume to override)", indID)
	}

	actualBinSHA, _, err := sha256File(meta.BinaryPath)
	if err != nil {
		return nil, fmt.Errorf("binary missing or unreadable at %s: %w", meta.BinaryPath, err)
	}
	if !opts.AllowBinaryMismatch && actualBinSHA != meta.BinarySHA256 {
		return nil, fmt.Errorf("binary SHA-256 mismatch for %s: current %s != meta %s", meta.BinaryPath, actualBinSHA, meta.BinarySHA256)
	}

	var resolvedResume string
	isV4 := isV4Individual(&meta)
	if isV4 {
		ckptDir := filepath.Join(indDir, "checkpoints")
		if opts.ResumeCkpt != "" {
			rp, err := filepath.Abs(expandUser(opts.ResumeCkpt))
			if err != nil {
				return nil, err
			}
			dir := rp
			if fi, statErr := os.Stat(rp); statErr == nil && !fi.IsDir() {
				dir = filepath.Dir(rp)
			}
			if _, err := verifyV4Checkpoint(dir); err != nil {
				return nil, fmt.Errorf("verify V4 resume checkpoint: %w", err)
			}
			resolvedResume = dir
		} else if !opts.Fresh {
			if _, err := verifyV4Checkpoint(ckptDir); err == nil {
				resolvedResume = ckptDir
			}
		}
	} else if opts.ResumeCkpt != "" {
		rp, err := filepath.Abs(expandUser(opts.ResumeCkpt))
		if err != nil {
			return nil, err
		}
		ckptID := strings.TrimSuffix(filepath.Base(rp), ".bin")
		if _, err := verifyCheckpoint(filepath.Dir(rp), ckptID); err != nil {
			return nil, fmt.Errorf("verify resume checkpoint: %w", err)
		}
		resolvedResume = rp
	} else if !opts.Fresh {
		latestP := filepath.Join(indDir, "checkpoints", "latest.json")
		if _, err := os.Stat(latestP); err == nil {
			v, err := verifyCheckpoint(filepath.Join(indDir, "checkpoints"), "")
			if err != nil {
				return nil, fmt.Errorf("verify latest checkpoint: %w", err)
			}
			resolvedResume = v.BinPath
		}
	}

	var cmdArgs []string
	if isV4 {
		cmdArgs = buildV4LaunchArgs(indDir, &meta, opts, resolvedResume)
	} else {
		cmdArgs = []string{
		"--individual-dir", indDir,
		"--seed", strconv.FormatUint(meta.Seed, 10),
		"--mode", opts.Mode,
		"--telemetry-interval", strconv.FormatUint(opts.TelemetryInterval, 10),
		"--ckpt-interval-sec", strconv.FormatFloat(opts.CkptIntervalSec, 'f', -1, 64),
		"--max-ticks", strconv.FormatUint(opts.MaxTicks, 10),
		"--max-wall-sec", strconv.FormatFloat(opts.MaxWallSec, 'f', -1, 64),
	}
	if resolvedResume != "" {
		cmdArgs = append(cmdArgs, "--resume-ckpt", resolvedResume)
	}
	if opts.NoTelemetry {
		cmdArgs = append(cmdArgs, "--no-telemetry")
	}
	if opts.NoCkpt {
		cmdArgs = append(cmdArgs, "--no-ckpt")
	}
	if meta.Backend != "" &&
		(meta.SubstrateName == "SO19_CONTINUUM_V2" ||
			strings.Contains(strings.ToLower(filepath.Base(meta.BinaryPath)), "continuum_v2")) {
		hasBackendArg := false
		for _, a := range meta.ExtraArgs {
			if a == "--backend" || strings.HasPrefix(a, "--backend=") {
				hasBackendArg = true
				break
			}
		}
		if !hasBackendArg {
			cmdArgs = append(cmdArgs, "--backend", meta.Backend)
		}
	}
	if len(meta.ExtraArgs) > 0 {
		for i := 0; i < len(meta.ExtraArgs); i++ {
			if opts.SC12Variant != "" && meta.ExtraArgs[i] == "--sc12-variant" && i+1 < len(meta.ExtraArgs) {
				i++
				continue
			}
			cmdArgs = append(cmdArgs, meta.ExtraArgs[i])
		}
	}
	if opts.SC12Variant != "" {
		cmdArgs = append(cmdArgs, "--sc12-variant", opts.SC12Variant)
	}
	}

	logP := filepath.Join(indDir, "runtime.log")
	logF, err := os.OpenFile(logP, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	defer logF.Close()

	devNull, err := os.Open(os.DevNull)
	if err != nil {
		return nil, err
	}
	defer devNull.Close()

	cmd := exec.Command(meta.BinaryPath, cmdArgs...)
	cmd.Dir = indDir
	cmd.Stdin = devNull
	cmd.Stdout = logF
	cmd.Stderr = logF
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}

	env := os.Environ()
	filteredEnv := make([]string, 0, len(env)+1)
	for _, kv := range env {
		if !strings.HasPrefix(kv, "VIVARIUM_LEASE_UNTIL_UTC=") {
			filteredEnv = append(filteredEnv, kv)
		}
	}
	if opts.LeaseUntilUTC != nil {
		filteredEnv = append(filteredEnv, "VIVARIUM_LEASE_UNTIL_UTC="+*opts.LeaseUntilUTC)
	}
	cmd.Env = filteredEnv

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start binary: %w", err)
	}
	pid := cmd.Process.Pid
	_ = cmd.Process.Release()

	now := utcNowISO()
	fOK := true
	newStatus := Status{
		SchemaVersion:    SchemaVersion,
		IndividualID:     indID,
		PID:              &pid,
		Host:             currentHost(),
		State:            "running",
		LeaseUntilUTC:    opts.LeaseUntilUTC,
		LastHeartbeatUTC: now,
		Tick:             curStatus.Tick,
		FiniteOK:         &fOK,
		LastCkptID:       curStatus.LastCkptID,
		ExitReason:       nil,
	}
	if err := writeJSONAtomic(statusP, newStatus); err != nil {
		return nil, err
	}
	if err := updateRegistryEntry(root, indID, func(_ *RegistryEntry) RegistryEntry {
		return metaToRegistryEntry(meta, &newStatus)
	}); err != nil {
		return nil, err
	}

	return map[string]any{
		"status":          "launched",
		"individual_id":   indID,
		"pid":             pid,
		"host":            currentHost(),
		"mode":            opts.Mode,
		"resume_ckpt":     nullableStr(resolvedResume),
		"lease_until_utc": opts.LeaseUntilUTC,
		"log_path":        logP,
		"command":         append([]string{meta.BinaryPath}, cmdArgs...),
	}, nil
}

func nullableStr(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

func runLaunch(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("launch", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		indID         string
		opts          launchOpts
		leaseUntil    string
		leaseHours    float64
		leaseSec      float64
	)
	fs.StringVar(&indID, "individual-id", "", "Individual ID (required)")
	fs.StringVar(&opts.Mode, "mode", "run", "Mode: run|qualify (diagnostic modes disallowed on registered individuals)")
	fs.Uint64Var(&opts.TelemetryInterval, "telemetry-interval", 1000, "Telemetry interval in ticks")
	fs.Float64Var(&opts.CkptIntervalSec, "ckpt-interval-sec", 300.0, "Checkpoint interval in seconds")
	fs.Uint64Var(&opts.MaxTicks, "max-ticks", 0, "Max ticks (0 = unlimited)")
	fs.Float64Var(&opts.MaxWallSec, "max-wall-sec", 0.0, "Max wall seconds (0 = unlimited)")
	fs.StringVar(&opts.ResumeCkpt, "resume-ckpt", "", "Explicit checkpoint .bin path")
	fs.BoolVar(&opts.Fresh, "fresh", false, "Ignore latest.json and start fresh")
	fs.BoolVar(&opts.NoTelemetry, "no-telemetry", false, "Disable telemetry writes")
	fs.BoolVar(&opts.NoCkpt, "no-ckpt", false, "Disable checkpoint writes")
	fs.StringVar(&leaseUntil, "lease-until-utc", "", "Hard lease deadline (ISO-8601 UTC)")
	fs.Float64Var(&leaseHours, "lease-hours", 0, "Lease duration in hours")
	fs.Float64Var(&leaseSec, "lease-sec", 0, "Lease duration in seconds")
	fs.BoolVar(&opts.AllowFaultedResume, "allow-faulted-resume", false, "Allow launching an individual in faulted state")
	fs.BoolVar(&opts.AllowBinaryMismatch, "allow-binary-mismatch", false, "Allow binary SHA-256 drift from meta.json")
	fs.StringVar(&opts.SC12Variant, "sc12-variant", "", "Optional SC12 variant (default|single_scale|bounded_wmat) forwarded to binary")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if indID == "" {
		return errors.New("launch requires --individual-id")
	}
	if err := validateIndividualID(indID); err != nil {
		return err
	}
	lease, err := computeLeaseUntil(leaseUntil, leaseHours, leaseSec)
	if err != nil {
		return err
	}
	opts.LeaseUntilUTC = lease

	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	res, err := launchIndividual(root, indID, opts)
	if err != nil {
		return err
	}
	printJSON(res)
	return nil
}

type IndividualStatusRow struct {
	IndividualID       string   `json:"individual_id"`
	RootID             string   `json:"root_id"`
	Role               string   `json:"role"`
	Substrate          string   `json:"substrate"`
	State              string   `json:"state"`
	EffectiveState     string   `json:"effective_state"`
	PID                *int     `json:"pid"`
	Host               string   `json:"host"`
	PIDAlive           *bool    `json:"pid_alive"`
	WallAgeSec         *float64 `json:"wall_age_sec"`
	WallElapsedSec     *float64 `json:"wall_elapsed_sec"`
	ActiveComputeSec   *float64 `json:"active_compute_sec"`
	Tick               *uint64  `json:"tick"`
	FiniteOK           *bool    `json:"finite_ok"`
	QuietFrac          *float64 `json:"quiet_frac"`
	MaxAbsAct          *float64 `json:"max_abs_act"`
	PendingCmds        int      `json:"pending_cmds"`
	LastCkptID         *string  `json:"last_ckpt_id"`
	LeaseUntilUTC      *string  `json:"lease_until_utc"`
	LeaseRemainingSec  *float64 `json:"lease_remaining_sec"`
	LastHeartbeatUTC   string   `json:"last_heartbeat_utc"`
	Health             string   `json:"health"`
}

func collectIndividualStatus(root, indID string) IndividualStatusRow {
	indDir := filepath.Join(root, indID)
	telTail, _ := readTelemetryTail(indDir, 1)
	return collectIndividualStatusWithTail(root, indID, telTail)
}

func collectIndividualStatusWithTail(root, indID string, telTail []TelemetryRow) IndividualStatusRow {
	indDir := filepath.Join(root, indID)
	meta, _ := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
	st, stErr := readJSONFile[Status](filepath.Join(indDir, "status.json"))
	pending, _ := listPendingCommands(indDir)

	rawState := st.State
	if stErr != nil || rawState == "" {
		rawState = "unknown"
	}
	host := st.Host
	if host == "" {
		host = meta.Host
	}
	sameHost := host == "" || host == currentHost()
	var pidAlive *bool
	if sameHost && st.PID != nil {
		v := isPIDAlive(st.PID)
		pidAlive = &v
	}

	effState := rawState
	if (rawState == "running" || rawState == "paused") && pidAlive != nil && !*pidAlive {
		effState = rawState + "(DEAD_PID)"
	}

	now := time.Now().UTC()
	var wallAgeSec *float64
	if meta.CreatedUTC != "" {
		if t, err := parseUTC(meta.CreatedUTC); err == nil {
			v := now.Sub(t).Seconds()
			wallAgeSec = &v
		}
	}
	var leaseRemSec *float64
	if st.LeaseUntilUTC != nil && *st.LeaseUntilUTC != "" {
		if t, err := parseUTC(*st.LeaseUntilUTC); err == nil {
			v := t.Sub(now).Seconds()
			leaseRemSec = &v
		}
	}

	if len(telTail) == 0 && isV4Individual(&meta) {
		readV4StatusFallback(indDir, &st)
	}
	tick := st.Tick
	finiteOK := st.FiniteOK
	lastCkptID := st.LastCkptID
	var actSec, wallElapsed, quietFrac, maxAbs *float64
	if len(telTail) > 0 {
		lt := telTail[len(telTail)-1]
		t := lt.Tick
		tick = &t
		ac := lt.ActiveComputeSec
		actSec = &ac
		we := lt.WallElapsedSec
		wallElapsed = &we
		qf := lt.QuietFrac
		quietFrac = &qf
		ma := lt.MaxAbsAct
		maxAbs = &ma
		fo := lt.FiniteOK
		finiteOK = &fo
		if lt.LastCkptID != nil {
			lastCkptID = lt.LastCkptID
		}
	}

	health := "ok"
	if rawState == "faulted" || (finiteOK != nil && !*finiteOK) {
		health = "FAULTED"
	} else if pidAlive != nil && !*pidAlive && (rawState == "running" || rawState == "paused") {
		health = "DEAD_PID"
	} else if leaseRemSec != nil && *leaseRemSec <= 0 && rawState == "running" {
		health = "LEASE_EXPIRED"
	}

	return IndividualStatusRow{
		IndividualID:      indID,
		RootID:            meta.RootID,
		Role:              meta.Role,
		Substrate:         meta.SubstrateName,
		State:             rawState,
		EffectiveState:    effState,
		PID:               st.PID,
		Host:              host,
		PIDAlive:          pidAlive,
		WallAgeSec:        wallAgeSec,
		WallElapsedSec:    wallElapsed,
		ActiveComputeSec:  actSec,
		Tick:              tick,
		FiniteOK:          finiteOK,
		QuietFrac:         quietFrac,
		MaxAbsAct:         maxAbs,
		PendingCmds:       len(pending),
		LastCkptID:        lastCkptID,
		LeaseUntilUTC:     st.LeaseUntilUTC,
		LeaseRemainingSec: leaseRemSec,
		LastHeartbeatUTC:  st.LastHeartbeatUTC,
		Health:            health,
	}
}

func formatDuration(sec *float64) string {
	if sec == nil {
		return "-"
	}
	s := int(*sec)
	if s < 0 {
		s = 0
	}
	h := s / 3600
	m := (s % 3600) / 60
	ss := s % 60
	return fmt.Sprintf("%02d:%02d:%02d", h, m, ss)
}

func discoverIndividualIDs(root string) ([]string, error) {
	reg, err := loadRegistry(root)
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	for id := range reg.Individuals {
		seen[id] = true
	}
	if entries, err := os.ReadDir(root); err == nil {
		for _, e := range entries {
			if e.IsDir() {
				if _, err := os.Stat(filepath.Join(root, e.Name(), "meta.json")); err == nil {
					seen[e.Name()] = true
				}
			}
		}
	}
	ids := make([]string, 0, len(seen))
	for id := range seen {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids, nil
}

func runStatus(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var indID string
	var asJSON bool
	fs.StringVar(&indID, "individual-id", "", "Optional single individual ID")
	fs.BoolVar(&asJSON, "json", false, "Emit JSON output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	var ids []string
	if indID != "" {
		if err := validateIndividualID(indID); err != nil {
			return err
		}
		if _, err := os.Stat(filepath.Join(root, indID)); err != nil {
			return fmt.Errorf("individual %q not found under %s", indID, root)
		}
		ids = []string{indID}
	} else {
		ids, err = discoverIndividualIDs(root)
		if err != nil {
			return err
		}
	}

	rows := make([]IndividualStatusRow, 0, len(ids))
	for _, id := range ids {
		rows = append(rows, collectIndividualStatus(root, id))
	}
	if asJSON {
		printJSON(map[string]any{"root": root, "individuals": rows})
		return nil
	}
	if len(rows) == 0 {
		fmt.Printf("No individuals registered under %s\n", root)
		return nil
	}
	header := fmt.Sprintf("%-20s %-12s %-18s %-8s %-6s %-9s %-9s %-10s %-14s %s",
		"ID", "ROLE", "STATE", "PID", "ALIVE", "WALL_AGE", "ACT_SEC", "TICKS", "HEALTH", "PENDING")
	fmt.Println(header)
	fmt.Println(strings.Repeat("-", len(header)))
	for _, r := range rows {
		pidS := "-"
		if r.PID != nil {
			pidS = strconv.Itoa(*r.PID)
		}
		aliveS := "-"
		if r.PIDAlive != nil {
			if *r.PIDAlive {
				aliveS = "yes"
			} else {
				aliveS = "no"
			}
		}
		actS := "-"
		if r.ActiveComputeSec != nil {
			actS = fmt.Sprintf("%.1f", *r.ActiveComputeSec)
		}
		ticksS := "-"
		if r.Tick != nil {
			ticksS = strconv.FormatUint(*r.Tick, 10)
		}
		roleS := r.Role
		if roleS == "" {
			roleS = "-"
		}
		fmt.Printf("%-20s %-12s %-18s %-8s %-6s %-9s %-9s %-10s %-14s %d\n",
			r.IndividualID, roleS, r.EffectiveState, pidS, aliveS,
			formatDuration(r.WallAgeSec), actS, ticksS, r.Health, r.PendingCmds)
	}
	return nil
}

func runObserve(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("observe", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var indID string
	var lastK int
	var asJSON bool
	fs.StringVar(&indID, "individual-id", "", "Individual ID (required)")
	fs.IntVar(&lastK, "last", 10, "Number of trailing telemetry rows to show")
	fs.BoolVar(&asJSON, "json", false, "Emit JSON envelope")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if indID == "" {
		return errors.New("observe requires --individual-id")
	}
	if err := validateIndividualID(indID); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	indDir := filepath.Join(root, indID)
	if _, err := os.Stat(indDir); err != nil {
		return fmt.Errorf("individual %q not found at %s", indID, indDir)
	}
	rows, err := readTelemetryTail(indDir, lastK)
	if err != nil {
		return err
	}
	if asJSON {
		if rows == nil {
			rows = []TelemetryRow{}
		}
		printJSON(map[string]any{"individual_id": indID, "count": len(rows), "rows": rows})
		return nil
	}
	if len(rows) == 0 {
		fmt.Printf("No telemetry rows recorded for %s\n", indID)
		return nil
	}
	for _, r := range rows {
		b, _ := json.Marshal(r)
		fmt.Println(string(b))
	}
	return nil
}

func parsePayload(raw string) (map[string]any, error) {
	var data []byte
	if strings.HasPrefix(raw, "@") {
		b, err := os.ReadFile(expandUser(raw[1:]))
		if err != nil {
			return nil, err
		}
		data = b
	} else {
		data = []byte(raw)
	}
	var obj map[string]any
	if err := json.Unmarshal(data, &obj); err != nil {
		return nil, fmt.Errorf("invalid payload JSON object: %w", err)
	}
	if obj == nil {
		obj = map[string]any{}
	}
	return obj, nil
}

func isReferenceGuardedSteerCmd(cmdType string) bool {
	switch cmdType {
	case "set_law", "blend_law", "set_modulation", "set_tempo_vs_tau",
		"set_region_cadence", "set_history_influence", "set_branch_budget",
		"set_temporal_decay", "set_freeze_mask",
		"freeze_plasticity", "freeze_morphology",
		"attach_organ", "detach_organ", "inject_probe":
		return true
	default:
		return false
	}
}

func runSteer(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("steer", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		indID          string
		cmdType        string
		payloadRaw     string
		cmdID          string
		ttlSec         float64
		wait           bool
		timeoutSec     float64
		allowReference bool
	)
	fs.StringVar(&indID, "individual-id", "", "Individual ID (required)")
	fs.StringVar(&cmdType, "type", "", "Command type: checkpoint|stop|steer_env|attach_organ|detach_organ|inject_probe|noop")
	fs.StringVar(&payloadRaw, "payload", "{}", "JSON object string or @path/to/file.json")
	fs.StringVar(&cmdID, "cmd-id", "", "Optional explicit idempotency cmd_id")
	fs.Float64Var(&ttlSec, "ttl-sec", 300.0, "Command TTL in seconds")
	fs.BoolVar(&wait, "wait", false, "Wait for ack")
	fs.Float64Var(&timeoutSec, "timeout-sec", 30.0, "Ack wait timeout in seconds")
	fs.BoolVar(&allowReference, "allow-reference", false, "Allow mutating command on role=reference individual (explicit override)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if indID == "" || cmdType == "" {
		return errors.New("steer requires --individual-id and --type")
	}
	if err := validateIndividualID(indID); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	indDir := filepath.Join(root, indID)
	meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
	if err != nil {
		return fmt.Errorf("individual %q not initialized at %s", indID, indDir)
	}
	payload, err := parsePayload(payloadRaw)
	if err != nil {
		return err
	}
	if isV4Individual(&meta) {
		out, err := dispatchV4Control(context.Background(), root, indID, meta, cmdType, payload, cmdID, ttlSec, wait, timeoutSec, allowReference)
		if err != nil {
			return err
		}
		printJSON(out)
		return nil
	}
	if validControlTypes[cmdType] {
		if err := validateControlPayload(cmdType, payload); err != nil {
			return err
		}
	}
	if meta.Role == "reference" && isReferenceGuardedSteerCmd(cmdType) {
		if !allowReference {
			return fmt.Errorf(
				"SAFETY GUARD: individual %q has role=\"reference\"; mutating command %q is blocked via steer on reference individuals (use a fork or pass --allow-reference to override)",
				indID, cmdType,
			)
		}
		fmt.Fprintf(os.Stderr, "WARNING: --allow-reference override used via steer for %s on reference individual %s\n", cmdType, indID)
	}
	res, err := enqueueCommand(indDir, cmdType, payload, cmdID, ttlSec, false)
	if err != nil {
		return err
	}
	if wait && (res.IdempotentHit == nil || *res.IdempotentHit != "ack") {
		ack, err := waitForAck(indDir, res.CmdID, time.Duration(timeoutSec*float64(time.Second)))
		if err != nil {
			return err
		}
		res.Ack = ack
	}
	printJSON(res)
	return nil
}

func runCheckpoint(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("checkpoint", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		indID      string
		milestone  bool
		reason     string
		cmdID      string
		ttlSec     float64
		noWait     bool
		timeoutSec float64
	)
	fs.StringVar(&indID, "individual-id", "", "Individual ID (required)")
	fs.BoolVar(&milestone, "milestone", false, "Pin checkpoint as milestone under retention policy")
	fs.StringVar(&reason, "reason", "manual", "Checkpoint reason")
	fs.StringVar(&cmdID, "cmd-id", "", "Optional explicit idempotency cmd_id")
	fs.Float64Var(&ttlSec, "ttl-sec", 300.0, "Command TTL in seconds")
	fs.BoolVar(&noWait, "no-wait", false, "Return cmd_id immediately without waiting for ack")
	fs.Float64Var(&timeoutSec, "timeout-sec", 30.0, "Ack wait timeout in seconds")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if indID == "" {
		return errors.New("checkpoint requires --individual-id")
	}
	if err := validateIndividualID(indID); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	indDir := filepath.Join(root, indID)
	meta, metaErr := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
	if metaErr != nil {
		return fmt.Errorf("individual %q not initialized at %s", indID, indDir)
	}
	if isV4Individual(&meta) {
		enq, err := enqueueV4Command(indDir, "checkpoint", map[string]any{"milestone": milestone, "reason": reason}, cmdID, ttlSec)
		if err != nil {
			return err
		}
		if noWait {
			printJSON(enq)
			return nil
		}
		ack, err := waitForAck(indDir, enq.CmdID, time.Duration(timeoutSec*float64(time.Second)))
		if err != nil {
			return err
		}
		enq.Ack = ack
		if ack == nil {
			printJSON(enq)
			return fmt.Errorf("timed out waiting for V4 checkpoint ack %s", enq.CmdID)
		}
		if ack.Status != "effective" && ack.Status != "applied" && ack.Status != "ok" {
			printJSON(enq)
			return fmt.Errorf("V4 checkpoint command %s failed with status %s (%s)", enq.CmdID, ack.Status, ack.Detail)
		}
		vp, err := verifyV4Checkpoint(filepath.Join(indDir, "checkpoints"))
		if err != nil {
			printJSON(enq)
			return err
		}
		sha, sz, _ := sha256File(vp)
		printJSON(map[string]any{
			"cmd_id":         enq.CmdID,
			"idempotent_hit": enq.IdempotentHit,
			"ack":            ack,
			"verified_checkpoint": map[string]any{
				"ckpt_id":    filepath.Base(vp),
				"bin_sha256": sha,
				"bin_bytes":  sz,
			},
		})
		return nil
	}
	enq, err := enqueueCommand(
		indDir,
		"checkpoint",
		map[string]any{"milestone": milestone, "reason": reason},
		cmdID,
		ttlSec,
		false,
	)
	if err != nil {
		return err
	}
	if noWait {
		printJSON(enq)
		return nil
	}
	ack, err := waitForAck(indDir, enq.CmdID, time.Duration(timeoutSec*float64(time.Second)))
	if err != nil {
		return err
	}
	enq.Ack = ack
	if ack == nil {
		printJSON(enq)
		return fmt.Errorf("timed out waiting for checkpoint ack %s", enq.CmdID)
	}
	if ack.Status != "applied" {
		printJSON(enq)
		return fmt.Errorf("checkpoint command %s failed with status %s (%s)", enq.CmdID, ack.Status, ack.Detail)
	}
	v, err := verifyCheckpoint(filepath.Join(indDir, "checkpoints"), ack.Detail)
	if err != nil {
		printJSON(enq)
		return err
	}
	printJSON(map[string]any{
		"cmd_id":        enq.CmdID,
		"idempotent_hit": enq.IdempotentHit,
		"ack":           ack,
		"verified_checkpoint": map[string]any{
			"ckpt_id":    v.CkptID,
			"bin_sha256": v.BinSHA256,
			"bin_bytes":  v.BinBytes,
		},
	})
	return nil
}

func copyFileAtomicAndVerify(srcPath, dstPath, expectedSHA string) error {
	dir := filepath.Dir(dstPath)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, fmt.Sprintf(".%s.tmp.%d.*", filepath.Base(dstPath), os.Getpid()))
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()

	src, err := os.Open(srcPath)
	if err != nil {
		_ = tmp.Close()
		return err
	}
	if _, err := io.Copy(tmp, src); err != nil {
		_ = src.Close()
		_ = tmp.Close()
		return err
	}
	_ = src.Close()
	if err := tmp.Chmod(0o644); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, dstPath); err != nil {
		return err
	}
	cleanup = false
	actualSHA, _, err := sha256File(dstPath)
	if err != nil {
		return err
	}
	if actualSHA != expectedSHA {
		return fmt.Errorf("copied file SHA-256 mismatch (%s != %s)", actualSHA, expectedSHA)
	}
	return nil
}

func runFork(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("fork", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		parentID     string
		childID      string
		fromCkpt     string
		useLatest    bool
		seedStr      string
		role         string
		binPath      string
		binSHA       string
		cfgPath      string
		cfgSHA       string
		subName      string
		subVer       string
		backend      string
		dtype        string
		compiler     string
		timeoutSec   float64
		doLaunch     bool
		lOpts        launchOpts
		leaseUntil   string
		leaseHours   float64
		leaseSec     float64
	)
	fs.StringVar(&parentID, "parent-id", "", "Parent individual ID (required)")
	fs.StringVar(&childID, "child-id", "", "New child individual ID (required)")
	fs.StringVar(&fromCkpt, "from-ckpt", "", "Specific parent ckpt_id (default: fresh checkpoint if running, else latest)")
	fs.BoolVar(&useLatest, "use-latest", false, "Use parent latest.json without requesting a new checkpoint")
	fs.StringVar(&seedStr, "seed", "", "Optional uint64 seed for child (defaults to parent seed)")
	fs.StringVar(&role, "role", "fork", "Child role: reference|experimental|fork")
	fs.StringVar(&binPath, "binary-path", "", "Optional override binary path for child")
	fs.StringVar(&binSHA, "binary-sha256", "", "Optional override binary SHA-256")
	fs.StringVar(&cfgPath, "config-path", "", "Optional config file override")
	fs.StringVar(&cfgSHA, "config-sha256", "", "Optional config SHA-256 override")
	fs.StringVar(&subName, "substrate-name", "", "Optional substrate name override")
	fs.StringVar(&subVer, "substrate-version", "", "Optional substrate version override")
	fs.StringVar(&backend, "backend", "", "Optional backend override")
	fs.StringVar(&dtype, "dtype", "", "Optional dtype override")
	fs.StringVar(&compiler, "compiler", "", "Optional compiler override")
	fs.Float64Var(&timeoutSec, "timeout-sec", 30.0, "Checkpoint ack timeout if parent is running")
	fs.BoolVar(&doLaunch, "launch", false, "Immediately launch child resuming from forked checkpoint")
	fs.StringVar(&lOpts.Mode, "mode", "run", "Launch mode if --launch is set (run|qualify)")
	fs.Uint64Var(&lOpts.TelemetryInterval, "telemetry-interval", 1000, "Telemetry interval if --launch is set")
	fs.Float64Var(&lOpts.CkptIntervalSec, "ckpt-interval-sec", 300.0, "Checkpoint interval if --launch is set")
	fs.Uint64Var(&lOpts.MaxTicks, "max-ticks", 0, "Max ticks if --launch is set")
	fs.Float64Var(&lOpts.MaxWallSec, "max-wall-sec", 0.0, "Max wall sec if --launch is set")
	fs.BoolVar(&lOpts.NoTelemetry, "no-telemetry", false, "Disable telemetry if --launch is set")
	fs.BoolVar(&lOpts.NoCkpt, "no-ckpt", false, "Disable checkpoints if --launch is set")
	fs.StringVar(&leaseUntil, "lease-until-utc", "", "Lease deadline if --launch is set")
	fs.Float64Var(&leaseHours, "lease-hours", 0, "Lease hours if --launch is set")
	fs.Float64Var(&leaseSec, "lease-sec", 0, "Lease seconds if --launch is set")
	fs.StringVar(&lOpts.SC12Variant, "sc12-variant", "", "Optional SC12 variant forwarded if --launch is set")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if parentID == "" || childID == "" {
		return errors.New("fork requires --parent-id and --child-id")
	}
	if err := validateIndividualID(parentID); err != nil {
		return err
	}
	if err := validateIndividualID(childID); err != nil {
		return err
	}
	if !validRoles[role] {
		return fmt.Errorf("invalid --role %q", role)
	}

	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	parentDir := filepath.Join(root, parentID)
	childDir := filepath.Join(root, childID)

	parentMeta, err := readJSONFile[Meta](filepath.Join(parentDir, "meta.json"))
	if err != nil {
		return fmt.Errorf("parent %q not initialized: %w", parentID, err)
	}
	if _, err := os.Stat(filepath.Join(childDir, "meta.json")); err == nil {
		return fmt.Errorf("child %q already exists at %s", childID, childDir)
	}

	parentStatus, _ := readJSONFile[Status](filepath.Join(parentDir, "status.json"))
	parentRunning := parentStatus.State == "running" &&
		(parentStatus.Host == "" || parentStatus.Host == currentHost()) &&
		isPIDAlive(parentStatus.PID)

	if isV4Individual(&parentMeta) {
		out, err := runV4Fork(root, parentID, childID, parentMeta, parentRunning, timeoutSec,
			binPath, binSHA, cfgPath, cfgSHA, subName, subVer, backend, dtype, compiler, seedStr, role,
			doLaunch, lOpts, leaseUntil, leaseHours, leaseSec)
		if err != nil {
			return err
		}
		printJSON(out)
		return nil
	}

	ckptID := fromCkpt
	if ckptID == "" && parentRunning && !useLatest {
		enq, err := enqueueCommand(
			parentDir,
			"checkpoint",
			map[string]any{"milestone": true, "reason": "fork:" + childID},
			"",
			maxFloat(60.0, timeoutSec+30.0),
			false,
		)
		if err != nil {
			return err
		}
		ack, err := waitForAck(parentDir, enq.CmdID, time.Duration(timeoutSec*float64(time.Second)))
		if err != nil {
			return err
		}
		if ack == nil || ack.Status != "applied" {
			return fmt.Errorf("failed to get consistent checkpoint from running parent %q (ack=%+v)", parentID, ack)
		}
		if ack.Detail != "" {
			ckptID = ack.Detail
		}
	}

	verified, err := verifyCheckpoint(filepath.Join(parentDir, "checkpoints"), ckptID)
	if err != nil {
		return fmt.Errorf("verify parent checkpoint: %w", err)
	}

	if err := ensureIndividualDirs(childDir); err != nil {
		return err
	}
	childCkptDir := filepath.Join(childDir, "checkpoints")
	dstBin := filepath.Join(childCkptDir, filepath.Base(verified.BinPath))
	dstMan := filepath.Join(childCkptDir, filepath.Base(verified.ManifestPath))
	if err := copyFileAtomicAndVerify(verified.BinPath, dstBin, verified.BinSHA256); err != nil {
		return err
	}
	manBytes, err := os.ReadFile(verified.ManifestPath)
	if err != nil {
		return err
	}
	if err := writeBytesAtomic(dstMan, manBytes, 0o644); err != nil {
		return err
	}
	now := utcNowISO()
	if err := writeJSONAtomic(filepath.Join(childCkptDir, "latest.json"), LatestCheckpoint{
		SchemaVersion:    SchemaVersion,
		CkptID:           verified.CkptID,
		Seq:              verified.Manifest.Seq,
		Tick:             verified.Manifest.Tick,
		BinFilename:      filepath.Base(dstBin),
		ManifestFilename: filepath.Base(dstMan),
		BinSHA256:        verified.BinSHA256,
		UpdatedUTC:       now,
	}); err != nil {
		return err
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
		return err
	}

	resolvedCfgSHA := parentMeta.ConfigSHA256
	if cfgPath != "" || cfgSHA != "" {
		resolvedCfgSHA, err = resolveConfigSHA256(cfgPath, cfgSHA)
		if err != nil {
			return err
		}
	}

	childSeed := parentMeta.Seed
	if seedStr != "" {
		v, err := strconv.ParseUint(seedStr, 10, 64)
		if err != nil {
			return fmt.Errorf("invalid --seed %q: %w", seedStr, err)
		}
		childSeed = v
	}

	childMeta := Meta{
		SchemaVersion:      SchemaVersion,
		IndividualID:       childID,
		RootID:             parentMeta.RootID,
		ParentIndividualID: &parentID,
		ParentCkptID:       &verified.CkptID,
		ParentCkptSHA256:   &verified.BinSHA256,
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
		ExtraArgs:          append([]string(nil), parentMeta.ExtraArgs...),
	}
	if err := writeJSONAtomic(filepath.Join(childDir, "meta.json"), childMeta); err != nil {
		return err
	}

	tick := verified.Manifest.Tick
	fOK := true
	exitFork := "forked_from_parent"
	childStatus := Status{
		SchemaVersion:    SchemaVersion,
		IndividualID:     childID,
		PID:              nil,
		Host:             currentHost(),
		State:            "stopped",
		LeaseUntilUTC:    nil,
		LastHeartbeatUTC: now,
		Tick:             &tick,
		FiniteOK:         &fOK,
		LastCkptID:       &verified.CkptID,
		ExitReason:       &exitFork,
	}
	if err := writeJSONAtomic(filepath.Join(childDir, "status.json"), childStatus); err != nil {
		return err
	}
	if err := updateRegistryEntry(root, childID, func(_ *RegistryEntry) RegistryEntry {
		return metaToRegistryEntry(childMeta, &childStatus)
	}); err != nil {
		return err
	}

	out := map[string]any{
		"status":               "forked",
		"parent_individual_id": parentID,
		"parent_ckpt_id":       verified.CkptID,
		"parent_ckpt_sha256":   verified.BinSHA256,
		"child_dir":            childDir,
		"meta":                 childMeta,
	}
	if doLaunch {
		lease, err := computeLeaseUntil(leaseUntil, leaseHours, leaseSec)
		if err != nil {
			return err
		}
		lOpts.LeaseUntilUTC = lease
		lOpts.ResumeCkpt = dstBin
		lRes, err := launchIndividual(root, childID, lOpts)
		if err != nil {
			return err
		}
		out["launch"] = lRes
	}
	printJSON(out)
	return nil
}

func firstNonEmpty(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

func maxFloat(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func runStop(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("stop", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		indID      string
		reason     string
		timeoutSec float64
		noCkpt     bool
		forceKill  bool
	)
	fs.StringVar(&indID, "individual-id", "", "Individual ID (required)")
	fs.StringVar(&reason, "reason", "operator_stop", "Stop reason")
	fs.Float64Var(&timeoutSec, "timeout-sec", 30.0, "Graceful stop timeout in seconds")
	fs.BoolVar(&noCkpt, "no-checkpoint", false, "Set checkpoint=false in stop payload")
	fs.BoolVar(&forceKill, "force-kill", false, "Escalate to SIGKILL if SIGTERM fails")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if indID == "" {
		return errors.New("stop requires --individual-id")
	}
	if err := validateIndividualID(indID); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	indDir := filepath.Join(root, indID)
	meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
	if err != nil {
		return fmt.Errorf("individual %q not found at %s: %w", indID, indDir, err)
	}
	res, err := gracefulStopIndividual(
		indDir,
		reason,
		time.Duration(timeoutSec*float64(time.Second)),
		!noCkpt,
		forceKill,
	)
	if err != nil {
		return err
	}
	st, _ := readJSONFile[Status](filepath.Join(indDir, "status.json"))
	_ = updateRegistryEntry(root, indID, func(_ *RegistryEntry) RegistryEntry {
		return metaToRegistryEntry(meta, &st)
	})
	printJSON(res)
	if res.PIDAliveAfter != nil && *res.PIDAliveAfter {
		return fmt.Errorf("individual %q process still alive after stop", indID)
	}
	return nil
}

func runLineage(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("lineage", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var outPath, rootFilter string
	fs.StringVar(&outPath, "out", "", "Output path for lifetime_registry_manifest.json (defaults to stdout)")
	fs.StringVar(&rootFilter, "root-id", "", "Optional root_id filter")
	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	ids, err := discoverIndividualIDs(root)
	if err != nil {
		return err
	}
	reg, _ := loadRegistry(root)

	entries := make([]map[string]any, 0, len(ids))
	for _, id := range ids {
		indDir := filepath.Join(root, id)
		meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
		if err != nil {
			if re, ok := reg.Individuals[id]; ok {
				meta = Meta{
					SchemaVersion:      SchemaVersion,
					IndividualID:       re.IndividualID,
					RootID:             re.RootID,
					ParentIndividualID: re.ParentIndividualID,
					ParentCkptID:       re.ParentCkptID,
					ParentCkptSHA256:   re.ParentCkptSHA256,
					SubstrateName:      re.SubstrateName,
					SubstrateVersion:   re.SubstrateVersion,
					BinaryPath:         re.BinaryPath,
					BinarySHA256:       re.BinarySHA256,
					ConfigSHA256:       re.ConfigSHA256,
					Backend:            re.Backend,
					Dtype:              re.Dtype,
					Compiler:           re.Compiler,
					Host:               re.Host,
					CreatedUTC:         re.CreatedUTC,
					Seed:               re.Seed,
					Role:               re.Role,
				}
			}
		}
		if rootFilter != "" && meta.RootID != rootFilter {
			continue
		}
		st, _ := readJSONFile[Status](filepath.Join(indDir, "status.json"))
		latestCkpt, ckptErr := readJSONFile[LatestCheckpoint](filepath.Join(indDir, "checkpoints", "latest.json"))
		telTail, _ := readTelemetryTail(indDir, 1)

		var ckptObj any = nil
		if ckptErr == nil {
			ckptObj = map[string]any{
				"ckpt_id":    latestCkpt.CkptID,
				"tick":       latestCkpt.Tick,
				"bin_sha256": latestCkpt.BinSHA256,
			}
		} else if isV4Individual(&meta) {
			if vp, verr := verifyV4Checkpoint(filepath.Join(indDir, "checkpoints")); verr == nil {
				sha, sz, _ := sha256File(vp)
				ckptObj = map[string]any{
					"ckpt_id":    filepath.Base(vp),
					"bin_sha256": sha,
					"bin_bytes":  sz,
				}
			}
		}
		var metObj any = nil
		if len(telTail) > 0 {
			lt := telTail[len(telTail)-1]
			metObj = map[string]any{
				"tick":                lt.Tick,
				"active_compute_sec":  lt.ActiveComputeSec,
				"wall_elapsed_sec":    lt.WallElapsedSec,
				"experiential_events": lt.ExperientialEvents,
				"finite_ok":           lt.FiniteOK,
				"quiet_frac":          lt.QuietFrac,
			}
		} else if isV4Individual(&meta) {
			if raw, rerr := os.ReadFile(filepath.Join(indDir, "v4_telemetry_latest.json")); rerr == nil {
				var obj map[string]any
				if json.Unmarshal(raw, &obj) == nil {
					metObj = obj
				}
			}
		}
		entries = append(entries, map[string]any{
			"individual_id":        id,
			"root_id":              meta.RootID,
			"parent_individual_id": meta.ParentIndividualID,
			"parent_ckpt_id":       meta.ParentCkptID,
			"parent_ckpt_sha256":   meta.ParentCkptSHA256,
			"role":                 meta.Role,
			"substrate_name":       meta.SubstrateName,
			"substrate_version":    meta.SubstrateVersion,
			"binary_sha256":        meta.BinarySHA256,
			"config_sha256":        meta.ConfigSHA256,
			"backend":              meta.Backend,
			"dtype":                meta.Dtype,
			"compiler":             meta.Compiler,
			"host":                 meta.Host,
			"created_utc":          meta.CreatedUTC,
			"seed":                 meta.Seed,
			"state":                st.State,
			"exit_reason":          st.ExitReason,
			"latest_checkpoint":    ckptObj,
			"latest_metrics":       metObj,
		})
	}

	manifest := map[string]any{
		"schema_version":   SchemaVersion,
		"manifest_type":    "lifetime_registry_manifest",
		"exported_utc":     utcNowISO(),
		"individual_count": len(entries),
		"individuals":      entries,
	}
	if outPath != "" {
		absOut, err := filepath.Abs(expandUser(outPath))
		if err != nil {
			return err
		}
		if err := writeJSONAtomic(absOut, manifest); err != nil {
			return err
		}
		printJSON(map[string]any{
			"status":           "exported",
			"out":              absOut,
			"individual_count": len(entries),
		})
		return nil
	}
	printJSON(manifest)
	return nil
}
