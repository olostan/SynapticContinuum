package main

import (
	"bufio"
	"compress/gzip"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"syscall"
	"time"
)

const (
	SchemaVersion      = "1.0"
	MaxPendingCommands = 64
)

var (
	validIDRe   = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)
	validRoles  = map[string]bool{"reference": true, "experimental": true, "fork": true}
	validModes  = map[string]bool{"run": true, "qualify": true, "verify-parity": true}
	validCmds   = map[string]bool{
		"checkpoint": true, "stop": true, "steer_env": true,
		"attach_organ": true, "detach_organ": true, "inject_probe": true, "noop": true,
		"set_law": true, "blend_law": true, "set_modulation": true, "set_tempo_vs_tau": true,
		"set_region_cadence": true, "set_history_influence": true, "set_branch_budget": true,
		"set_temporal_decay": true, "set_freeze_mask": true,
		"freeze_plasticity": true, "freeze_morphology": true, "inspect_summary": true,
	}
	validStates = map[string]bool{"running": true, "paused": true, "stopped": true, "faulted": true}
)

type Meta struct {
	SchemaVersion      string  `json:"schema_version"`
	IndividualID       string  `json:"individual_id"`
	RootID             string  `json:"root_id"`
	ParentIndividualID *string `json:"parent_individual_id"`
	ParentCkptID       *string `json:"parent_ckpt_id"`
	ParentCkptSHA256   *string `json:"parent_ckpt_sha256"`
	SubstrateName      string  `json:"substrate_name"`
	SubstrateVersion   string  `json:"substrate_version"`
	BinaryPath         string  `json:"binary_path"`
	BinarySHA256       string  `json:"binary_sha256"`
	ConfigSHA256       string  `json:"config_sha256"`
	Backend            string  `json:"backend"`
	Dtype              string  `json:"dtype"`
	Compiler           string  `json:"compiler"`
	Host               string  `json:"host"`
	CreatedUTC         string   `json:"created_utc"`
	Seed               uint64   `json:"seed"`
	Role               string   `json:"role"`
	ExtraArgs          []string `json:"extra_args,omitempty"`
}

type Status struct {
	SchemaVersion    string  `json:"schema_version"`
	IndividualID     string  `json:"individual_id"`
	PID              *int    `json:"pid"`
	Host             string  `json:"host"`
	State            string  `json:"state"`
	LeaseUntilUTC    *string `json:"lease_until_utc"`
	LastHeartbeatUTC string  `json:"last_heartbeat_utc"`
	Tick             *uint64 `json:"tick,omitempty"`
	FiniteOK         *bool   `json:"finite_ok,omitempty"`
	LastCkptID       *string `json:"last_ckpt_id,omitempty"`
	ExitReason       *string `json:"exit_reason"`
}

type Command struct {
	SchemaVersion string         `json:"schema_version"`
	CmdID         string         `json:"cmd_id"`
	Seq           uint64         `json:"seq"`
	Type          string         `json:"type"`
	IssuedUTC     string         `json:"issued_utc"`
	TTLSec        float64        `json:"ttl_sec"`
	Payload       map[string]any `json:"payload"`
}

type Ack struct {
	SchemaVersion string `json:"schema_version"`
	CmdID         string `json:"cmd_id"`
	Seq           uint64 `json:"seq"`
	Type          string `json:"type"`
	AppliedTick   uint64 `json:"applied_tick"`
	AppliedUTC    string `json:"applied_utc"`
	Status        string `json:"status"`
	Detail        string `json:"detail"`
}

type CheckpointManifest struct {
	SchemaVersion      string         `json:"schema_version"`
	EnvelopeFormat     string         `json:"envelope_format,omitempty"`
	CkptID             string         `json:"ckpt_id"`
	Seq                uint64         `json:"seq"`
	Tick               uint64         `json:"tick"`
	IndividualID       string         `json:"individual_id"`
	RootID             string         `json:"root_id"`
	BinFilename        string         `json:"bin_filename"`
	BinSHA256          string         `json:"bin_sha256"`
	BinBytes           int64          `json:"bin_bytes"`
	CoreBytes          int64          `json:"core_bytes,omitempty"`
	CoreSHA256         string         `json:"core_sha256,omitempty"`
	MorphoBytes        int64          `json:"morpho_bytes,omitempty"`
	MorphoSHA256       string         `json:"morpho_sha256,omitempty"`
	MorphoNodes        int            `json:"morpho_nodes,omitempty"`
	MorphoEdges        int            `json:"morpho_edges,omitempty"`
	MorphologyStats    map[string]any `json:"morphology_stats,omitempty"`
	CreatedUTC         string         `json:"created_utc"`
	ActiveComputeSec   float64        `json:"active_compute_sec"`
	WallElapsedSec     float64        `json:"wall_elapsed_sec"`
	ExperientialEvents uint64         `json:"experiential_events"`
	SubstrateName      string         `json:"substrate_name"`
	SubstrateVersion   string         `json:"substrate_version"`
	Dtype              string         `json:"dtype"`
	Backend            string         `json:"backend"`
	Seed               uint64         `json:"seed"`
	RNGStateSHA256     string         `json:"rng_state_sha256,omitempty"`
	IsGenesis          bool           `json:"is_genesis"`
	IsMilestone        bool           `json:"is_milestone"`
	Reason             string         `json:"reason"`
}

type LatestCheckpoint struct {
	SchemaVersion    string `json:"schema_version"`
	CkptID           string `json:"ckpt_id"`
	Seq              uint64 `json:"seq"`
	Tick             uint64 `json:"tick"`
	BinFilename      string `json:"bin_filename"`
	ManifestFilename string `json:"manifest_filename"`
	BinSHA256        string `json:"bin_sha256"`
	UpdatedUTC       string `json:"updated_utc"`
}

type TelemetryRow struct {
	WallUTC            string         `json:"wall_utc"`
	ActiveComputeSec   float64        `json:"active_compute_sec"`
	WallElapsedSec     float64        `json:"wall_elapsed_sec"`
	PausedSec          float64        `json:"paused_sec"`
	Tick               uint64         `json:"tick"`
	ExperientialEvents uint64         `json:"experiential_events"`
	QuietFrac          float64        `json:"quiet_frac"`
	MeanAct            float64        `json:"mean_act"`
	MaxAbsAct          float64        `json:"max_abs_act"`
	FiniteOK           bool           `json:"finite_ok"`
	WeightNorm         float64        `json:"weight_norm"`
	ModSummary         map[string]any `json:"mod_summary"`
	PendingCmds        int            `json:"pending_cmds"`
	LastCkptID         *string        `json:"last_ckpt_id"`

	// Optional Vivarium v2 / SO-19 morphology & control fields
	NumNodes         *int     `json:"num_nodes,omitempty"`
	NumEdges         *int     `json:"num_edges,omitempty"`
	MeanLocalDim     *float64 `json:"mean_local_dim,omitempty"`
	EffectiveRank    *float64 `json:"effective_rank,omitempty"`
	NumSplits        *int64   `json:"num_splits,omitempty"`
	NumMerges        *int64   `json:"num_merges,omitempty"`
	NumPrunes        *int64   `json:"num_prunes,omitempty"`
	ActiveOpsPerTick *float64 `json:"active_ops_per_tick,omitempty"`
	StateBytes       *uint64  `json:"state_bytes,omitempty"`
	ActiveLaw        string   `json:"active_law,omitempty"`
	LawBlendAlpha    *float64 `json:"law_blend_alpha,omitempty"`
	TempoVsTau       *float64 `json:"tempo_vs_tau,omitempty"`
	ModulationGain   *float64 `json:"modulation_gain,omitempty"`
	PlasticityFrozen *bool    `json:"plasticity_frozen,omitempty"`
	MorphologyFrozen *bool    `json:"morphology_frozen,omitempty"`
	PrimaryMetric    *float64 `json:"primary_metric,omitempty"`
	Anomaly          *bool    `json:"anomaly,omitempty"`
}

type RegistryEntry struct {
	IndividualID       string  `json:"individual_id"`
	RootID             string  `json:"root_id"`
	ParentIndividualID *string `json:"parent_individual_id"`
	ParentCkptID       *string `json:"parent_ckpt_id"`
	ParentCkptSHA256   *string `json:"parent_ckpt_sha256"`
	SubstrateName      string  `json:"substrate_name"`
	SubstrateVersion   string  `json:"substrate_version"`
	BinaryPath         string  `json:"binary_path"`
	BinarySHA256       string  `json:"binary_sha256"`
	ConfigSHA256       string  `json:"config_sha256"`
	Backend            string  `json:"backend"`
	Dtype              string  `json:"dtype"`
	Compiler           string  `json:"compiler"`
	Host               string  `json:"host"`
	CreatedUTC         string  `json:"created_utc"`
	Seed               uint64  `json:"seed"`
	Role               string  `json:"role"`
	LastKnownState     string  `json:"last_known_state,omitempty"`
	LastPID            *int    `json:"last_pid,omitempty"`
	LastHost           string  `json:"last_host,omitempty"`
	LeaseUntilUTC      *string `json:"lease_until_utc,omitempty"`
	LastHeartbeatUTC   string  `json:"last_heartbeat_utc,omitempty"`
}

type LifetimeRegistry struct {
	SchemaVersion string                   `json:"schema_version"`
	UpdatedUTC    string                   `json:"updated_utc"`
	Individuals   map[string]RegistryEntry `json:"individuals"`
}

type cmdSeqFile struct {
	SchemaVersion string `json:"schema_version"`
	LastSeq       uint64 `json:"last_seq"`
}

func resolveRoot(rootArg string) (string, error) {
	p := rootArg
	if p == "" {
		p = os.Getenv("VIVARIUM_ROOT")
	}
	if p == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("resolve home dir: %w", err)
		}
		p = filepath.Join(home, ".local", "share", "synaptic-continuum", "vivarium")
	}
	return filepath.Abs(expandUser(p))
}

func expandUser(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			if p == "~" {
				return home
			}
			return filepath.Join(home, p[2:])
		}
	}
	return p
}

func validateIndividualID(id string) error {
	if !validIDRe.MatchString(id) {
		return fmt.Errorf("invalid individual_id %q; must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$", id)
	}
	return nil
}

func utcNowISO() string {
	return time.Now().UTC().Format(time.RFC3339)
}

func parseUTC(ts string) (time.Time, error) {
	ts = strings.TrimSpace(ts)
	if ts == "" {
		return time.Time{}, errors.New("empty timestamp")
	}
	if t, err := time.Parse(time.RFC3339Nano, ts); err == nil {
		return t.UTC(), nil
	}
	if t, err := time.Parse("2006-01-02T15:04:05", ts); err == nil {
		return t.UTC(), nil
	}
	return time.Time{}, fmt.Errorf("invalid UTC timestamp %q", ts)
}

func currentHost() string {
	h, err := os.Hostname()
	if err != nil || h == "" {
		return "unknown"
	}
	return h
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%x", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}

func sha256File(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func sha256Bytes(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func writeBytesAtomic(target string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(target)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	base := filepath.Base(target)
	tmp, err := os.CreateTemp(dir, fmt.Sprintf(".%s.tmp.%d.*", base, os.Getpid()))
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
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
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
	if err := os.Rename(tmpName, target); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func writeJSONAtomic(target string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	return writeBytesAtomic(target, b, 0o644)
}

func readJSONFile[T any](path string) (T, error) {
	var out T
	b, err := os.ReadFile(path)
	if err != nil {
		return out, err
	}
	if err := json.Unmarshal(b, &out); err != nil {
		return out, err
	}
	return out, nil
}

func withFileLock(lockPath string, fn func() error) error {
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }()
	return fn()
}

func loadRegistry(root string) (LifetimeRegistry, error) {
	p := filepath.Join(root, "lifetime_registry.json")
	if _, err := os.Stat(p); errors.Is(err, os.ErrNotExist) {
		return LifetimeRegistry{
			SchemaVersion: SchemaVersion,
			UpdatedUTC:    utcNowISO(),
			Individuals:   map[string]RegistryEntry{},
		}, nil
	}
	reg, err := readJSONFile[LifetimeRegistry](p)
	if err != nil {
		return LifetimeRegistry{}, err
	}
	if reg.Individuals == nil {
		reg.Individuals = map[string]RegistryEntry{}
	}
	return reg, nil
}

func updateRegistryEntry(root, indID string, fn func(old *RegistryEntry) RegistryEntry) error {
	lockP := filepath.Join(root, ".lifetime_registry.lock")
	return withFileLock(lockP, func() error {
		reg, err := loadRegistry(root)
		if err != nil {
			return err
		}
		var oldPtr *RegistryEntry
		if ex, ok := reg.Individuals[indID]; ok {
			oldPtr = &ex
		}
		reg.Individuals[indID] = fn(oldPtr)
		reg.SchemaVersion = SchemaVersion
		reg.UpdatedUTC = utcNowISO()
		return writeJSONAtomic(filepath.Join(root, "lifetime_registry.json"), reg)
	})
}

func ensureIndividualDirs(indDir string) error {
	for _, sub := range []string{"", "commands", "acks", "checkpoints"} {
		p := indDir
		if sub != "" {
			p = filepath.Join(indDir, sub)
		}
		if err := os.MkdirAll(p, 0o755); err != nil {
			return err
		}
	}
	return nil
}

func isPIDAlive(pid *int) bool {
	if pid == nil || *pid <= 0 {
		return false
	}
	var ws syscall.WaitStatus
	_, _ = syscall.Wait4(*pid, &ws, syscall.WNOHANG, nil)
	err := syscall.Kill(*pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}

func listPendingCommands(indDir string) ([]string, error) {
	cmdDir := filepath.Join(indDir, "commands")
	entries, err := os.ReadDir(cmdDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasSuffix(name, ".cmd.json") && !strings.Contains(name, ".tmp") {
			out = append(out, filepath.Join(cmdDir, name))
		}
	}
	sort.Strings(out)
	return out, nil
}

func scanTelemetryReader(r io.Reader, rows *[]TelemetryRow) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var row TelemetryRow
		if err := json.Unmarshal([]byte(line), &row); err == nil {
			*rows = append(*rows, row)
		}
	}
	return sc.Err()
}

func listTelemetryChunkFiles(indDir string) ([]string, error) {
	chunksDir := filepath.Join(indDir, "telemetry_chunks")
	entries, err := os.ReadDir(chunksDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasSuffix(name, ".jsonl.gz") && !strings.Contains(name, ".tmp") {
			names = append(names, filepath.Join(chunksDir, name))
		}
	}
	sort.Strings(names)
	return names, nil
}

func readGzipTelemetryChunk(cp string) ([]TelemetryRow, error) {
	f, err := os.Open(cp)
	if err != nil {
		return nil, err
	}
	gz, err := gzip.NewReader(f)
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("open gzip telemetry chunk %s: %w", cp, err)
	}
	var rows []TelemetryRow
	scanErr := scanTelemetryReader(gz, &rows)
	closeErr := gz.Close()
	_ = f.Close()
	if scanErr != nil {
		return nil, fmt.Errorf("read gzip telemetry chunk %s: %w", cp, scanErr)
	}
	if closeErr != nil {
		return nil, fmt.Errorf("close gzip telemetry chunk %s: %w", cp, closeErr)
	}
	return rows, nil
}

func readAllTelemetryRows(indDir string) ([]TelemetryRow, []string, error) {
	var rows []TelemetryRow
	chunkPaths, err := listTelemetryChunkFiles(indDir)
	if err != nil {
		return nil, nil, err
	}
	for _, cp := range chunkPaths {
		chunkRows, err := readGzipTelemetryChunk(cp)
		if err != nil {
			return nil, chunkPaths, err
		}
		rows = append(rows, chunkRows...)
	}

	p := filepath.Join(indDir, "telemetry.jsonl")
	f, err := os.Open(p)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return nil, chunkPaths, err
		}
	} else {
		defer f.Close()
		if err := scanTelemetryReader(f, &rows); err != nil {
			return nil, chunkPaths, err
		}
	}
	return rows, chunkPaths, nil
}

// readTelemetryTailFast reads ONLY the newest .jsonl.gz chunk (plus telemetry.jsonl if present),
// preventing O(N) historical gzip decompression storms on multi-hour runs.
func readTelemetryTailFast(indDir string, lastK int) ([]TelemetryRow, []string, error) {
	chunkPaths, err := listTelemetryChunkFiles(indDir)
	if err != nil {
		return nil, nil, err
	}
	if lastK <= 0 {
		return nil, chunkPaths, nil
	}
	var rows []TelemetryRow
	if len(chunkPaths) > 0 {
		chunkRows, err := readGzipTelemetryChunk(chunkPaths[len(chunkPaths)-1])
		if err != nil {
			return nil, chunkPaths, err
		}
		rows = append(rows, chunkRows...)
	}
	p := filepath.Join(indDir, "telemetry.jsonl")
	f, err := os.Open(p)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return nil, chunkPaths, err
		}
	} else {
		scanErr := scanTelemetryReader(f, &rows)
		_ = f.Close()
		if scanErr != nil {
			return nil, chunkPaths, scanErr
		}
	}
	if len(rows) > lastK {
		rows = rows[len(rows)-lastK:]
	}
	return rows, chunkPaths, nil
}

func readTelemetryTail(indDir string, lastK int) ([]TelemetryRow, error) {
	if lastK <= 0 {
		return nil, nil
	}
	var tail []TelemetryRow
	p := filepath.Join(indDir, "telemetry.jsonl")
	f, err := os.Open(p)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
	} else {
		scanErr := scanTelemetryReader(f, &tail)
		_ = f.Close()
		if scanErr != nil {
			return nil, scanErr
		}
	}
	if len(tail) >= lastK {
		return tail[len(tail)-lastK:], nil
	}

	chunkPaths, err := listTelemetryChunkFiles(indDir)
	if err != nil {
		return nil, err
	}
	for i := len(chunkPaths) - 1; i >= 0 && len(tail) < lastK; i-- {
		chunkRows, err := readGzipTelemetryChunk(chunkPaths[i])
		if err != nil {
			return nil, err
		}
		if len(chunkRows) == 0 {
			continue
		}
		tail = append(chunkRows, tail...)
	}
	if len(tail) > lastK {
		tail = tail[len(tail)-lastK:]
	}
	return tail, nil
}

func nextCommandSeq(indDir string) (uint64, error) {
	seqPath := filepath.Join(indDir, "cmd_seq.json")
	var maxSeen uint64
	if sf, err := readJSONFile[cmdSeqFile](seqPath); err == nil {
		if sf.LastSeq > maxSeen {
			maxSeen = sf.LastSeq
		}
	}
	pending, _ := listPendingCommands(indDir)
	for _, p := range pending {
		if c, err := readJSONFile[Command](p); err == nil && c.Seq > maxSeen {
			maxSeen = c.Seq
		}
	}
	if entries, err := os.ReadDir(filepath.Join(indDir, "acks")); err == nil {
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(e.Name(), ".ack.json") {
				if a, err := readJSONFile[Ack](filepath.Join(indDir, "acks", e.Name())); err == nil && a.Seq > maxSeen {
					maxSeen = a.Seq
				}
			}
		}
	}
	next := maxSeen + 1
	if err := writeJSONAtomic(seqPath, cmdSeqFile{SchemaVersion: SchemaVersion, LastSeq: next}); err != nil {
		return 0, err
	}
	return next, nil
}

type EnqueueResult struct {
	IdempotentHit *string `json:"idempotent_hit"`
	CmdID         string  `json:"cmd_id"`
	Path          string  `json:"path"`
	Command       *Command `json:"command,omitempty"`
	Ack           *Ack     `json:"ack,omitempty"`
}

func enqueueCommand(
	indDir string,
	cmdType string,
	payload map[string]any,
	cmdID string,
	ttlSec float64,
	bypassCapForStop bool,
) (EnqueueResult, error) {
	if !validCmds[cmdType] {
		return EnqueueResult{}, fmt.Errorf("unsupported command type %q", cmdType)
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
			pending, err := listPendingCommands(indDir)
			if err != nil {
				return err
			}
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
		if len(pending) >= MaxPendingCommands && !(bypassCapForStop && cmdType == "stop") {
			return fmt.Errorf("command queue full for %s: %d/%d pending", filepath.Base(indDir), len(pending), MaxPendingCommands)
		}

		seq, err := nextCommandSeq(indDir)
		if err != nil {
			return err
		}
		resolvedID := cmdID
		if resolvedID == "" {
			resolvedID = fmt.Sprintf("cmd-%06d-%s", seq, randomHex(4))
		}
		cmd := Command{
			SchemaVersion: SchemaVersion,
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
		res = EnqueueResult{
			IdempotentHit: nil,
			CmdID:         resolvedID,
			Path:          cmdPath,
			Command:       &cmd,
		}
		return nil
	})
	return res, err
}

func waitForAckContext(ctx context.Context, indDir, cmdID string, timeout time.Duration) (*Ack, error) {
	ackP := filepath.Join(indDir, "acks", cmdID+".ack.json")
	deadline := time.Now().Add(timeout)
	for {
		if ack, err := readJSONFile[Ack](ackP); err == nil {
			return &ack, nil
		}
		if !time.Now().Before(deadline) {
			return nil, nil
		}
		wait := 150 * time.Millisecond
		if rem := time.Until(deadline); rem < wait {
			wait = rem
		}
		if wait <= 0 {
			return nil, nil
		}
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}
}

func waitForAck(indDir, cmdID string, timeout time.Duration) (*Ack, error) {
	return waitForAckContext(context.Background(), indDir, cmdID, timeout)
}

type VerifiedCheckpoint struct {
	CkptID       string
	BinPath      string
	ManifestPath string
	Manifest     CheckpointManifest
	BinSHA256    string
	BinBytes     int64
}

func verifyCheckpoint(ckptDir, ckptID string) (VerifiedCheckpoint, error) {
	var binName, manName, expectedLatestSHA string
	if ckptID == "" {
		latestP := filepath.Join(ckptDir, "latest.json")
		latest, err := readJSONFile[LatestCheckpoint](latestP)
		if err != nil {
			return VerifiedCheckpoint{}, fmt.Errorf("read latest.json: %w", err)
		}
		binName = latest.BinFilename
		manName = latest.ManifestFilename
		expectedLatestSHA = latest.BinSHA256
	} else {
		binName = ckptID + ".bin"
		manName = ckptID + ".manifest.json"
	}

	binP := filepath.Join(ckptDir, binName)
	manP := filepath.Join(ckptDir, manName)
	man, err := readJSONFile[CheckpointManifest](manP)
	if err != nil {
		return VerifiedCheckpoint{}, fmt.Errorf("read checkpoint manifest %s: %w", manP, err)
	}
	if man.BinSHA256 == "" {
		return VerifiedCheckpoint{}, fmt.Errorf("manifest missing bin_sha256: %s", manP)
	}
	if expectedLatestSHA != "" && expectedLatestSHA != man.BinSHA256 {
		return VerifiedCheckpoint{}, fmt.Errorf("latest.json SHA mismatch (%s != %s)", expectedLatestSHA, man.BinSHA256)
	}
	actualSHA, actualBytes, err := sha256File(binP)
	if err != nil {
		return VerifiedCheckpoint{}, fmt.Errorf("hash checkpoint binary %s: %w", binP, err)
	}
	if actualSHA != man.BinSHA256 {
		return VerifiedCheckpoint{}, fmt.Errorf("checkpoint SHA-256 mismatch for %s: actual %s != manifest %s", binP, actualSHA, man.BinSHA256)
	}
	if man.BinBytes > 0 && actualBytes != man.BinBytes {
		return VerifiedCheckpoint{}, fmt.Errorf("checkpoint byte size mismatch for %s: actual %d != manifest %d", binP, actualBytes, man.BinBytes)
	}
	id := man.CkptID
	if id == "" {
		id = strings.TrimSuffix(binName, ".bin")
	}
	return VerifiedCheckpoint{
		CkptID:       id,
		BinPath:      binP,
		ManifestPath: manP,
		Manifest:     man,
		BinSHA256:    actualSHA,
		BinBytes:     actualBytes,
	}, nil
}

type StopResult struct {
	IndividualID  string  `json:"individual_id"`
	CmdID         string  `json:"cmd_id"`
	Ack           *Ack    `json:"ack"`
	SignalSent    *string `json:"signal_sent"`
	PIDAliveAfter *bool   `json:"pid_alive_after"`
	FinalState    string  `json:"final_state"`
}

func gracefulStopIndividual(indDir, reason string, timeout time.Duration, doCheckpoint, forceKill bool) (StopResult, error) {
	statusP := filepath.Join(indDir, "status.json")
	st, _ := readJSONFile[Status](statusP)
	sameHost := st.Host == "" || st.Host == currentHost()

	ttl := timeout.Seconds() + 30.0
	if ttl < 60.0 {
		ttl = 60.0
	}
	enq, err := enqueueCommand(
		indDir,
		"stop",
		map[string]any{"checkpoint": doCheckpoint, "reason": reason},
		"",
		ttl,
		true,
	)
	if err != nil {
		return StopResult{}, err
	}

	ack, err := waitForAck(indDir, enq.CmdID, timeout)
	if err != nil {
		return StopResult{}, err
	}

	graceWait := timeout / 3
	if graceWait < 1*time.Second {
		graceWait = 1 * time.Second
	}
	if graceWait > 5*time.Second {
		graceWait = 5 * time.Second
	}
	dl := time.Now().Add(graceWait)
	for sameHost && isPIDAlive(st.PID) && time.Now().Before(dl) {
		time.Sleep(150 * time.Millisecond)
	}

	var sigSent *string
	if sameHost && isPIDAlive(st.PID) && st.PID != nil {
		if err := syscall.Kill(*st.PID, syscall.SIGTERM); err == nil {
			s := "SIGTERM"
			sigSent = &s
		}
		termDL := time.Now().Add(5 * time.Second)
		for isPIDAlive(st.PID) && time.Now().Before(termDL) {
			time.Sleep(150 * time.Millisecond)
		}
		if forceKill && isPIDAlive(st.PID) {
			if err := syscall.Kill(*st.PID, syscall.SIGKILL); err == nil {
				s := "SIGKILL"
				sigSent = &s
			}
			time.Sleep(150 * time.Millisecond)
		}
	}

	var aliveAfter *bool
	if sameHost {
		v := isPIDAlive(st.PID)
		aliveAfter = &v
	}

	post, _ := readJSONFile[Status](statusP)
	if sameHost && (aliveAfter != nil && !*aliveAfter) && (post.State == "" || post.State == "running" || post.State == "paused") {
		post.SchemaVersion = SchemaVersion
		if post.IndividualID == "" {
			post.IndividualID = filepath.Base(indDir)
		}
		post.State = "stopped"
		exitReason := reason
		if sigSent != nil {
			exitReason = reason + ":" + *sigSent
		}
		post.ExitReason = &exitReason
		post.LastHeartbeatUTC = utcNowISO()
		_ = writeJSONAtomic(statusP, post)
	}

	post, _ = readJSONFile[Status](statusP)
	return StopResult{
		IndividualID:  filepath.Base(indDir),
		CmdID:         enq.CmdID,
		Ack:           ack,
		SignalSent:    sigSent,
		PIDAliveAfter: aliveAfter,
		FinalState:    post.State,
	}, nil
}
