package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

var validControlTypes = map[string]bool{
	"set_law":               true,
	"blend_law":             true,
	"set_modulation":        true,
	"set_tempo_vs_tau":      true,
	"set_region_cadence":    true,
	"set_history_influence": true,
	"set_branch_budget":     true,
	"set_temporal_decay":    true,
	"set_freeze_mask":       true,
	"freeze_plasticity":     true,
	"freeze_morphology":     true,
	"attach_organ":          true,
	"detach_organ":          true,
	"inspect_summary":       true,
	"checkpoint":            true,
	"stop":                  true,
}

type RunningAggregate struct {
	Count        uint64  `json:"count"`
	Min          float64 `json:"min"`
	Max          float64 `json:"max"`
	Mean         float64 `json:"mean"`
	M2           float64 `json:"m2"`
	Var          float64 `json:"var"`
	AnomalyCount uint64  `json:"anomaly_count"`
}

type TelemetrySummary struct {
	SchemaVersion   string                      `json:"schema_version"`
	UpdatedUTC      string                      `json:"updated_utc"`
	RingCapacity    uint64                      `json:"ring_capacity"`
	BufferedRecords uint64                      `json:"buffered_records"`
	TotalPushed     uint64                      `json:"total_pushed"`
	TotalFlushed    uint64                      `json:"total_flushed"`
	DroppedRecords  uint64                      `json:"dropped_records"`
	ChunkSeq        uint64                      `json:"chunk_seq"`
	TotalAnomalies  uint64                      `json:"total_anomalies"`
	Aggregates      map[string]RunningAggregate `json:"aggregates,omitempty"`
	LastRecord      *TelemetryRow               `json:"last_record,omitempty"`
}

type ControlState struct {
	ActiveLaw         string  `json:"active_law"`
	BlendLawTarget    string  `json:"blend_law_target,omitempty"`
	LawBlendAlpha     float64 `json:"law_blend_alpha"`
	ModulationGain    float64 `json:"modulation_gain"`
	ModulationBias    float64 `json:"modulation_bias"`
	TempoVsTau        float64 `json:"tempo_vs_tau"`
	PlasticityFrozen  bool    `json:"plasticity_frozen"`
	MorphologyFrozen  bool    `json:"morphology_frozen"`
	LastControlTick   int64   `json:"last_control_tick"`
	LastControlCmdID  string  `json:"last_control_cmd_id,omitempty"`
}

type MorphologyStats struct {
	NodeCount        int     `json:"node_count"`
	EdgeCount        int     `json:"edge_count"`
	MeanLocalDim     float64 `json:"mean_local_dim"`
	EffectiveRank    float64 `json:"effective_rank"`
	NumSplits        int64   `json:"num_splits"`
	NumMerges        int64   `json:"num_merges"`
	NumPrunes        int64   `json:"num_prunes"`
	ActiveLaw        string  `json:"active_law,omitempty"`
	LawBlendAlpha    float64 `json:"law_blend_alpha,omitempty"`
	TempoVsTau       float64 `json:"tempo_vs_tau,omitempty"`
	ModulationGain   float64 `json:"modulation_gain,omitempty"`
	PlasticityFrozen bool    `json:"plasticity_frozen,omitempty"`
	MorphologyFrozen bool    `json:"morphology_frozen,omitempty"`
}

type CapabilityManifest struct {
	SchemaVersion    string           `json:"schema_version"`
	IndividualID     string           `json:"individual_id"`
	SubstrateName    string           `json:"substrate_name"`
	SubstrateVersion string           `json:"substrate_version"`
	UpdatedUTC       string           `json:"updated_utc"`
	Capabilities     []string         `json:"capabilities"`
	ControlState     *ControlState    `json:"control_state,omitempty"`
	Morphology       *MorphologyStats `json:"morphology,omitempty"`
}

type InspectReport struct {
	IndividualID       string               `json:"individual_id"`
	IndividualDir      string               `json:"individual_dir"`
	Meta               *Meta                `json:"meta,omitempty"`
	Status             IndividualStatusRow  `json:"status"`
	LatestCheckpoint   *CheckpointManifest  `json:"latest_checkpoint,omitempty"`
	CheckpointVerified bool                 `json:"checkpoint_verified"`
	CheckpointError    string               `json:"checkpoint_error,omitempty"`
	CapabilityManifest *CapabilityManifest  `json:"capability_manifest,omitempty"`
	MorphologyStats    *MorphologyStats     `json:"morphology_stats,omitempty"`
	TelemetrySummary   *TelemetrySummary    `json:"telemetry_summary,omitempty"`
	TelemetryChunks    []string             `json:"telemetry_chunks"`
	TelemetryRowCount  int                  `json:"telemetry_row_count"`
	TelemetryTail      []TelemetryRow       `json:"telemetry_tail"`
	PendingCommands    int                  `json:"pending_commands"`
	RecentAcks         []Ack                `json:"recent_acks"`
	ContinuumSnapshot  json.RawMessage      `json:"continuum_snapshot,omitempty"`
}

func readRecentAcks(indDir string, maxK int) []Ack {
	ackDir := filepath.Join(indDir, "acks")
	entries, err := os.ReadDir(ackDir)
	if err != nil {
		return nil
	}
	var acks []Ack
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".ack.json") || strings.Contains(e.Name(), ".tmp") {
			continue
		}
		if a, err := readJSONFile[Ack](filepath.Join(ackDir, e.Name())); err == nil {
			acks = append(acks, a)
		}
	}
	sort.Slice(acks, func(i, j int) bool {
		if acks[i].Seq != acks[j].Seq {
			return acks[i].Seq < acks[j].Seq
		}
		return acks[i].CmdID < acks[j].CmdID
	})
	if maxK > 0 && len(acks) > maxK {
		acks = acks[len(acks)-maxK:]
	}
	return acks
}

func computeSummaryFromRows(rows []TelemetryRow, chunkCount int) *TelemetrySummary {
	if len(rows) == 0 {
		return nil
	}
	aggKeys := []string{"mean_act", "max_abs_act", "weight_norm", "num_nodes", "num_edges", "effective_rank", "primary_metric"}
	type welford struct {
		n    uint64
		min  float64
		max  float64
		mean float64
		m2   float64
		anom uint64
	}
	state := make(map[string]*welford, len(aggKeys))
	for _, k := range aggKeys {
		state[k] = &welford{min: math.Inf(1), max: math.Inf(-1)}
	}
	update := func(k string, v float64, isAnom bool) {
		w := state[k]
		if math.IsNaN(v) || math.IsInf(v, 0) {
			w.anom++
			return
		}
		w.n++
		if v < w.min {
			w.min = v
		}
		if v > w.max {
			w.max = v
		}
		d := v - w.mean
		w.mean += d / float64(w.n)
		d2 := v - w.mean
		w.m2 += d * d2
		if isAnom {
			w.anom++
		}
	}

	var anomalies uint64
	for _, r := range rows {
		anom := !r.FiniteOK || (r.Anomaly != nil && *r.Anomaly)
		if anom {
			anomalies++
		}
		update("mean_act", r.MeanAct, anom)
		update("max_abs_act", r.MaxAbsAct, anom)
		update("weight_norm", r.WeightNorm, anom)
		if r.NumNodes != nil {
			update("num_nodes", float64(*r.NumNodes), anom)
		}
		if r.NumEdges != nil {
			update("num_edges", float64(*r.NumEdges), anom)
		}
		if r.EffectiveRank != nil {
			update("effective_rank", *r.EffectiveRank, anom)
		}
		if r.PrimaryMetric != nil {
			update("primary_metric", *r.PrimaryMetric, anom)
		}
	}

	aggs := make(map[string]RunningAggregate, len(aggKeys))
	for k, w := range state {
		if w.n == 0 {
			continue
		}
		v := 0.0
		if w.n > 1 {
			v = w.m2 / float64(w.n-1)
		}
		aggs[k] = RunningAggregate{
			Count:        w.n,
			Min:          w.min,
			Max:          w.max,
			Mean:         w.mean,
			M2:           w.m2,
			Var:          v,
			AnomalyCount: w.anom,
		}
	}
	last := rows[len(rows)-1]
	return &TelemetrySummary{
		SchemaVersion:   "2.0",
		UpdatedUTC:      last.WallUTC,
		TotalPushed:     uint64(len(rows)),
		TotalFlushed:    uint64(len(rows)),
		DroppedRecords:  0,
		ChunkSeq:        uint64(chunkCount),
		TotalAnomalies:  anomalies,
		Aggregates:      aggs,
		LastRecord:      &last,
	}
}

func extractMorphologyStats(capMan *CapabilityManifest, latestRow *TelemetryRow, ckptMan *CheckpointManifest) *MorphologyStats {
	var ms MorphologyStats
	found := false

	if capMan != nil && capMan.Morphology != nil {
		ms = *capMan.Morphology
		found = true
	}
	if capMan != nil && capMan.ControlState != nil {
		ms.ActiveLaw = capMan.ControlState.ActiveLaw
		ms.LawBlendAlpha = capMan.ControlState.LawBlendAlpha
		ms.TempoVsTau = capMan.ControlState.TempoVsTau
		ms.ModulationGain = capMan.ControlState.ModulationGain
		ms.PlasticityFrozen = capMan.ControlState.PlasticityFrozen
		ms.MorphologyFrozen = capMan.ControlState.MorphologyFrozen
	}
	if !found && ckptMan != nil && (ckptMan.MorphoNodes > 0 || ckptMan.MorphoEdges > 0 || len(ckptMan.MorphologyStats) > 0) {
		ms.NodeCount = ckptMan.MorphoNodes
		ms.EdgeCount = ckptMan.MorphoEdges
		found = true
	}
	if latestRow != nil {
		if latestRow.NumNodes != nil {
			ms.NodeCount = *latestRow.NumNodes
			found = true
		}
		if latestRow.NumEdges != nil {
			ms.EdgeCount = *latestRow.NumEdges
			found = true
		}
		if latestRow.MeanLocalDim != nil {
			ms.MeanLocalDim = *latestRow.MeanLocalDim
			found = true
		}
		if latestRow.EffectiveRank != nil {
			ms.EffectiveRank = *latestRow.EffectiveRank
			found = true
		}
		if latestRow.NumSplits != nil {
			ms.NumSplits = *latestRow.NumSplits
			found = true
		}
		if latestRow.NumMerges != nil {
			ms.NumMerges = *latestRow.NumMerges
			found = true
		}
		if latestRow.NumPrunes != nil {
			ms.NumPrunes = *latestRow.NumPrunes
			found = true
		}
		if latestRow.ActiveLaw != "" {
			ms.ActiveLaw = latestRow.ActiveLaw
			found = true
		}
		if latestRow.LawBlendAlpha != nil {
			ms.LawBlendAlpha = *latestRow.LawBlendAlpha
		}
		if latestRow.TempoVsTau != nil {
			ms.TempoVsTau = *latestRow.TempoVsTau
		}
		if latestRow.ModulationGain != nil {
			ms.ModulationGain = *latestRow.ModulationGain
		}
		if latestRow.PlasticityFrozen != nil {
			ms.PlasticityFrozen = *latestRow.PlasticityFrozen
		}
		if latestRow.MorphologyFrozen != nil {
			ms.MorphologyFrozen = *latestRow.MorphologyFrozen
		}
	}
	if !found {
		return nil
	}
	return &ms
}

func collectInspectReport(root, indID string, tailN int) (InspectReport, error) {
	if err := validateIndividualID(indID); err != nil {
		return InspectReport{}, err
	}
	indDir := filepath.Join(root, indID)
	if _, err := os.Stat(indDir); err != nil {
		return InspectReport{}, fmt.Errorf("individual %q not found under %s", indID, root)
	}

	rep := InspectReport{
		IndividualID:    indID,
		IndividualDir:   indDir,
		TelemetryChunks: []string{},
		TelemetryTail:   []TelemetryRow{},
		RecentAcks:      []Ack{},
	}

	if m, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json")); err == nil {
		rep.Meta = &m
	}
	if cm, err := readJSONFile[CapabilityManifest](filepath.Join(indDir, "capability_manifest.json")); err == nil {
		rep.CapabilityManifest = &cm
	}

	if v, err := verifyCheckpoint(filepath.Join(indDir, "checkpoints"), ""); err == nil {
		rep.LatestCheckpoint = &v.Manifest
		rep.CheckpointVerified = true
	} else if !errors.Is(err, os.ErrNotExist) {
		// Distinguish missing latest.json vs corrupt checkpoint
		if _, statErr := os.Stat(filepath.Join(indDir, "checkpoints", "latest.json")); statErr == nil {
			rep.CheckpointError = err.Error()
		}
	}

	ts, tsErr := readJSONFile[TelemetrySummary](filepath.Join(indDir, "telemetry_summary.json"))
	if tsErr == nil {
		rep.TelemetrySummary = &ts
	}

	tailLimit := tailN
	if tailLimit < 1 {
		tailLimit = 1
	}
	fastTail, chunkPaths, err := readTelemetryTailFast(indDir, tailLimit)
	if err != nil {
		return InspectReport{}, err
	}
	for _, cp := range chunkPaths {
		rep.TelemetryChunks = append(rep.TelemetryChunks, filepath.Base(cp))
	}

	if tsErr == nil {
		if tailN > 0 && len(fastTail) > 0 {
			if len(fastTail) > tailN {
				rep.TelemetryTail = fastTail[len(fastTail)-tailN:]
			} else {
				rep.TelemetryTail = fastTail
			}
		}
		if ts.TotalFlushed > 0 {
			rep.TelemetryRowCount = int(ts.TotalFlushed)
		} else {
			rep.TelemetryRowCount = len(fastTail)
		}
	} else if len(chunkPaths) <= 1 {
		rows, _, err := readAllTelemetryRows(indDir)
		if err != nil {
			return InspectReport{}, err
		}
		rep.TelemetryRowCount = len(rows)
		if tailN > 0 && len(rows) > 0 {
			start := 0
			if len(rows) > tailN {
				start = len(rows) - tailN
			}
			rep.TelemetryTail = rows[start:]
		}
		if comp := computeSummaryFromRows(rows, len(chunkPaths)); comp != nil {
			rep.TelemetrySummary = comp
		}
		if len(rows) > 0 {
			fastTail = rows[len(rows)-1:]
		}
	} else {
		// Multi-chunk run without telemetry_summary.json: stay O(1) on newest chunk.
		if tailN > 0 && len(fastTail) > 0 {
			if len(fastTail) > tailN {
				rep.TelemetryTail = fastTail[len(fastTail)-tailN:]
			} else {
				rep.TelemetryTail = fastTail
			}
		}
		rep.TelemetryRowCount = len(fastTail)
		if comp := computeSummaryFromRows(fastTail, len(chunkPaths)); comp != nil {
			rep.TelemetrySummary = comp
		}
	}

	var latestRow *TelemetryRow
	if len(fastTail) > 0 {
		latestRow = &fastTail[len(fastTail)-1]
	} else if rep.TelemetrySummary != nil && rep.TelemetrySummary.LastRecord != nil {
		latestRow = rep.TelemetrySummary.LastRecord
	}

	var statusTail []TelemetryRow
	if latestRow != nil {
		statusTail = []TelemetryRow{*latestRow}
	}
	rep.Status = collectIndividualStatusWithTail(root, indID, statusTail)
	rep.MorphologyStats = extractMorphologyStats(rep.CapabilityManifest, latestRow, rep.LatestCheckpoint)

	if pending, err := listPendingCommands(indDir); err == nil {
		rep.PendingCommands = len(pending)
	}
	if acks := readRecentAcks(indDir, 10); len(acks) > 0 {
		rep.RecentAcks = acks
	}
	for _, snapName := range []string{"continuum_v2_snapshot.json", "continuum_snapshot.json"} {
		if snapBytes, err := os.ReadFile(filepath.Join(indDir, snapName)); err == nil {
			trimmed := bytes.TrimSpace(snapBytes)
			if len(trimmed) > 0 && json.Valid(trimmed) {
				rep.ContinuumSnapshot = json.RawMessage(trimmed)
				break
			}
		}
	}
	return rep, nil
}

type continuumMetricsView struct {
	TotalActivations        uint64  `json:"total_activations"`
	TotalTrajectories       uint64  `json:"total_trajectories"`
	ActiveTrajectories      uint64  `json:"active_trajectories"`
	InterruptedTrajectories uint64  `json:"interrupted_trajectories"`
	ReactivatedTrajectories uint64  `json:"reactivated_trajectories"`
	ConvergedTrajectories   uint64  `json:"converged_trajectories"`
	RetrospectiveRevisions  uint64  `json:"retrospective_revisions"`
	AlternativeBranches     uint64  `json:"alternative_branches"`
	QuietRecombinations     uint64  `json:"quiet_recombinations"`
	ActiveNodes             uint32  `json:"active_nodes"`
	TentativeNodes          uint32  `json:"tentative_nodes"`
	DormantNodes            uint32  `json:"dormant_nodes"`
	TombstoneNodes          uint32  `json:"tombstone_nodes"`
	ActiveEdges             uint32  `json:"active_edges"`
	Splits                  uint32  `json:"splits"`
	Merges                  uint32  `json:"merges"`
	Prunes                  uint32  `json:"prunes"`
	DimExpansions           uint32  `json:"dim_expansions"`
	MeanLocalDim            float64 `json:"mean_local_dim"`
	EffectiveRank           float64 `json:"effective_rank"`
	DiversityEntropy        float64 `json:"diversity_entropy"`
	OrganEmissions          uint64  `json:"organ_emissions"`
	OrganConsultations      uint64  `json:"organ_consultations"`
	SegMessagesSent         uint64  `json:"seg_messages_sent"`
	SegMessagesDelivered    uint64  `json:"seg_messages_delivered"`
}

type continuumRegionView struct {
	RegionID          int       `json:"region_id"`
	LawMix            []float64 `json:"law_mix"`
	Omega             float64   `json:"omega"`
	OmegaPhase        *float64  `json:"omega_phase,omitempty"`
	TauSens           float64   `json:"tau_sens"`
	InvestigatorFixed bool      `json:"investigator_fixed"`
	Mode              string    `json:"mode,omitempty"`
}

type continuumOrganView struct {
	PortID       int             `json:"port_id"`
	Attached     *bool           `json:"attached"`
	Role         json.RawMessage `json:"role"`
	Name         string          `json:"name"`
	TrustWeight  float64         `json:"trust_weight"`
	EmitCount    uint64          `json:"emit_count"`
	ConsultCount uint64          `json:"consult_count"`
	QuietTicks   uint64          `json:"quiet_ticks"`
}

type continuumAccountingView struct {
	Splits               uint32 `json:"splits"`
	Merges               uint32 `json:"merges"`
	Prunes               uint32 `json:"prunes"`
	DimExpansions        uint32 `json:"dim_expansions"`
	RetrospectiveRev     uint64 `json:"retrospective_revisions"`
	RetroRevisions       uint64 `json:"retro_revisions"`
	AlternativeBranches  uint64 `json:"alternative_branches"`
	RetroBranchesSpawned uint64 `json:"retro_branches_spawned"`
	WeakForksSpawned     uint64 `json:"weak_forks_spawned"`
	SegMessagesSent      uint64 `json:"seg_messages_sent"`
	SegMsgsSent          uint64 `json:"seg_msgs_sent"`
	SegMessagesDelivered uint64 `json:"seg_messages_delivered"`
	SegMsgsDelivered     uint64 `json:"seg_msgs_delivered"`
}

type continuumCountsView struct {
	ActiveNodes                 uint32  `json:"active_nodes"`
	TentativeNodes              uint32  `json:"tentative_nodes"`
	DormantNodes                uint32  `json:"dormant_nodes"`
	TombstoneNodes              uint32  `json:"tombstone_nodes"`
	ActiveTrajectories          uint64  `json:"active_trajectories"`
	WeakSpeculativeTrajectories uint64  `json:"weak_speculative_trajectories"`
	ConvergedTrajectories       uint64  `json:"converged_trajectories"`
	ActiveEdges                 uint32  `json:"active_edges"`
	GroundedActivations         uint64  `json:"grounded_activations"`
	ImaginedActivations         uint64  `json:"imagined_activations"`
	Remaps                      *int    `json:"remaps"`
	PendingSegMessages          *uint32 `json:"pending_seg_messages"`
}

type continuumSnapshotView struct {
	Metrics            *continuumMetricsView    `json:"metrics"`
	Accounting         *continuumAccountingView `json:"accounting"`
	Stats              *continuumAccountingView `json:"stats"`
	Counts             *continuumCountsView     `json:"counts"`
	GlobalMod          json.RawMessage          `json:"global_mod"`
	Regions            []continuumRegionView    `json:"regions"`
	Organs             []continuumOrganView     `json:"organs"`
	Remaps             []json.RawMessage        `json:"remaps"`
	RecentRemaps       []json.RawMessage        `json:"recent_remaps"`
	RemapCount         *int                     `json:"remap_count"`
	SegQCount          uint32                   `json:"seg_q_count"`
	SegQueueDepth      *uint32                  `json:"seg_queue_depth"`
	PendingSegMessages *uint32                  `json:"pending_seg_messages"`
	SegMessages        []json.RawMessage        `json:"seg_messages"`
}

func parseContinuumGlobalMod(raw json.RawMessage) [6]float64 {
	var out [6]float64
	if len(raw) == 0 {
		return out
	}
	var arr []float64
	if err := json.Unmarshal(raw, &arr); err == nil {
		for i := 0; i < len(arr) && i < 6; i++ {
			out[i] = arr[i]
		}
		return out
	}
	var obj map[string]float64
	if err := json.Unmarshal(raw, &obj); err == nil {
		keys := []string{"surprise", "novelty", "salience", "consol_drive", "uncertainty", "habituation"}
		for i, k := range keys {
			out[i] = obj[k]
		}
	}
	return out
}

func parseContinuumOrganRole(raw json.RawMessage) string {
	if len(raw) == 0 {
		return "none"
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		s = strings.ToLower(strings.TrimSpace(s))
		if s == "" {
			return "none"
		}
		return s
	}
	var n int
	if err := json.Unmarshal(raw, &n); err == nil {
		switch n {
		case 1:
			return "sensory"
		case 2:
			return "associative"
		case 3:
			return "expressive"
		default:
			return "none"
		}
	}
	return "none"
}

func mergeContinuumAccounting(m *continuumMetricsView, acc *continuumAccountingView) {
	if acc == nil {
		return
	}
	if m.Splits == 0 && acc.Splits > 0 {
		m.Splits = acc.Splits
	}
	if m.Merges == 0 && acc.Merges > 0 {
		m.Merges = acc.Merges
	}
	if m.Prunes == 0 && acc.Prunes > 0 {
		m.Prunes = acc.Prunes
	}
	if m.DimExpansions == 0 && acc.DimExpansions > 0 {
		m.DimExpansions = acc.DimExpansions
	}
	if m.RetrospectiveRevisions == 0 {
		if acc.RetrospectiveRev > 0 {
			m.RetrospectiveRevisions = acc.RetrospectiveRev
		} else if acc.RetroRevisions > 0 {
			m.RetrospectiveRevisions = acc.RetroRevisions
		}
	}
	if m.AlternativeBranches == 0 {
		if acc.AlternativeBranches > 0 {
			m.AlternativeBranches = acc.AlternativeBranches
		} else if acc.RetroBranchesSpawned > 0 {
			m.AlternativeBranches = acc.RetroBranchesSpawned
		} else if acc.WeakForksSpawned > 0 {
			m.AlternativeBranches = acc.WeakForksSpawned
		}
	}
	if m.SegMessagesSent == 0 {
		if acc.SegMessagesSent > 0 {
			m.SegMessagesSent = acc.SegMessagesSent
		} else if acc.SegMsgsSent > 0 {
			m.SegMessagesSent = acc.SegMsgsSent
		}
	}
	if m.SegMessagesDelivered == 0 {
		if acc.SegMessagesDelivered > 0 {
			m.SegMessagesDelivered = acc.SegMessagesDelivered
		} else if acc.SegMsgsDelivered > 0 {
			m.SegMessagesDelivered = acc.SegMsgsDelivered
		}
	}
}

func printContinuumSnapshotSummary(raw json.RawMessage) {
	var snap continuumSnapshotView
	if err := json.Unmarshal(raw, &snap); err != nil {
		return
	}
	var m continuumMetricsView
	if snap.Metrics != nil {
		m = *snap.Metrics
	} else {
		_ = json.Unmarshal(raw, &m)
	}
	mergeContinuumAccounting(&m, snap.Accounting)
	mergeContinuumAccounting(&m, snap.Stats)
	if snap.Counts != nil {
		c := snap.Counts
		if m.ActiveNodes == 0 {
			m.ActiveNodes = c.ActiveNodes
		}
		if m.TentativeNodes == 0 {
			m.TentativeNodes = c.TentativeNodes
		}
		if m.DormantNodes == 0 {
			m.DormantNodes = c.DormantNodes
		}
		if m.TombstoneNodes == 0 {
			m.TombstoneNodes = c.TombstoneNodes
		}
		if m.ActiveEdges == 0 {
			m.ActiveEdges = c.ActiveEdges
		}
		if m.ActiveTrajectories == 0 {
			m.ActiveTrajectories = c.ActiveTrajectories
		}
		if m.ConvergedTrajectories == 0 {
			m.ConvergedTrajectories = c.ConvergedTrajectories
		}
		if m.TotalActivations == 0 {
			m.TotalActivations = c.GroundedActivations + c.ImaginedActivations
		}
	}

	remapCount := len(snap.Remaps)
	if len(snap.RecentRemaps) > remapCount {
		remapCount = len(snap.RecentRemaps)
	}
	if snap.RemapCount != nil && *snap.RemapCount > remapCount {
		remapCount = *snap.RemapCount
	}
	if snap.Counts != nil && snap.Counts.Remaps != nil && *snap.Counts.Remaps > remapCount {
		remapCount = *snap.Counts.Remaps
	}

	segQueued := snap.SegQCount
	if snap.SegQueueDepth != nil {
		segQueued = *snap.SegQueueDepth
	} else if snap.PendingSegMessages != nil {
		segQueued = *snap.PendingSegMessages
	} else if snap.Counts != nil && snap.Counts.PendingSegMessages != nil {
		segQueued = *snap.Counts.PendingSegMessages
	} else if segQueued == 0 && len(snap.SegMessages) > 0 {
		segQueued = uint32(len(snap.SegMessages))
	}

	gm := parseContinuumGlobalMod(snap.GlobalMod)

	fmt.Println("ContinuumCore Architecture Summary:")
	fmt.Printf("  Trajectories: active=%d  interrupted=%d  reactivated=%d  converged=%d  retro_rev=%d  alt_branches=%d  quiet_recomb=%d\n",
		m.ActiveTrajectories, m.InterruptedTrajectories, m.ReactivatedTrajectories, m.ConvergedTrajectories,
		m.RetrospectiveRevisions, m.AlternativeBranches, m.QuietRecombinations)
	fmt.Printf("  Morphology:   active=%d  tentative=%d  dormant=%d  tombstone=%d  edges=%d  remaps=%d  splits=%d  merges=%d  prunes=%d  dim_exp=%d  eff_rank=%.3f\n",
		m.ActiveNodes, m.TentativeNodes, m.DormantNodes, m.TombstoneNodes, m.ActiveEdges,
		remapCount, m.Splits, m.Merges, m.Prunes, m.DimExpansions, m.EffectiveRank)
	fmt.Printf("  GlobalMod(6D): surprise=%.3f  novelty=%.3f  salience=%.3f  consol_drive=%.3f  uncertainty=%.3f  habituation=%.3f\n",
		gm[0], gm[1], gm[2], gm[3], gm[4], gm[5])

	if len(snap.Regions) > 0 {
		fmt.Printf("  Regions(%d):\n", len(snap.Regions))
		for i, reg := range snap.Regions {
			rid := reg.RegionID
			if rid == 0 && i > 0 {
				rid = i
			}
			modeLabel := "learned"
			if reg.InvestigatorFixed || strings.EqualFold(reg.Mode, "fixed") {
				modeLabel = "fixed"
			}
			omega := reg.Omega
			if reg.OmegaPhase != nil {
				omega = *reg.OmegaPhase
			}
			var mix [5]float64
			for l := 0; l < len(reg.LawMix) && l < 5; l++ {
				mix[l] = reg.LawMix[l]
			}
			fmt.Printf("    R%d [%s] omega=%.3f  tau_sens=%.3f  law_mix=[L0=%.2f L1=%.2f L2=%.2f L3=%.2f L4=%.2f]\n",
				rid, modeLabel, omega, reg.TauSens, mix[0], mix[1], mix[2], mix[3], mix[4])
		}
	}

	var attached []continuumOrganView
	for _, o := range snap.Organs {
		role := parseContinuumOrganRole(o.Role)
		isAttached := false
		if o.Attached != nil {
			isAttached = *o.Attached
		} else {
			isAttached = o.Name != "" || (role != "" && role != "none")
		}
		if isAttached {
			attached = append(attached, o)
		}
	}
	fmt.Printf("  Organs(%d):\n", len(attached))
	for _, o := range attached {
		role := parseContinuumOrganRole(o.Role)
		fmt.Printf("    port=%d  role=%s  name=%s  trust_weight=%.3f  emit_count=%d  consult_count=%d  quiet_ticks=%d\n",
			o.PortID, role, firstNonEmpty(o.Name, "-"), o.TrustWeight, o.EmitCount, o.ConsultCount, o.QuietTicks)
	}
	fmt.Printf("  SegMessages:  sent=%d  delivered=%d  queued=%d\n",
		m.SegMessagesSent, m.SegMessagesDelivered, segQueued)
}

func runInspect(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		indID  string
		tailN  int
		asJSON bool
	)
	fs.StringVar(&indID, "individual-id", "", "Individual ID (required)")
	fs.IntVar(&tailN, "last", 5, "Number of trailing telemetry rows to include")
	fs.BoolVar(&asJSON, "json", false, "Emit JSON output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if indID == "" {
		return errors.New("inspect requires --individual-id")
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	rep, err := collectInspectReport(root, indID, tailN)
	if err != nil {
		return err
	}
	if asJSON {
		printJSON(rep)
		return nil
	}

	tickS := "-"
	if rep.Status.Tick != nil {
		tickS = strconv.FormatUint(*rep.Status.Tick, 10)
	}
	fmt.Printf("Individual: %s  (role=%s, state=%s, health=%s, tick=%s)\n",
		rep.IndividualID, firstNonEmpty(rep.Status.Role, "-"), rep.Status.EffectiveState, rep.Status.Health, tickS)
	if rep.Meta != nil {
		parentS := "none"
		if rep.Meta.ParentIndividualID != nil {
			parentS = *rep.Meta.ParentIndividualID
			if rep.Meta.ParentCkptID != nil {
				parentS += "@" + *rep.Meta.ParentCkptID
			}
		}
		fmt.Printf("Lineage:    root=%s  parent=%s  substrate=%s (%s)  seed=%d\n",
			rep.Meta.RootID, parentS, rep.Meta.SubstrateName, rep.Meta.SubstrateVersion, rep.Meta.Seed)
	}
	if rep.LatestCheckpoint != nil {
		fmt.Printf("Checkpoint: %s (tick=%d, bytes=%d, verified=%v)\n",
			rep.LatestCheckpoint.CkptID, rep.LatestCheckpoint.Tick, rep.LatestCheckpoint.BinBytes, rep.CheckpointVerified)
	} else if rep.CheckpointError != "" {
		fmt.Printf("Checkpoint: ERROR (%s)\n", rep.CheckpointError)
	} else {
		fmt.Printf("Checkpoint: none\n")
	}
	if rep.MorphologyStats != nil {
		ms := rep.MorphologyStats
		fmt.Printf("Morphology: nodes=%d  edges=%d  local_dim=%.3f  eff_rank=%.3f  splits=%d  merges=%d  prunes=%d\n",
			ms.NodeCount, ms.EdgeCount, ms.MeanLocalDim, ms.EffectiveRank, ms.NumSplits, ms.NumMerges, ms.NumPrunes)
		fmt.Printf("Control:    law=%s (blend=%.3f)  tempo/tau=%.3f  mod_gain=%.3f  plasticity_frozen=%v  morphology_frozen=%v\n",
			firstNonEmpty(ms.ActiveLaw, "default"), ms.LawBlendAlpha, ms.TempoVsTau, ms.ModulationGain, ms.PlasticityFrozen, ms.MorphologyFrozen)
	}
	if rep.TelemetrySummary != nil {
		ts := rep.TelemetrySummary
		fmt.Printf("Telemetry:  chunks=%d  rows=%d  pushed=%d  flushed=%d  dropped=%d  anomalies=%d\n",
			len(rep.TelemetryChunks), rep.TelemetryRowCount, ts.TotalPushed, ts.TotalFlushed, ts.DroppedRecords, ts.TotalAnomalies)
		if ma, ok := ts.Aggregates["mean_act"]; ok {
			fmt.Printf("            mean_act(n=%d): min=%.4f  mean=%.4f  max=%.4f  var=%.6f\n",
				ma.Count, ma.Min, ma.Mean, ma.Max, ma.Var)
		}
		if pm, ok := ts.Aggregates["primary_metric"]; ok {
			fmt.Printf("            primary_metric(n=%d): min=%.4f  mean=%.4f  max=%.4f  var=%.6f\n",
				pm.Count, pm.Min, pm.Mean, pm.Max, pm.Var)
		}
	} else {
		fmt.Printf("Telemetry:  chunks=%d  rows=%d\n", len(rep.TelemetryChunks), rep.TelemetryRowCount)
	}
	if rep.CapabilityManifest != nil && len(rep.CapabilityManifest.Capabilities) > 0 {
		fmt.Printf("Capabilities: %s\n", strings.Join(rep.CapabilityManifest.Capabilities, ", "))
	}
	fmt.Printf("Commands:   pending=%d  recent_acks=%d\n", rep.PendingCommands, len(rep.RecentAcks))
	if len(rep.ContinuumSnapshot) > 0 {
		printContinuumSnapshotSummary(rep.ContinuumSnapshot)
	}
	return nil
}

func runCompare(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("compare", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		idsCSV string
		asJSON bool
	)
	fs.StringVar(&idsCSV, "ids", "", "Comma-separated individual IDs to compare (required)")
	fs.BoolVar(&asJSON, "json", false, "Emit JSON comparison")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(idsCSV) == "" {
		return errors.New("compare requires --ids <id1,id2,...>")
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	rawIDs := strings.Split(idsCSV, ",")
	var ids []string
	seen := map[string]bool{}
	for _, raw := range rawIDs {
		id := strings.TrimSpace(raw)
		if id == "" {
			continue
		}
		if !seen[id] {
			seen[id] = true
			ids = append(ids, id)
		}
	}
	if len(ids) == 0 {
		return errors.New("compare requires at least one valid individual ID in --ids")
	}

	reports := make([]InspectReport, 0, len(ids))
	for _, id := range ids {
		rep, err := collectInspectReport(root, id, 1)
		if err != nil {
			return err
		}
		reports = append(reports, rep)
	}

	type compareRow struct {
		IndividualID   string   `json:"individual_id"`
		Role           string   `json:"role"`
		ParentID       *string  `json:"parent_individual_id"`
		State          string   `json:"state"`
		Health         string   `json:"health"`
		Tick           *uint64  `json:"tick"`
		ActiveSec      *float64 `json:"active_compute_sec"`
		Nodes          *int     `json:"nodes"`
		Edges          *int     `json:"edges"`
		MeanLocalDim   *float64 `json:"mean_local_dim"`
		EffectiveRank  *float64 `json:"effective_rank"`
		NumSplits      *int64   `json:"num_splits"`
		NumPrunes      *int64   `json:"num_prunes"`
		ActiveLaw      string   `json:"active_law"`
		QuietFrac      *float64 `json:"quiet_frac"`
		MaxAbsAct      *float64 `json:"max_abs_act"`
		PrimaryMetric  *float64 `json:"primary_metric"`
		DroppedRecords uint64   `json:"dropped_records"`
		LastCkptID     *string  `json:"last_ckpt_id"`
	}

	rows := make([]compareRow, 0, len(reports))
	for _, rep := range reports {
		cr := compareRow{
			IndividualID: rep.IndividualID,
			Role:         rep.Status.Role,
			State:        rep.Status.EffectiveState,
			Health:       rep.Status.Health,
			Tick:         rep.Status.Tick,
			ActiveSec:    rep.Status.ActiveComputeSec,
			QuietFrac:    rep.Status.QuietFrac,
			MaxAbsAct:    rep.Status.MaxAbsAct,
			LastCkptID:   rep.Status.LastCkptID,
		}
		if rep.Meta != nil {
			cr.ParentID = rep.Meta.ParentIndividualID
		}
		if rep.MorphologyStats != nil {
			ms := rep.MorphologyStats
			n := ms.NodeCount
			e := ms.EdgeCount
			ld := ms.MeanLocalDim
			er := ms.EffectiveRank
			sp := ms.NumSplits
			pr := ms.NumPrunes
			cr.Nodes = &n
			cr.Edges = &e
			cr.MeanLocalDim = &ld
			cr.EffectiveRank = &er
			cr.NumSplits = &sp
			cr.NumPrunes = &pr
			cr.ActiveLaw = ms.ActiveLaw
		}
		if rep.TelemetrySummary != nil {
			cr.DroppedRecords = rep.TelemetrySummary.DroppedRecords
			if rep.TelemetrySummary.LastRecord != nil && rep.TelemetrySummary.LastRecord.PrimaryMetric != nil {
				pm := *rep.TelemetrySummary.LastRecord.PrimaryMetric
				cr.PrimaryMetric = &pm
			}
		}
		if cr.PrimaryMetric == nil && len(rep.TelemetryTail) > 0 && rep.TelemetryTail[len(rep.TelemetryTail)-1].PrimaryMetric != nil {
			pm := *rep.TelemetryTail[len(rep.TelemetryTail)-1].PrimaryMetric
			cr.PrimaryMetric = &pm
		}
		rows = append(rows, cr)
	}

	deltas := make([]map[string]any, 0)
	if len(rows) > 1 {
		base := rows[0]
		for _, r := range rows[1:] {
			d := map[string]any{
				"individual_id": r.IndividualID,
				"baseline_id":   base.IndividualID,
			}
			if r.Tick != nil && base.Tick != nil {
				d["delta_ticks"] = int64(*r.Tick) - int64(*base.Tick)
			}
			if r.Nodes != nil && base.Nodes != nil {
				d["delta_nodes"] = *r.Nodes - *base.Nodes
			}
			if r.Edges != nil && base.Edges != nil {
				d["delta_edges"] = *r.Edges - *base.Edges
			}
			if r.EffectiveRank != nil && base.EffectiveRank != nil {
				d["delta_effective_rank"] = *r.EffectiveRank - *base.EffectiveRank
			}
			if r.PrimaryMetric != nil && base.PrimaryMetric != nil {
				d["delta_primary_metric"] = *r.PrimaryMetric - *base.PrimaryMetric
			}
			deltas = append(deltas, d)
		}
	}

	if asJSON {
		printJSON(map[string]any{
			"root":             root,
			"count":            len(rows),
			"individuals":      rows,
			"deltas_vs_first":  deltas,
		})
		return nil
	}

	header := fmt.Sprintf("%-18s %-10s %-14s %-12s %-8s %-6s %-6s %-7s %-10s %-8s %-7s %s",
		"ID", "ROLE", "PARENT", "STATE", "TICKS", "NODES", "EDGES", "EFF_RK", "LAW", "PRIMARY", "DROPS", "CKPT")
	fmt.Println(header)
	fmt.Println(strings.Repeat("-", len(header)))
	for _, r := range rows {
		parentS := "-"
		if r.ParentID != nil && *r.ParentID != "" {
			parentS = *r.ParentID
		}
		ticksS := "-"
		if r.Tick != nil {
			ticksS = strconv.FormatUint(*r.Tick, 10)
		}
		nodesS := "-"
		if r.Nodes != nil {
			nodesS = strconv.Itoa(*r.Nodes)
		}
		edgesS := "-"
		if r.Edges != nil {
			edgesS = strconv.Itoa(*r.Edges)
		}
		rkS := "-"
		if r.EffectiveRank != nil {
			rkS = fmt.Sprintf("%.2f", *r.EffectiveRank)
		}
		pmS := "-"
		if r.PrimaryMetric != nil {
			pmS = fmt.Sprintf("%.4f", *r.PrimaryMetric)
		}
		ckptS := "-"
		if r.LastCkptID != nil && *r.LastCkptID != "" {
			ckptS = *r.LastCkptID
		}
		fmt.Printf("%-18s %-10s %-14s %-12s %-8s %-6s %-6s %-7s %-10s %-8s %-7d %s\n",
			r.IndividualID, firstNonEmpty(r.Role, "-"), parentS, r.State,
			ticksS, nodesS, edgesS, rkS, firstNonEmpty(r.ActiveLaw, "-"), pmS, r.DroppedRecords, ckptS)
	}
	return nil
}

func validateRegionIDOpt(payload map[string]any, cmdType string) error {
	raw, has := payload["region_id"]
	if !has {
		return nil
	}
	rid, ok := raw.(float64)
	if !ok || math.IsNaN(rid) || math.IsInf(rid, 0) || rid < 0 || rid > 7 || rid != math.Trunc(rid) {
		return fmt.Errorf("%s payload.region_id must be an integer in [0, 7]", cmdType)
	}
	return nil
}

func validateControlPayload(cmdType string, payload map[string]any) error {
	if !validControlTypes[cmdType] {
		return fmt.Errorf("unsupported control type %q; expected set_law|blend_law|set_modulation|set_tempo_vs_tau|set_region_cadence|set_history_influence|set_branch_budget|set_temporal_decay|set_freeze_mask|freeze_plasticity|freeze_morphology|attach_organ|detach_organ|inspect_summary|checkpoint|stop", cmdType)
	}
	if payload == nil {
		payload = map[string]any{}
	}
	switch cmdType {
	case "set_law":
		if err := validateRegionIDOpt(payload, cmdType); err != nil {
			return err
		}
		law, ok := payload["law"].(string)
		if !ok || strings.TrimSpace(law) == "" {
			return errors.New("set_law requires non-empty string payload.law")
		}
	case "blend_law":
		if err := validateRegionIDOpt(payload, cmdType); err != nil {
			return err
		}
		target, _ := payload["target_law"].(string)
		if strings.TrimSpace(target) == "" {
			target, _ = payload["law_b"].(string)
		}
		if strings.TrimSpace(target) == "" {
			return errors.New("blend_law requires non-empty string payload.target_law (or law_b)")
		}
		alpha, ok := payload["alpha"].(float64)
		if !ok || math.IsNaN(alpha) || math.IsInf(alpha, 0) || alpha < 0.0 || alpha > 1.0 {
			return errors.New("blend_law requires finite numeric payload.alpha in [0, 1]")
		}
	case "set_modulation":
		_, hasGain := payload["gain"]
		_, hasBias := payload["bias"]
		if !hasGain && !hasBias {
			return errors.New("set_modulation requires payload.gain and/or payload.bias")
		}
		if hasGain {
			g, ok := payload["gain"].(float64)
			if !ok || math.IsNaN(g) || math.IsInf(g, 0) || g < 0.0 || g > 100.0 {
				return errors.New("set_modulation payload.gain must be finite in [0, 100]")
			}
		}
		if hasBias {
			b, ok := payload["bias"].(float64)
			if !ok || math.IsNaN(b) || math.IsInf(b, 0) || b < -100.0 || b > 100.0 {
				return errors.New("set_modulation payload.bias must be finite in [-100, 100]")
			}
		}
	case "set_tempo_vs_tau":
		if err := validateRegionIDOpt(payload, cmdType); err != nil {
			return err
		}
		tv, ok := payload["tempo_vs_tau"].(float64)
		if !ok || math.IsNaN(tv) || math.IsInf(tv, 0) || tv <= 0.0 || tv > 1000.0 {
			return errors.New("set_tempo_vs_tau requires finite numeric payload.tempo_vs_tau in (0, 1000]")
		}
	case "set_region_cadence":
		if err := validateRegionIDOpt(payload, cmdType); err != nil {
			return err
		}
		cadRaw, hasCad := payload["cadence_rate"]
		if !hasCad {
			cadRaw, hasCad = payload["cadence"]
		}
		omRaw, hasOm := payload["omega_phase"]
		if !hasOm {
			omRaw, hasOm = payload["omega"]
		}
		tauRaw, hasTau := payload["tau_sens"]
		if !hasCad && !hasOm && !hasTau {
			return errors.New("set_region_cadence requires payload.cadence_rate (or cadence), payload.omega_phase (or omega), and/or payload.tau_sens")
		}
		if hasCad {
			v, ok := cadRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0.0 || v > 1000.0 {
				return errors.New("set_region_cadence cadence_rate must be finite in (0, 1000]")
			}
		}
		if hasOm {
			v, ok := omRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v < 0.0 || v > 1000.0 {
				return errors.New("set_region_cadence omega_phase must be finite in [0, 1000]")
			}
		}
		if hasTau {
			v, ok := tauRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0.0 || v > 1000.0 {
				return errors.New("set_region_cadence tau_sens must be finite in (0, 1000]")
			}
		}
	case "set_history_influence":
		if err := validateRegionIDOpt(payload, cmdType); err != nil {
			return err
		}
		infRaw, hasInf := payload["history_influence"]
		if !hasInf {
			infRaw, hasInf = payload["influence"]
		}
		if !hasInf {
			infRaw, hasInf = payload["scale"]
		}
		kdRaw, hasKd := payload["k_deref_trajectories"]
		if !hasInf && !hasKd {
			return errors.New("set_history_influence requires payload.history_influence (or influence/scale) and/or payload.k_deref_trajectories")
		}
		if hasInf {
			v, ok := infRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v < 0.0 || v > 100.0 {
				return errors.New("set_history_influence history_influence must be finite in [0, 100]")
			}
		}
		if hasKd {
			kd, ok := kdRaw.(float64)
			if !ok || math.IsNaN(kd) || math.IsInf(kd, 0) || kd < 0 || kd > 64 || kd != math.Trunc(kd) {
				return errors.New("set_history_influence k_deref_trajectories must be an integer in [0, 64]")
			}
		}
	case "set_branch_budget":
		scRaw, hasSc := payload["branch_budget_scale"]
		if !hasSc {
			scRaw, hasSc = payload["budget_scale"]
		}
		if !hasSc {
			scRaw, hasSc = payload["scale"]
		}
		wfRaw, hasWf := payload["max_weak_forks_per_traj"]
		hzRaw, hasHz := payload["max_horizon_cap"]
		enRaw, hasEn := payload["weak_fork_energy"]
		cdRaw, hasCd := payload["weak_fork_cadence"]
		if !hasSc && !hasWf && !hasHz && !hasEn && !hasCd {
			return errors.New("set_branch_budget requires branch_budget_scale, max_weak_forks_per_traj, max_horizon_cap, weak_fork_energy, and/or weak_fork_cadence")
		}
		if hasSc {
			v, ok := scRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0.0 || v > 100.0 {
				return errors.New("set_branch_budget branch_budget_scale must be finite in (0, 100]")
			}
		}
		if hasWf {
			v, ok := wfRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 64 || v != math.Trunc(v) {
				return errors.New("set_branch_budget max_weak_forks_per_traj must be an integer in [0, 64]")
			}
		}
		if hasHz {
			v, ok := hzRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v < 1 || v > 64 || v != math.Trunc(v) {
				return errors.New("set_branch_budget max_horizon_cap must be an integer in [1, 64]")
			}
		}
		if hasEn {
			v, ok := enRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0.0 || v > 10.0 {
				return errors.New("set_branch_budget weak_fork_energy must be finite in (0, 10]")
			}
		}
		if hasCd {
			v, ok := cdRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0.0 || v > 10.0 {
				return errors.New("set_branch_budget weak_fork_cadence must be finite in (0, 10]")
			}
		}
	case "set_temporal_decay":
		if err := validateRegionIDOpt(payload, cmdType); err != nil {
			return err
		}
		tauRaw, hasTau := payload["temporal_decay_tau"]
		if !hasTau {
			tauRaw, hasTau = payload["tau"]
		}
		scRaw, hasSc := payload["temporal_decay_scale"]
		if !hasSc {
			scRaw, hasSc = payload["scale"]
		}
		lamRaw, hasLam := payload["depth_lambda"]
		if !hasLam {
			lamRaw, hasLam = payload["lambda"]
		}
		if !hasTau && !hasSc && !hasLam {
			return errors.New("set_temporal_decay requires temporal_decay_tau (or tau), temporal_decay_scale (or scale), and/or depth_lambda (or lambda)")
		}
		if hasTau {
			v, ok := tauRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0.0 || v > 10000.0 {
				return errors.New("set_temporal_decay temporal_decay_tau must be finite in (0, 10000]")
			}
		}
		if hasSc {
			v, ok := scRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0.0 || v > 100.0 {
				return errors.New("set_temporal_decay temporal_decay_scale must be finite in (0, 100]")
			}
		}
		if hasLam {
			v, ok := lamRaw.(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0.0 || v > 1000.0 {
				return errors.New("set_temporal_decay depth_lambda must be finite in (0, 1000]")
			}
		}
	case "set_freeze_mask":
		if err := validateRegionIDOpt(payload, cmdType); err != nil {
			return err
		}
		maskRaw, hasMask := payload["freeze_mask"]
		if !hasMask {
			maskRaw, hasMask = payload["mask"]
		}
		flagsRaw, hasFlags := payload["flags"]
		if !hasMask && !hasFlags {
			return errors.New("set_freeze_mask requires payload.freeze_mask (or mask) integer bitmask and/or payload.flags")
		}
		if hasMask {
			m, ok := maskRaw.(float64)
			if !ok || math.IsNaN(m) || math.IsInf(m, 0) || m < 0 || m > float64(0xFFFFFFFF) || m != math.Trunc(m) {
				return errors.New("set_freeze_mask payload.freeze_mask must be a uint32 integer in [0, 4294967295]")
			}
		}
		if hasFlags {
			switch v := flagsRaw.(type) {
			case []any:
				for _, item := range v {
					s, ok := item.(string)
					if !ok || strings.TrimSpace(s) == "" {
						return errors.New("set_freeze_mask payload.flags array entries must be non-empty strings")
					}
				}
			case map[string]any:
				for k, val := range v {
					if strings.TrimSpace(k) == "" {
						return errors.New("set_freeze_mask payload.flags keys must be non-empty")
					}
					if _, ok := val.(bool); !ok {
						return fmt.Errorf("set_freeze_mask payload.flags[%q] must be boolean", k)
					}
				}
			default:
				return errors.New("set_freeze_mask payload.flags must be a string array or boolean map")
			}
		}
		if modeRaw, hasMode := payload["mode"]; hasMode {
			mStr, ok := modeRaw.(string)
			if !ok {
				return errors.New("set_freeze_mask payload.mode must be string: set|or|add|clear")
			}
			switch strings.ToLower(strings.TrimSpace(mStr)) {
			case "set", "or", "add", "clear":
			default:
				return fmt.Errorf("set_freeze_mask invalid payload.mode %q; expected set|or|add|clear", mStr)
			}
		}
	case "freeze_plasticity", "freeze_morphology":
		if _, ok := payload["frozen"].(bool); !ok {
			return fmt.Errorf("%s requires boolean payload.frozen", cmdType)
		}
	case "attach_organ":
		organ, _ := payload["organ"].(string)
		name, _ := payload["name"].(string)
		roleRaw, hasRole := payload["role"]
		if strings.TrimSpace(organ) == "" {
			if strings.TrimSpace(name) == "" {
				return errors.New("attach_organ requires non-empty string payload.name (or legacy payload.organ)")
			}
			if !hasRole {
				return errors.New("attach_organ requires payload.role (sensory|associative|expressive)")
			}
		}
		if hasRole {
			roleStr, ok := roleRaw.(string)
			if !ok {
				return errors.New("attach_organ payload.role must be string: sensory|associative|expressive")
			}
			switch strings.ToLower(strings.TrimSpace(roleStr)) {
			case "sensory", "associative", "expressive":
			default:
				return fmt.Errorf("attach_organ invalid payload.role %q; expected sensory|associative|expressive", roleStr)
			}
		}
		if portRaw, hasPort := payload["port_id"]; hasPort {
			pid, ok := portRaw.(float64)
			if !ok || math.IsNaN(pid) || math.IsInf(pid, 0) || pid < 0 || pid != math.Trunc(pid) {
				return errors.New("attach_organ payload.port_id must be a non-negative integer")
			}
		}
	case "detach_organ":
		organ, _ := payload["organ"].(string)
		name, _ := payload["name"].(string)
		roleRaw, hasRole := payload["role"]
		portRaw, hasPort := payload["port_id"]
		hasNameOrOrgan := strings.TrimSpace(organ) != "" || strings.TrimSpace(name) != ""
		if !hasNameOrOrgan && !hasRole && !hasPort {
			return errors.New("detach_organ requires payload.port_id, payload.name, payload.role, or payload.organ")
		}
		if hasRole {
			roleStr, ok := roleRaw.(string)
			if !ok || strings.TrimSpace(roleStr) == "" {
				return errors.New("detach_organ payload.role must be a non-empty string")
			}
			switch strings.ToLower(strings.TrimSpace(roleStr)) {
			case "sensory", "associative", "expressive":
			default:
				return fmt.Errorf("detach_organ invalid payload.role %q; expected sensory|associative|expressive", roleStr)
			}
		}
		if hasPort {
			pid, ok := portRaw.(float64)
			if !ok || math.IsNaN(pid) || math.IsInf(pid, 0) || pid < 0 || pid != math.Trunc(pid) {
				return errors.New("detach_organ payload.port_id must be a non-negative integer")
			}
		}
	}
	return nil
}

func dispatchControlCommand(
	root, indID, cmdType string,
	payload map[string]any,
	cmdID string,
	ttlSec float64,
	wait bool,
	timeoutSec float64,
	allowReference bool,
) (map[string]any, error) {
	return dispatchControlCommandContext(context.Background(), root, indID, cmdType, payload, cmdID, ttlSec, wait, timeoutSec, allowReference)
}

func dispatchControlCommandContext(
	ctx context.Context,
	root, indID, cmdType string,
	payload map[string]any,
	cmdID string,
	ttlSec float64,
	wait bool,
	timeoutSec float64,
	allowReference bool,
) (map[string]any, error) {
	if err := validateIndividualID(indID); err != nil {
		return nil, err
	}
	indDir := filepath.Join(root, indID)
	meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
	if err != nil {
		return nil, fmt.Errorf("individual %q not initialized at %s: %w", indID, indDir, err)
	}
	if isV4Individual(&meta) {
		return dispatchV4Control(ctx, root, indID, meta, cmdType, payload, cmdID, ttlSec, wait, timeoutSec, allowReference)
	}
	if err := validateControlPayload(cmdType, payload); err != nil {
		return nil, err
	}

	refOverride := false
	if meta.Role == "reference" {
		if !allowReference {
			return nil, fmt.Errorf(
				"SAFETY GUARD: individual %q has role=\"reference\"; dynamic control %q is blocked on reference individuals (use a fork or pass --allow-reference to override)",
				indID, cmdType,
			)
		}
		refOverride = true
		fmt.Fprintf(os.Stderr, "WARNING: --allow-reference override used for %s on reference individual %s\n", cmdType, indID)
	}

	res, err := enqueueCommand(indDir, cmdType, payload, cmdID, ttlSec, false)
	if err != nil {
		return nil, err
	}
	if wait && (res.IdempotentHit == nil || *res.IdempotentHit != "ack") {
		ack, err := waitForAckContext(ctx, indDir, res.CmdID, time.Duration(timeoutSec*float64(time.Second)))
		if err != nil {
			return nil, err
		}
		res.Ack = ack
	}

	out := map[string]any{
		"individual_id":           indID,
		"role":                    meta.Role,
		"reference_guard_override": refOverride,
		"idempotent_hit":          res.IdempotentHit,
		"cmd_id":                  res.CmdID,
		"path":                    res.Path,
		"command":                 res.Command,
		"ack":                     res.Ack,
	}
	return out, nil
}

func runControl(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("control", flag.ContinueOnError)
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
	fs.StringVar(&cmdType, "type", "", "Control type: set_law|blend_law|set_modulation|set_tempo_vs_tau|set_region_cadence|set_history_influence|set_branch_budget|set_temporal_decay|set_freeze_mask|freeze_plasticity|freeze_morphology|attach_organ|detach_organ|inspect_summary|checkpoint|stop")
	fs.StringVar(&payloadRaw, "payload", "{}", "JSON object string or @path/to/file.json")
	fs.StringVar(&cmdID, "cmd-id", "", "Optional explicit idempotency cmd_id")
	fs.Float64Var(&ttlSec, "ttl-sec", 300.0, "Command TTL in seconds")
	fs.BoolVar(&wait, "wait", false, "Wait for ack")
	fs.Float64Var(&timeoutSec, "timeout-sec", 30.0, "Ack wait timeout in seconds")
	fs.BoolVar(&allowReference, "allow-reference", false, "Allow dynamic control on role=reference individual (explicit override)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if indID == "" || cmdType == "" {
		return errors.New("control requires --individual-id and --type")
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	payload, err := parsePayload(payloadRaw)
	if err != nil {
		return err
	}
	out, err := dispatchControlCommand(root, indID, cmdType, payload, cmdID, ttlSec, wait, timeoutSec, allowReference)
	if err != nil {
		return err
	}
	printJSON(out)
	return nil
}
