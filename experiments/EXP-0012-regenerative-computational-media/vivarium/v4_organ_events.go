package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	organEventsMaxFileBytes   = 8 * 1024 * 1024
	organEventsMaxGlobalBytes = 16 * 1024 * 1024
	organEventsMaxLineBytes   = 256 * 1024
	organEventsDefaultLimit   = 100
	organEventsMaxLimit       = 500
	organEventsMaxRotations   = 4
	organEventsMaxFilesPerRun = 8
)

type OrganEventsFilter struct {
	Host              string
	RunID             string
	IntentID          string
	Phase             string
	Status            string
	FromMs            *int64
	ToMs              *int64
	LifetimeFromMs    *int64
	LifetimeToMs      *int64
	Limit             int
	IncludeDiagnostic bool
	LocalOnly         bool
}

type OrganEventRecord struct {
	RunID           string         `json:"run_id"`
	Host            string         `json:"host"`
	LineageID       string         `json:"lineage_id,omitempty"`
	EventID         string         `json:"event_id,omitempty"`
	WallUTC         string         `json:"wall_utc,omitempty"`
	WallEpochMs     int64          `json:"wall_epoch_ms,omitempty"`
	LifetimeMs      *int64         `json:"lifetime_ms,omitempty"`
	IntentID        string         `json:"intent_id,omitempty"`
	WaitGeneration  string         `json:"wait_generation,omitempty"`
	Phase           string         `json:"phase,omitempty"`
	Capability      string         `json:"capability,omitempty"`
	TrajID          string         `json:"traj_id,omitempty"`
	SourceActID     string         `json:"source_act_id,omitempty"`
	ResultActIDs    []string       `json:"result_act_ids,omitempty"`
	GroupID         string         `json:"group_id,omitempty"`
	Status          string         `json:"status,omitempty"`
	LatencyMs       *float64       `json:"latency_ms,omitempty"`
	StateRevision   string         `json:"state_revision,omitempty"`
	ModelProfile    string         `json:"model_profile_fingerprint,omitempty"`
	Provenance      any            `json:"provenance,omitempty"`
	Reason          string         `json:"reason,omitempty"`
	DiagnosticText  string         `json:"derived_diagnostic_text,omitempty"`
	DiagnosticLabel string         `json:"diagnostic_label,omitempty"`
	Event           map[string]any `json:"event"`
}

type OrganEventsCoverage struct {
	FilesRead          int    `json:"files_read"`
	BytesRead          int64  `json:"bytes_read"`
	PartialLines       int    `json:"partial_lines"`
	CorruptLines       int    `json:"corrupt_lines"`
	OversizeLines      int    `json:"oversize_lines"`
	DuplicateEventIDs  int    `json:"duplicate_event_ids"`
	TruncatedByCap     bool   `json:"truncated_by_cap"`
	OldestWallEpochMs  *int64 `json:"oldest_wall_epoch_ms"`
	NewestWallEpochMs  *int64 `json:"newest_wall_epoch_ms"`
	SchemaVersion      int    `json:"schema_version"`
	IncludesDiagnostic bool   `json:"includes_diagnostic"`
}

func parseOrganEventsFilter(q url.Values) (OrganEventsFilter, error) {
	f := OrganEventsFilter{
		Host:      strings.TrimSpace(q.Get("host")),
		RunID:     strings.TrimSpace(q.Get("run_id")),
		IntentID:  strings.TrimSpace(q.Get("intent_id")),
		Phase:     strings.ToLower(strings.TrimSpace(q.Get("phase"))),
		Status:    strings.ToLower(strings.TrimSpace(q.Get("status"))),
		Limit:     organEventsDefaultLimit,
		LocalOnly: q.Get("_local") == "1",
	}
	if f.RunID == "" {
		f.RunID = strings.TrimSpace(q.Get("run"))
	}
	if f.RunID != "" {
		if err := validateIndividualID(f.RunID); err != nil {
			return f, err
		}
	}
	inc := strings.ToLower(strings.TrimSpace(q.Get("include_diagnostic")))
	if inc == "1" || inc == "true" {
		f.IncludeDiagnostic = true
	}
	if raw := strings.TrimSpace(q.Get("from")); raw != "" {
		ms, err := parseTimestampMs(raw)
		if err != nil {
			return f, fmt.Errorf("invalid from timestamp %q: %w", raw, err)
		}
		f.FromMs = &ms
	}
	if raw := strings.TrimSpace(q.Get("to")); raw != "" {
		ms, err := parseTimestampMs(raw)
		if err != nil {
			return f, fmt.Errorf("invalid to timestamp %q: %w", raw, err)
		}
		f.ToMs = &ms
	}
	if f.FromMs != nil && f.ToMs != nil && *f.FromMs > *f.ToMs {
		return f, fmt.Errorf("from (%d) must be <= to (%d)", *f.FromMs, *f.ToMs)
	}
	if raw := strings.TrimSpace(q.Get("lifetime_from_ms")); raw != "" {
		ms, err := strconv.ParseInt(raw, 10, 64)
		if err != nil {
			return f, fmt.Errorf("invalid lifetime_from_ms %q: %w", raw, err)
		}
		f.LifetimeFromMs = &ms
	}
	if raw := strings.TrimSpace(q.Get("lifetime_to_ms")); raw != "" {
		ms, err := strconv.ParseInt(raw, 10, 64)
		if err != nil {
			return f, fmt.Errorf("invalid lifetime_to_ms %q: %w", raw, err)
		}
		f.LifetimeToMs = &ms
	}
	if f.LifetimeFromMs != nil && f.LifetimeToMs != nil && *f.LifetimeFromMs > *f.LifetimeToMs {
		return f, fmt.Errorf("lifetime_from_ms (%d) must be <= lifetime_to_ms (%d)", *f.LifetimeFromMs, *f.LifetimeToMs)
	}
	if lim := strings.TrimSpace(q.Get("limit")); lim != "" {
		n, err := strconv.Atoi(lim)
		if err != nil || n <= 0 {
			return f, fmt.Errorf("invalid limit %q (must be positive integer)", lim)
		}
		if n > organEventsMaxLimit {
			n = organEventsMaxLimit
		}
		f.Limit = n
	}
	return f, nil
}

func asExactString(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case json.Number:
		return x.String()
	case int64:
		return strconv.FormatInt(x, 10)
	case uint64:
		return strconv.FormatUint(x, 10)
	case int:
		return strconv.Itoa(x)
	case float64:
		return strconv.FormatInt(int64(x), 10)
	default:
		return ""
	}
}

func asExactInt64(v any) (int64, bool) {
	switch x := v.(type) {
	case json.Number:
		if i, err := x.Int64(); err == nil {
			return i, true
		}
		if f, err := x.Float64(); err == nil {
			return int64(f), true
		}
		return 0, false
	case string:
		i, err := strconv.ParseInt(strings.TrimSpace(x), 10, 64)
		return i, err == nil
	default:
		return asInt64(v)
	}
}

func asStringSlice(v any) []string {
	arr, ok := v.([]any)
	if !ok || len(arr) == 0 {
		return nil
	}
	out := make([]string, 0, len(arr))
	for _, item := range arr {
		if s := asExactString(item); s != "" {
			out = append(out, s)
		}
	}
	return out
}

func discoverOrganEventFiles(indDir string) []string {
	var files []string
	seen := make(map[string]bool)
	add := func(p string) {
		if seen[p] || len(files) >= organEventsMaxFilesPerRun {
			return
		}
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			seen[p] = true
			files = append(files, p)
		}
	}
	add(filepath.Join(indDir, "organ_events.jsonl"))
	for i := 1; i <= organEventsMaxRotations; i++ {
		add(filepath.Join(indDir, fmt.Sprintf("organ_events.jsonl.%d", i)))
	}
	if matches, err := filepath.Glob(filepath.Join(indDir, "organ_events_*.jsonl")); err == nil {
		sort.Strings(matches)
		for _, m := range matches {
			add(m)
		}
	}
	return files
}

func decodeOrganEventMap(line []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(line))
	dec.UseNumber()
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil {
		return nil, err
	}
	if obj == nil {
		return nil, fmt.Errorf("null json object")
	}
	return obj, nil
}

func readOrganEventFiles(
	indDir, runID, host string,
	f OrganEventsFilter,
	remainingGlobal *int64,
	seenIDs map[string]bool,
	cov *OrganEventsCoverage,
) []OrganEventRecord {
	files := discoverOrganEventFiles(indDir)
	var out []OrganEventRecord

	for _, fp := range files {
		if *remainingGlobal <= 0 {
			cov.TruncatedByCap = true
			break
		}
		fh, err := os.Open(fp)
		if err != nil {
			continue
		}
		fileBudget := int64(organEventsMaxFileBytes)
		if *remainingGlobal < fileBudget {
			fileBudget = *remainingGlobal
		}
		cov.FilesRead++

		r := bufio.NewReaderSize(io.LimitReader(fh, fileBudget), 32*1024)
		var fileRead int64
		for {
			line, err := r.ReadBytes('\n')
			if len(line) > 0 {
				fileRead += int64(len(line))
				cov.BytesRead += int64(len(line))
				*remainingGlobal -= int64(len(line))

				if err == io.EOF && line[len(line)-1] != '\n' {
					// Check if truncated by budget/cap or genuine trailing partial line.
					trimmed := bytes.TrimSpace(line)
					if len(trimmed) > 0 {
						if obj, uerr := decodeOrganEventMap(trimmed); uerr == nil {
							if rec, ok := buildOrganEventRecord(obj, runID, host, f, seenIDs, cov); ok {
								out = append(out, rec)
							}
						} else {
							cov.PartialLines++
						}
					}
					break
				}
				if len(line) > organEventsMaxLineBytes {
					cov.OversizeLines++
					if err != nil {
						break
					}
					continue
				}
				trimmed := bytes.TrimSpace(line)
				if len(trimmed) > 0 {
					obj, uerr := decodeOrganEventMap(trimmed)
					if uerr != nil {
						cov.CorruptLines++
					} else if rec, ok := buildOrganEventRecord(obj, runID, host, f, seenIDs, cov); ok {
						out = append(out, rec)
					}
				}
			}
			if err != nil {
				break
			}
		}
		if fileRead >= fileBudget {
			if info, serr := fh.Stat(); serr == nil && info.Size() > fileRead {
				cov.TruncatedByCap = true
			}
		}
		_ = fh.Close()
	}
	return out
}

func buildOrganEventRecord(
	obj map[string]any,
	runID, host string,
	f OrganEventsFilter,
	seenIDs map[string]bool,
	cov *OrganEventsCoverage,
) (OrganEventRecord, bool) {
	rec := OrganEventRecord{
		RunID:          runID,
		Host:           host,
		LineageID:      asExactString(obj["lineage_id"]),
		EventID:        asExactString(obj["event_id"]),
		IntentID:       asExactString(obj["intent_id"]),
		WaitGeneration: asExactString(obj["wait_generation"]),
		Phase:          asExactString(obj["phase"]),
		Capability:     asExactString(obj["capability"]),
		TrajID:         asExactString(obj["traj_id"]),
		SourceActID:    asExactString(obj["source_act_id"]),
		ResultActIDs:   asStringSlice(obj["result_act_ids"]),
		GroupID:        asExactString(obj["group_id"]),
		Status:         asExactString(obj["status"]),
		StateRevision:  asExactString(obj["state_revision"]),
		ModelProfile:   asExactString(obj["model_profile_fingerprint"]),
		Provenance:     obj["provenance"],
		Reason:         asExactString(obj["reason"]),
		Event:          obj,
	}
	if rec.ModelProfile == "" {
		rec.ModelProfile = asExactString(obj["model_profile"])
	}
	if hid := asExactString(obj["host_id"]); hid != "" {
		rec.Host = hid
	} else if hid := asExactString(obj["host"]); hid != "" {
		rec.Host = hid
	}
	if rid := asExactString(obj["run_id"]); rid != "" {
		rec.RunID = rid
	}
	if wu := asExactString(obj["wall_utc"]); wu != "" {
		rec.WallUTC = wu
		if t, err := parseUTC(wu); err == nil {
			rec.WallEpochMs = t.UnixMilli()
		}
	}
	if rec.WallEpochMs == 0 {
		if ms, ok := asExactInt64(obj["wall_epoch_ms"]); ok {
			rec.WallEpochMs = ms
			if rec.WallUTC == "" && ms > 0 {
				rec.WallUTC = time.UnixMilli(ms).UTC().Format(time.RFC3339Nano)
			}
		}
	}
	if lm, ok := asExactInt64(obj["lifetime_ms"]); ok {
		rec.LifetimeMs = &lm
	}
	if lat, ok := asFloat64(obj["latency_ms"]); ok {
		rec.LatencyMs = finitePtr(lat)
	}

	// Track coverage range over all parseable records before query filtering.
	if rec.WallEpochMs > 0 {
		if cov.OldestWallEpochMs == nil || rec.WallEpochMs < *cov.OldestWallEpochMs {
			v := rec.WallEpochMs
			cov.OldestWallEpochMs = &v
		}
		if cov.NewestWallEpochMs == nil || rec.WallEpochMs > *cov.NewestWallEpochMs {
			v := rec.WallEpochMs
			cov.NewestWallEpochMs = &v
		}
	}

	// Deduplicate by (host, run_id, event_id) when event_id is present.
	if rec.EventID != "" {
		key := rec.Host + "|" + rec.RunID + "|" + rec.EventID
		if seenIDs[key] {
			cov.DuplicateEventIDs++
			return OrganEventRecord{}, false
		}
		seenIDs[key] = true
	}

	// Strip derived diagnostic text unless explicitly requested (never mix with native state).
	diagText := ""
	for _, k := range []string{"derived_diagnostic_text", "diagnostic_text", "diagnostic_preview"} {
		if s := asExactString(obj[k]); s != "" && diagText == "" {
			diagText = s
		}
		if !f.IncludeDiagnostic {
			delete(obj, k)
		}
	}
	if f.IncludeDiagnostic && diagText != "" {
		rec.DiagnosticText = diagText
		rec.DiagnosticLabel = "derived_external_diagnostic_not_native_truth"
	}

	// Apply filters.
	if f.Host != "" && rec.Host != f.Host {
		return OrganEventRecord{}, false
	}
	if f.IntentID != "" && rec.IntentID != f.IntentID {
		return OrganEventRecord{}, false
	}
	if f.Phase != "" && strings.ToLower(rec.Phase) != f.Phase {
		return OrganEventRecord{}, false
	}
	if f.Status != "" && strings.ToLower(rec.Status) != f.Status {
		return OrganEventRecord{}, false
	}
	if f.FromMs != nil && (rec.WallEpochMs == 0 || rec.WallEpochMs < *f.FromMs) {
		return OrganEventRecord{}, false
	}
	if f.ToMs != nil && (rec.WallEpochMs == 0 || rec.WallEpochMs > *f.ToMs) {
		return OrganEventRecord{}, false
	}
	if f.LifetimeFromMs != nil && (rec.LifetimeMs == nil || *rec.LifetimeMs < *f.LifetimeFromMs) {
		return OrganEventRecord{}, false
	}
	if f.LifetimeToMs != nil && (rec.LifetimeMs == nil || *rec.LifetimeMs > *f.LifetimeToMs) {
		return OrganEventRecord{}, false
	}
	return rec, true
}

func (s *V4Sampler) QueryOrganEvents(ctx context.Context, f OrganEventsFilter) ([]OrganEventRecord, OrganEventsCoverage, []map[string]string) {
	var events []OrganEventRecord
	var peerNotes []map[string]string
	cov := OrganEventsCoverage{
		SchemaVersion:      1,
		IncludesDiagnostic: f.IncludeDiagnostic,
	}
	seenIDs := make(map[string]bool)
	remaining := int64(organEventsMaxGlobalBytes)

	ids, err := discoverIndividualIDs(s.root)
	if err == nil {
		sort.Strings(ids)
		for _, id := range ids {
			if f.RunID != "" && id != f.RunID {
				continue
			}
			indDir := filepath.Join(s.root, id)
			host := s.hostID
			if meta, merr := readJSONFile[Meta](filepath.Join(indDir, "meta.json")); merr == nil && meta.Host != "" {
				host = meta.Host
			}
			events = append(events, readOrganEventFiles(indDir, id, host, f, &remaining, seenIDs, &cov)...)
		}
	}

	// Best-effort peer federation with cycle prevention (_local=1) and short deadline.
	if !f.LocalOnly && len(s.peers) > 0 && (f.Host == "" || f.Host != s.hostID) {
		q := url.Values{}
		q.Set("_local", "1")
		if f.Host != "" {
			q.Set("host", f.Host)
		}
		if f.RunID != "" {
			q.Set("run_id", f.RunID)
		}
		if f.IntentID != "" {
			q.Set("intent_id", f.IntentID)
		}
		if f.Phase != "" {
			q.Set("phase", f.Phase)
		}
		if f.Status != "" {
			q.Set("status", f.Status)
		}
		if f.FromMs != nil {
			q.Set("from", strconv.FormatInt(*f.FromMs, 10))
		}
		if f.ToMs != nil {
			q.Set("to", strconv.FormatInt(*f.ToMs, 10))
		}
		if f.LifetimeFromMs != nil {
			q.Set("lifetime_from_ms", strconv.FormatInt(*f.LifetimeFromMs, 10))
		}
		if f.LifetimeToMs != nil {
			q.Set("lifetime_to_ms", strconv.FormatInt(*f.LifetimeToMs, 10))
		}
		if f.IncludeDiagnostic {
			q.Set("include_diagnostic", "1")
		}
		q.Set("limit", strconv.Itoa(f.Limit))

		for _, p := range s.peers {
			if f.Host != "" && p.Name != f.Host {
				continue
			}
			pCtx, cancel := context.WithTimeout(ctx, 1200*time.Millisecond)
			var resp struct {
				Events []OrganEventRecord `json:"events"`
			}
			perr := s.fetchPeerJSON(pCtx, strings.TrimRight(p.URL, "/")+"/api/v1/organ/events?"+q.Encode(), &resp)
			cancel()
			if perr != nil {
				peerNotes = append(peerNotes, map[string]string{
					"peer":   p.Name,
					"status": "unavailable",
					"reason": perr.Error(),
				})
				continue
			}
			for _, ev := range resp.Events {
				if ev.EventID != "" {
					key := ev.Host + "|" + ev.RunID + "|" + ev.EventID
					if seenIDs[key] {
						cov.DuplicateEventIDs++
						continue
					}
					seenIDs[key] = true
				}
				events = append(events, ev)
			}
		}
	}

	sort.Slice(events, func(i, j int) bool {
		if events[i].WallEpochMs != events[j].WallEpochMs {
			return events[i].WallEpochMs > events[j].WallEpochMs
		}
		return events[i].EventID > events[j].EventID
	})
	if len(events) > f.Limit {
		events = events[:f.Limit]
	}
	if events == nil {
		events = []OrganEventRecord{}
	}
	return events, cov, peerNotes
}

func (s *V4Sampler) HandleOrganEvents(w http.ResponseWriter, r *http.Request) {
	f, err := parseOrganEventsFilter(r.URL.Query())
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_query", err.Error(), nil)
		return
	}
	events, cov, peerNotes := s.QueryOrganEvents(r.Context(), f)
	resp := map[string]any{
		"wall_utc": time.Now().UTC().Format(time.RFC3339Nano),
		"count":    len(events),
		"events":   events,
		"coverage": cov,
	}
	if len(peerNotes) > 0 {
		resp["peers"] = peerNotes
	}
	writeAPIJSON(w, http.StatusOK, resp)
}
