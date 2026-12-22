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
	"sync"
	"time"
)

const (
	microscopeMaxFileBytes    = 8 * 1024 * 1024
	microscopeMaxGlobalBytes  = 32 * 1024 * 1024
	microscopeMaxRotatedFiles = 16
	microscopeMaxLineBytes    = 128 * 1024
	microscopeMaxSidecarBytes = 4 * 1024 * 1024
	microscopeDefaultLimit    = 100
	microscopeMaxLimit        = 500
	microscopeScanDeadline    = 2 * time.Second
	microscopePeerTimeout     = 1200 * time.Millisecond
	microscopeCacheMaxEntries = 32
)

type MicroscopeFilter struct {
	Host           string
	RunID          string
	TrajID         string
	ActID          string
	FromMs         *int64
	ToMs           *int64
	LifetimeFromMs *int64
	LifetimeToMs   *int64
	IncludeVectors bool
	LocalOnly      bool
	Limit          int
}

type MicroscopeSample struct {
	RunID                string         `json:"run_id"`
	Host                 string         `json:"host"`
	SampleID             string         `json:"sample_id,omitempty"`
	WallUTC              string         `json:"wall_utc,omitempty"`
	WallEpochMs          int64          `json:"wall_epoch_ms,omitempty"`
	LifetimeMs           *int64         `json:"lifetime_ms,omitempty"`
	TrajID               string         `json:"traj_id,omitempty"`
	ActID                string         `json:"act_id,omitempty"`
	Role                 string         `json:"role,omitempty"`
	Raw                  map[string]any `json:"sample"`
	InterpretationStatus string         `json:"interpretation_status,omitempty"`
	Interpretation       map[string]any `json:"interpretation,omitempty"`
}

type MicroscopeCoverage struct {
	OldestWallEpochMs    *int64 `json:"oldest_wall_epoch_ms,omitempty"`
	NewestWallEpochMs    *int64 `json:"newest_wall_epoch_ms,omitempty"`
	OldestLifetimeMs     *int64 `json:"oldest_lifetime_ms,omitempty"`
	NewestLifetimeMs     *int64 `json:"newest_lifetime_ms,omitempty"`
	FilesRead            int    `json:"files_read"`
	BytesRead            int64  `json:"bytes_read"`
	GlobalByteCap        int64  `json:"global_byte_cap"`
	TruncatedByBudget    bool   `json:"truncated_by_budget"`
	PartialTrailingLines int    `json:"partial_trailing_lines"`
	CorruptLines         int    `json:"corrupt_lines"`
	OversizeLines        int    `json:"oversize_lines"`
	DuplicateSampleIDs   int    `json:"duplicate_sample_ids"`
	CacheHit             bool   `json:"cache_hit,omitempty"`
	SidecarLoaded        bool   `json:"sidecar_loaded"`
	SidecarCount         int    `json:"sidecar_count"`
}

type microscopeCacheEntry struct {
	sig     string
	samples []MicroscopeSample
	diag    MicroscopeCoverage
	sidecar map[string]map[string]any
	scSig   string
	scLoad  bool
}

var (
	microscopeCacheMu sync.Mutex
	microscopeCache   = make(map[string]*microscopeCacheEntry)
	microscopeOrder   []string
)

func parseBoolParam(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func parseMicroscopeFilter(q url.Values) (MicroscopeFilter, error) {
	f := MicroscopeFilter{
		Host:           strings.TrimSpace(q.Get("host")),
		RunID:          strings.TrimSpace(q.Get("run_id")),
		TrajID:         strings.TrimSpace(q.Get("traj_id")),
		ActID:          strings.TrimSpace(q.Get("act_id")),
		IncludeVectors: parseBoolParam(q.Get("include_vectors")),
		LocalOnly:      parseBoolParam(q.Get("local_only")),
		Limit:          microscopeDefaultLimit,
	}
	if f.RunID == "" {
		f.RunID = strings.TrimSpace(q.Get("run"))
	}
	if f.RunID != "" {
		if err := validateIndividualID(f.RunID); err != nil {
			return f, err
		}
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
		if err != nil || ms < 0 {
			return f, fmt.Errorf("invalid lifetime_from_ms %q", raw)
		}
		f.LifetimeFromMs = &ms
	}
	if raw := strings.TrimSpace(q.Get("lifetime_to_ms")); raw != "" {
		ms, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || ms < 0 {
			return f, fmt.Errorf("invalid lifetime_to_ms %q", raw)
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
		if n > microscopeMaxLimit {
			n = microscopeMaxLimit
		}
		f.Limit = n
	}
	return f, nil
}

// enumerateMicroscopeFiles returns exact bounded rotation names newest-first:
// microscope_samples.jsonl, .1, .2, ..., plus any legacy microscope_*.jsonl.
func enumerateMicroscopeFiles(indDir string) []string {
	seen := make(map[string]bool)
	var files []string
	add := func(p string) {
		if seen[p] {
			return
		}
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			seen[p] = true
			files = append(files, p)
		}
	}
	primary := filepath.Join(indDir, "microscope_samples.jsonl")
	add(primary)
	for i := 1; i <= microscopeMaxRotatedFiles; i++ {
		add(fmt.Sprintf("%s.%d", primary, i))
	}
	if matches, err := filepath.Glob(filepath.Join(indDir, "microscope_*.jsonl")); err == nil {
		sort.Strings(matches)
		for _, m := range matches {
			base := filepath.Base(m)
			if base == "microscope_interpretations.jsonl" {
				continue
			}
			add(m)
		}
	}
	return files
}

func filesSignature(files []string) string {
	var b strings.Builder
	for _, fp := range files {
		if info, err := os.Stat(fp); err == nil && !info.IsDir() {
			fmt.Fprintf(&b, "%s:%d:%d|", filepath.Base(fp), info.Size(), info.ModTime().UnixNano())
		}
	}
	return b.String()
}

func loadInterpretationSidecar(indDir string) (map[string]map[string]any, string, bool) {
	scPath := filepath.Join(indDir, "microscope_interpretations.jsonl")
	info, err := os.Stat(scPath)
	if err != nil || info.IsDir() {
		return nil, "", false
	}
	sig := fmt.Sprintf("%d:%d", info.Size(), info.ModTime().UnixNano())
	fh, err := os.Open(scPath)
	if err != nil {
		return nil, sig, false
	}
	defer func() { _ = fh.Close() }()

	out := make(map[string]map[string]any)
	br := bufio.NewReaderSize(io.LimitReader(fh, microscopeMaxSidecarBytes), 64*1024)
	for {
		line, err := br.ReadBytes('\n')
		trimmed := bytes.TrimSpace(line)
		if len(trimmed) > 0 && len(trimmed) <= microscopeMaxLineBytes {
			var obj map[string]any
			if jerr := json.Unmarshal(trimmed, &obj); jerr == nil {
				if sid, ok := obj["sample_id"].(string); ok && sid != "" {
					out[sid] = obj
				}
			}
		}
		if err != nil {
			break
		}
	}
	return out, sig, true
}

func stripVectorsFromSample(raw map[string]any) map[string]any {
	if raw == nil {
		return nil
	}
	cp := make(map[string]any, len(raw))
	for k, v := range raw {
		switch k {
		case "primary_z":
			if v != nil {
				cp[k] = nil
				cp["primary_z_omitted"] = true
			} else {
				cp[k] = nil
			}
		case "history":
			if arr, ok := v.([]any); ok {
				out := make([]any, 0, len(arr))
				for _, elem := range arr {
					if m, ok := elem.(map[string]any); ok {
						mc := make(map[string]any, len(m))
						for mk, mv := range m {
							if mk == "z_256" {
								mc["has_vec"] = (mv != nil)
								continue
							}
							mc[mk] = mv
						}
						out = append(out, mc)
					} else {
						out = append(out, elem)
					}
				}
				cp[k] = out
			} else {
				cp[k] = v
			}
		case "alternatives":
			if arr, ok := v.([]any); ok {
				out := make([]any, 0, len(arr))
				for _, elem := range arr {
					if m, ok := elem.(map[string]any); ok {
						mc := make(map[string]any, len(m))
						for mk, mv := range m {
							if mk == "z_256" {
								mc["has_vec"] = (mv != nil)
								continue
							}
							mc[mk] = mv
						}
						out = append(out, mc)
					} else {
						out = append(out, elem)
					}
				}
				cp[k] = out
			} else {
				cp[k] = v
			}
		default:
			cp[k] = v
		}
	}
	return cp
}

func idStringFromAny(v any) string {
	switch t := v.(type) {
	case string:
		return t
	default:
		if n, ok := asInt64(v); ok {
			return strconv.FormatInt(n, 10)
		}
	}
	return ""
}

func parseMicroscopeRunCached(indDir, runID, host string, maxBytes int64, deadline time.Time) ([]MicroscopeSample, MicroscopeCoverage, map[string]map[string]any) {
	files := enumerateMicroscopeFiles(indDir)
	sig := filesSignature(files)

	scPath := filepath.Join(indDir, "microscope_interpretations.jsonl")
	var scSig string
	if info, err := os.Stat(scPath); err == nil && !info.IsDir() {
		scSig = fmt.Sprintf("%d:%d", info.Size(), info.ModTime().UnixNano())
	}

	microscopeCacheMu.Lock()
	if ce, ok := microscopeCache[indDir]; ok && ce.sig == sig {
		if ce.scSig != scSig {
			microscopeCacheMu.Unlock()
			sc, newSig, loaded := loadInterpretationSidecar(indDir)
			microscopeCacheMu.Lock()
			ce.sidecar = sc
			ce.scSig = newSig
			ce.scLoad = loaded
		}
		diag := ce.diag
		diag.CacheHit = true
		diag.SidecarLoaded = ce.scLoad
		diag.SidecarCount = len(ce.sidecar)
		samples := ce.samples
		sidecar := ce.sidecar
		microscopeCacheMu.Unlock()
		return samples, diag, sidecar
	}
	microscopeCacheMu.Unlock()

	diag := MicroscopeCoverage{
		GlobalByteCap: microscopeMaxGlobalBytes,
	}
	var out []MicroscopeSample
	var bytesRead int64
	seenSampleIDs := make(map[string]bool)

	for _, fp := range files {
		if bytesRead >= maxBytes || time.Now().After(deadline) {
			diag.TruncatedByBudget = true
			break
		}
		fh, err := os.Open(fp)
		if err != nil {
			continue
		}
		diag.FilesRead++
		rem := maxBytes - bytesRead
		if rem > microscopeMaxFileBytes {
			rem = microscopeMaxFileBytes
		}
		br := bufio.NewReaderSize(io.LimitReader(fh, rem), 32*1024)
		for {
			if time.Now().After(deadline) {
				diag.TruncatedByBudget = true
				break
			}
			rawLine, readErr := br.ReadSlice('\n')
			if readErr == bufio.ErrBufferFull {
				// Oversize line: drain until newline or EOF and record diagnostic.
				diag.OversizeLines++
				bytesRead += int64(len(rawLine))
				for readErr == bufio.ErrBufferFull {
					var chunk []byte
					chunk, readErr = br.ReadSlice('\n')
					bytesRead += int64(len(chunk))
				}
				if readErr == io.EOF {
					break
				}
				continue
			}
			bytesRead += int64(len(rawLine))
			if len(rawLine) > microscopeMaxLineBytes {
				diag.OversizeLines++
				if readErr != nil {
					break
				}
				continue
			}
			trimmed := bytes.TrimSpace(rawLine)
			if len(trimmed) > 0 {
				var obj map[string]any
				if err := json.Unmarshal(trimmed, &obj); err != nil {
					if readErr == io.EOF && (len(rawLine) == 0 || rawLine[len(rawLine)-1] != '\n') {
						diag.PartialTrailingLines++
					} else {
						diag.CorruptLines++
					}
				} else {
					s := MicroscopeSample{
						RunID: runID,
						Host:  host,
						Raw:   obj,
					}
					if sid, ok := obj["sample_id"].(string); ok && sid != "" {
						s.SampleID = sid
						if seenSampleIDs[sid] {
							diag.DuplicateSampleIDs++
							if readErr != nil {
								break
							}
							continue
						}
						seenSampleIDs[sid] = true
					}
					if wu, ok := obj["wall_utc"].(string); ok && wu != "" {
						s.WallUTC = wu
						if t, err := parseUTC(wu); err == nil {
							s.WallEpochMs = t.UnixMilli()
						}
					}
					if s.WallEpochMs == 0 {
						if ms, ok := asInt64(obj["wall_epoch_ms"]); ok {
							s.WallEpochMs = ms
						}
					}
					if lm, ok := asInt64(obj["lifetime_ms"]); ok {
						s.LifetimeMs = &lm
					}
					s.TrajID = idStringFromAny(obj["traj_id"])
					s.ActID = idStringFromAny(obj["act_id"])
					if role, ok := obj["role"].(string); ok {
						s.Role = role
					}
					if hid, ok := obj["host_id"].(string); ok && hid != "" {
						s.Host = hid
					}
					out = append(out, s)
				}
			}
			if readErr != nil {
				break
			}
		}
		_ = fh.Close()
	}
	diag.BytesRead = bytesRead

	sc, newScSig, scLoaded := loadInterpretationSidecar(indDir)
	diag.SidecarLoaded = scLoaded
	diag.SidecarCount = len(sc)

	microscopeCacheMu.Lock()
	if _, exists := microscopeCache[indDir]; !exists {
		if len(microscopeOrder) >= microscopeCacheMaxEntries {
			evict := microscopeOrder[0]
			microscopeOrder = microscopeOrder[1:]
			delete(microscopeCache, evict)
		}
		microscopeOrder = append(microscopeOrder, indDir)
	}
	microscopeCache[indDir] = &microscopeCacheEntry{
		sig:     sig,
		samples: out,
		diag:    diag,
		sidecar: sc,
		scSig:   newScSig,
		scLoad:  scLoaded,
	}
	microscopeCacheMu.Unlock()

	return out, diag, sc
}

func readMicroscopeFiles(indDir, runID, host string, f MicroscopeFilter) []MicroscopeSample {
	all, _, sc := parseMicroscopeRunCached(indDir, runID, host, microscopeMaxGlobalBytes, time.Now().Add(microscopeScanDeadline))
	return filterMicroscopeSamples(all, sc, f)
}

func filterMicroscopeSamples(all []MicroscopeSample, sidecar map[string]map[string]any, f MicroscopeFilter) []MicroscopeSample {
	out := make([]MicroscopeSample, 0, len(all))
	for _, s := range all {
		if f.Host != "" && s.Host != f.Host {
			continue
		}
		if f.TrajID != "" && s.TrajID != f.TrajID {
			continue
		}
		if f.ActID != "" && s.ActID != f.ActID {
			continue
		}
		if f.FromMs != nil && (s.WallEpochMs <= 0 || s.WallEpochMs < *f.FromMs) {
			continue
		}
		if f.ToMs != nil && (s.WallEpochMs <= 0 || s.WallEpochMs > *f.ToMs) {
			continue
		}
		if f.LifetimeFromMs != nil && (s.LifetimeMs == nil || *s.LifetimeMs < *f.LifetimeFromMs) {
			continue
		}
		if f.LifetimeToMs != nil && (s.LifetimeMs == nil || *s.LifetimeMs > *f.LifetimeToMs) {
			continue
		}
		item := s
		if !f.IncludeVectors {
			item.Raw = stripVectorsFromSample(s.Raw)
		}
		if sidecar != nil && item.SampleID != "" {
			if interp, ok := sidecar[item.SampleID]; ok {
				item.Interpretation = interp
				if st, ok := interp["status"].(string); ok && st != "" {
					item.InterpretationStatus = st
				} else {
					item.InterpretationStatus = "interpreted"
				}
			} else {
				item.InterpretationStatus = "not_interpreted"
			}
		} else {
			item.InterpretationStatus = "not_interpreted"
		}
		out = append(out, item)
	}
	return out
}

func updateCoverageBounds(cov *MicroscopeCoverage, s MicroscopeSample) {
	if s.WallEpochMs > 0 {
		if cov.OldestWallEpochMs == nil || s.WallEpochMs < *cov.OldestWallEpochMs {
			v := s.WallEpochMs
			cov.OldestWallEpochMs = &v
		}
		if cov.NewestWallEpochMs == nil || s.WallEpochMs > *cov.NewestWallEpochMs {
			v := s.WallEpochMs
			cov.NewestWallEpochMs = &v
		}
	}
	if s.LifetimeMs != nil {
		lv := *s.LifetimeMs
		if cov.OldestLifetimeMs == nil || lv < *cov.OldestLifetimeMs {
			v := lv
			cov.OldestLifetimeMs = &v
		}
		if cov.NewestLifetimeMs == nil || lv > *cov.NewestLifetimeMs {
			v := lv
			cov.NewestLifetimeMs = &v
		}
	}
}

func (s *V4Sampler) QueryMicroscope(ctx context.Context, f MicroscopeFilter) ([]MicroscopeSample, []map[string]string) {
	samples, peerNotes, _ := s.QueryMicroscopeWithCoverage(ctx, f)
	return samples, peerNotes
}

func (s *V4Sampler) QueryMicroscopeWithCoverage(ctx context.Context, f MicroscopeFilter) ([]MicroscopeSample, []map[string]string, MicroscopeCoverage) {
	var samples []MicroscopeSample
	var peerNotes []map[string]string
	cov := MicroscopeCoverage{
		GlobalByteCap: microscopeMaxGlobalBytes,
	}
	deadline := time.Now().Add(microscopeScanDeadline)
	var globalBytesRemaining int64 = microscopeMaxGlobalBytes
	seenKeys := make(map[string]bool)

	ids, err := discoverIndividualIDs(s.root)
	if err == nil {
		for _, id := range ids {
			if f.RunID != "" && id != f.RunID {
				continue
			}
			if globalBytesRemaining <= 0 || time.Now().After(deadline) {
				cov.TruncatedByBudget = true
				break
			}
			indDir := filepath.Join(s.root, id)
			host := s.hostID
			if meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json")); err == nil && meta.Host != "" {
				host = meta.Host
			}
			all, diag, sc := parseMicroscopeRunCached(indDir, id, host, globalBytesRemaining, deadline)
			cov.FilesRead += diag.FilesRead
			cov.BytesRead += diag.BytesRead
			cov.PartialTrailingLines += diag.PartialTrailingLines
			cov.CorruptLines += diag.CorruptLines
			cov.OversizeLines += diag.OversizeLines
			cov.DuplicateSampleIDs += diag.DuplicateSampleIDs
			cov.TruncatedByBudget = cov.TruncatedByBudget || diag.TruncatedByBudget
			cov.SidecarLoaded = cov.SidecarLoaded || diag.SidecarLoaded
			cov.SidecarCount += diag.SidecarCount
			if !diag.CacheHit {
				globalBytesRemaining -= diag.BytesRead
			}
			filtered := filterMicroscopeSamples(all, sc, f)
			for _, item := range filtered {
				if item.SampleID != "" {
					key := item.Host + "|" + item.RunID + "|" + item.SampleID
					if seenKeys[key] {
						cov.DuplicateSampleIDs++
						continue
					}
					seenKeys[key] = true
				}
				updateCoverageBounds(&cov, item)
				samples = append(samples, item)
			}
		}
	}

	// Best-effort peer federation with cycle prevention (local_only=1) and forwarded filters.
	if !f.LocalOnly && len(s.peers) > 0 && (f.Host == "" || f.Host != s.hostID) {
		for _, p := range s.peers {
			if p.Name == s.hostID {
				continue
			}
			if f.Host != "" && p.Name != f.Host {
				continue
			}
			q := url.Values{}
			q.Set("local_only", "1")
			q.Set("host", p.Name)
			if f.RunID != "" {
				q.Set("run_id", f.RunID)
			}
			if f.TrajID != "" {
				q.Set("traj_id", f.TrajID)
			}
			if f.ActID != "" {
				q.Set("act_id", f.ActID)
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
			if f.IncludeVectors {
				q.Set("include_vectors", "1")
			}
			q.Set("limit", strconv.Itoa(f.Limit))

			pCtx, cancel := context.WithTimeout(ctx, microscopePeerTimeout)
			var resp struct {
				Samples []MicroscopeSample `json:"samples"`
			}
			err := s.fetchPeerJSON(pCtx, strings.TrimRight(p.URL, "/")+"/api/v1/microscope?"+q.Encode(), &resp)
			cancel()
			if err != nil {
				peerNotes = append(peerNotes, map[string]string{"peer": p.Name, "status": "unavailable", "reason": err.Error()})
				continue
			}
			for _, item := range resp.Samples {
				if item.Host == "" {
					item.Host = p.Name
				}
				if !f.IncludeVectors {
					item.Raw = stripVectorsFromSample(item.Raw)
				}
				if item.SampleID != "" {
					key := item.Host + "|" + item.RunID + "|" + item.SampleID
					if seenKeys[key] {
						cov.DuplicateSampleIDs++
						continue
					}
					seenKeys[key] = true
				}
				updateCoverageBounds(&cov, item)
				samples = append(samples, item)
			}
		}
	}

	sort.Slice(samples, func(i, j int) bool {
		if samples[i].WallEpochMs != samples[j].WallEpochMs {
			return samples[i].WallEpochMs > samples[j].WallEpochMs
		}
		li, lj := int64(-1), int64(-1)
		if samples[i].LifetimeMs != nil {
			li = *samples[i].LifetimeMs
		}
		if samples[j].LifetimeMs != nil {
			lj = *samples[j].LifetimeMs
		}
		if li != lj {
			return li > lj
		}
		return samples[i].SampleID > samples[j].SampleID
	})
	if len(samples) > f.Limit {
		samples = samples[:f.Limit]
	}
	return samples, peerNotes, cov
}

func (s *V4Sampler) HandleMicroscope(w http.ResponseWriter, r *http.Request) {
	f, err := parseMicroscopeFilter(r.URL.Query())
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_query", err.Error(), nil)
		return
	}
	samples, peerNotes, cov := s.QueryMicroscopeWithCoverage(r.Context(), f)
	resp := map[string]any{
		"wall_utc": time.Now().UTC().Format(time.RFC3339Nano),
		"count":    len(samples),
		"samples":  samples,
		"coverage": cov,
	}
	if len(peerNotes) > 0 {
		resp["peers"] = peerNotes
	}
	writeAPIJSON(w, http.StatusOK, resp)
}
