package main

import (
	"bufio"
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
	microscopeMaxFileBytes = 8 * 1024 * 1024
	microscopeDefaultLimit = 100
	microscopeMaxLimit     = 500
)

type MicroscopeFilter struct {
	Host   string
	RunID  string
	TrajID string
	FromMs *int64
	ToMs   *int64
	Limit  int
}

type MicroscopeSample struct {
	RunID       string         `json:"run_id"`
	Host        string         `json:"host"`
	WallUTC     string         `json:"wall_utc,omitempty"`
	WallEpochMs int64          `json:"wall_epoch_ms,omitempty"`
	LifetimeMs  *int64         `json:"lifetime_ms,omitempty"`
	TrajID      string         `json:"traj_id,omitempty"`
	Raw         map[string]any `json:"sample"`
}

func parseMicroscopeFilter(q url.Values) (MicroscopeFilter, error) {
	f := MicroscopeFilter{
		Host:   strings.TrimSpace(q.Get("host")),
		RunID:  strings.TrimSpace(q.Get("run_id")),
		TrajID: strings.TrimSpace(q.Get("traj_id")),
		Limit:  microscopeDefaultLimit,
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

func readMicroscopeFiles(indDir, runID, host string, f MicroscopeFilter) []MicroscopeSample {
	var files []string
	primary := filepath.Join(indDir, "microscope_samples.jsonl")
	if info, err := os.Stat(primary); err == nil && !info.IsDir() {
		files = append(files, primary)
	}
	if matches, err := filepath.Glob(filepath.Join(indDir, "microscope_*.jsonl")); err == nil {
		sort.Strings(matches)
		for _, m := range matches {
			if m != primary {
				files = append(files, m)
			}
		}
	}
	var out []MicroscopeSample
	var bytesRead int64
	for _, fp := range files {
		if bytesRead >= microscopeMaxFileBytes {
			break
		}
		fh, err := os.Open(fp)
		if err != nil {
			continue
		}
		rem := microscopeMaxFileBytes - bytesRead
		sc := bufio.NewScanner(io.LimitReader(fh, rem))
		sc.Buffer(make([]byte, 0, 16*1024), 512*1024)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			bytesRead += int64(len(line)) + 1
			if line == "" {
				continue
			}
			var obj map[string]any
			if err := json.Unmarshal([]byte(line), &obj); err != nil {
				continue
			}
			s := MicroscopeSample{
				RunID: runID,
				Host:  host,
				Raw:   obj,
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
			if tid, ok := obj["traj_id"].(string); ok {
				s.TrajID = tid
			} else if tidN, ok := asInt64(obj["traj_id"]); ok {
				s.TrajID = strconv.FormatInt(tidN, 10)
			}
			if hid, ok := obj["host_id"].(string); ok && hid != "" {
				s.Host = hid
			}
			if f.Host != "" && s.Host != f.Host {
				continue
			}
			if f.TrajID != "" && s.TrajID != f.TrajID {
				continue
			}
			if f.FromMs != nil && s.WallEpochMs > 0 && s.WallEpochMs < *f.FromMs {
				continue
			}
			if f.ToMs != nil && s.WallEpochMs > 0 && s.WallEpochMs > *f.ToMs {
				continue
			}
			out = append(out, s)
		}
		_ = fh.Close()
	}
	return out
}

func (s *V4Sampler) QueryMicroscope(ctx context.Context, f MicroscopeFilter) ([]MicroscopeSample, []map[string]string) {
	var samples []MicroscopeSample
	var peerNotes []map[string]string

	ids, err := discoverIndividualIDs(s.root)
	if err == nil {
		for _, id := range ids {
			if f.RunID != "" && id != f.RunID {
				continue
			}
			indDir := filepath.Join(s.root, id)
			host := s.hostID
			if meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json")); err == nil && meta.Host != "" {
				host = meta.Host
			}
			samples = append(samples, readMicroscopeFiles(indDir, id, host, f)...)
		}
	}

	// Best-effort peer federation with short timeout; report unavailable if unsupported.
	if len(s.peers) > 0 && (f.Host == "" || f.Host != s.hostID) {
		q := url.Values{}
		if f.Host != "" {
			q.Set("host", f.Host)
		}
		if f.RunID != "" {
			q.Set("run_id", f.RunID)
		}
		if f.TrajID != "" {
			q.Set("traj_id", f.TrajID)
		}
		q.Set("limit", strconv.Itoa(f.Limit))
		for _, p := range s.peers {
			if f.Host != "" && p.Name != f.Host {
				continue
			}
			pCtx, cancel := context.WithTimeout(ctx, 1200*time.Millisecond)
			var resp struct {
				Samples []MicroscopeSample `json:"samples"`
			}
			err := s.fetchPeerJSON(pCtx, strings.TrimRight(p.URL, "/")+"/api/v1/microscope?"+q.Encode(), &resp)
			cancel()
			if err != nil {
				peerNotes = append(peerNotes, map[string]string{"peer": p.Name, "status": "unavailable", "reason": err.Error()})
				continue
			}
			samples = append(samples, resp.Samples...)
		}
	}

	sort.Slice(samples, func(i, j int) bool {
		return samples[i].WallEpochMs > samples[j].WallEpochMs
	})
	if len(samples) > f.Limit {
		samples = samples[:f.Limit]
	}
	return samples, peerNotes
}

func (s *V4Sampler) HandleMicroscope(w http.ResponseWriter, r *http.Request) {
	f, err := parseMicroscopeFilter(r.URL.Query())
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_query", err.Error(), nil)
		return
	}
	samples, peerNotes := s.QueryMicroscope(r.Context(), f)
	resp := map[string]any{
		"wall_utc": time.Now().UTC().Format(time.RFC3339Nano),
		"count":    len(samples),
		"samples":  samples,
	}
	if len(peerNotes) > 0 {
		resp["peers"] = peerNotes
	}
	writeAPIJSON(w, http.StatusOK, resp)
}
