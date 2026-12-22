package main

import (
	"bufio"
	"compress/gzip"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultHistoryLimit = 200
	maxHistoryLimit     = 1000
	estSampleBytes      = 224
)

type MetricSample struct {
	WallUTC       string   `json:"wall_utc"`
	WallEpochMs   int64    `json:"wall_epoch_ms"`
	LifetimeMs    *int64   `json:"lifetime_ms"`
	Scope         string   `json:"scope"`
	Host          string   `json:"host"`
	Device        string   `json:"device,omitempty"`
	RunID         string   `json:"run_id,omitempty"`
	Metric        string   `json:"metric"`
	Value         *float64 `json:"value"`
	TextValue     string   `json:"text_value,omitempty"`
	Unit          string   `json:"unit,omitempty"`
	Kind          string   `json:"kind,omitempty"`
	MissingReason string   `json:"missing_reason,omitempty"`
	Source        string   `json:"source,omitempty"`
	SampleAgeMs   int64    `json:"sample_age_ms,omitempty"`
	Stale         bool     `json:"stale"`
}

type BucketedSample struct {
	BucketStartMs int64    `json:"bucket_start_ms"`
	BucketEndMs   int64    `json:"bucket_end_ms"`
	Scope         string   `json:"scope"`
	Host          string   `json:"host"`
	Device        string   `json:"device,omitempty"`
	RunID         string   `json:"run_id,omitempty"`
	Metric        string   `json:"metric"`
	Unit          string   `json:"unit,omitempty"`
	Min           *float64 `json:"min"`
	Max           *float64 `json:"max"`
	Mean          *float64 `json:"mean"`
	Count         int      `json:"count"`
	NullCount     int      `json:"null_count"`
}

type seriesKey struct {
	Host   string
	Device string
	RunID  string
	Metric string
}

type StoreConfig struct {
	Dir                string
	Retention          time.Duration
	MaxRingSamples     int
	MaxRingBytes       int64
	ChunkRotateSamples int
	MaxDiskBytes       int64
	GapThreshold       time.Duration
}

type chunkMeta struct {
	Filename    string `json:"filename"`
	Path        string `json:"-"`
	MinEpochMs  int64  `json:"min_epoch_ms"`
	MaxEpochMs  int64  `json:"max_epoch_ms"`
	SampleCount int    `json:"sample_count"`
	Bytes       int64  `json:"bytes"`
}

type StoreStats struct {
	Dir               string `json:"dir"`
	RetentionHours    float64 `json:"retention_hours"`
	RingSamples       int    `json:"ring_samples"`
	RingBytesEstimate int64  `json:"ring_bytes_estimate"`
	MaxRingBytes      int64  `json:"max_ring_bytes"`
	MaxRingSamples    int    `json:"max_ring_samples"`
	RingOldestMs      *int64 `json:"ring_oldest_epoch_ms"`
	RingNewestMs      *int64 `json:"ring_newest_epoch_ms"`
	DiskChunkCount    int    `json:"disk_chunk_count"`
	DiskBytes         int64  `json:"disk_bytes"`
	MaxDiskBytes      int64  `json:"max_disk_bytes"`
	TotalIngested     uint64 `json:"total_ingested"`
	RingEvicted       uint64 `json:"ring_evicted"`
	DroppedSamples    uint64 `json:"dropped_samples"`
	ChunksWritten     uint64 `json:"chunks_written"`
	ChunksPruned      uint64 `json:"chunks_pruned"`
	GapsDetected      uint64 `json:"gaps_detected"`
	FlushErrors       uint64 `json:"flush_errors"`
	PendingFlush      int    `json:"pending_flush"`
}

type HistoryFilter struct {
	Host      string
	Device    string
	RunID     string
	Metrics   map[string]bool
	FromMs    *int64
	ToMs      *int64
	BucketSec int
	Limit     int
	Cursor    string
}

type HistoryRetentionInfo struct {
	OldestEpochMs  *int64 `json:"oldest_epoch_ms"`
	NewestEpochMs  *int64 `json:"newest_epoch_ms"`
	RingSamples    int    `json:"ring_samples"`
	DiskChunks     int    `json:"disk_chunks"`
	DiskRead       bool   `json:"disk_read"`
	RingEvicted    uint64 `json:"ring_evicted"`
	DroppedSamples uint64 `json:"dropped_samples"`
	GapsDetected   uint64 `json:"gaps_detected"`
}

type HistoryResult struct {
	Samples    []MetricSample       `json:"samples,omitempty"`
	Buckets    []BucketedSample     `json:"buckets,omitempty"`
	Downsampled bool                `json:"downsampled"`
	TotalMatch int                  `json:"total_matched"`
	Returned   int                  `json:"returned"`
	NextCursor string               `json:"next_cursor,omitempty"`
	HasMore    bool                 `json:"has_more"`
	Retention  HistoryRetentionInfo `json:"retention"`
}

type TelemetryStore struct {
	cfg StoreConfig

	mu            sync.RWMutex
	ring          []MetricSample
	latest        map[seriesKey]MetricSample
	pendingFlush  []MetricSample
	chunks        []chunkMeta
	chunkSeq      uint64
	lastIngestMs  int64
	totalIngested uint64
	ringEvicted   uint64
	dropped       uint64
	chunksWritten uint64
	chunksPruned  uint64
	gapsDetected  uint64
	flushErrors   uint64
}

func sanitizeSample(s MetricSample) MetricSample {
	if s.Value != nil {
		if math.IsNaN(*s.Value) || math.IsInf(*s.Value, 0) {
			s.Value = nil
			if s.MissingReason == "" {
				s.MissingReason = "non_finite"
			}
		}
	}
	if s.WallEpochMs == 0 && s.WallUTC != "" {
		if t, err := parseUTC(s.WallUTC); err == nil {
			s.WallEpochMs = t.UnixMilli()
		}
	}
	if s.WallUTC == "" && s.WallEpochMs > 0 {
		s.WallUTC = time.UnixMilli(s.WallEpochMs).UTC().Format(time.RFC3339Nano)
	}
	return s
}

func NewTelemetryStore(cfg StoreConfig) (*TelemetryStore, error) {
	if cfg.Retention <= 0 {
		cfg.Retention = 6 * time.Hour
	}
	if cfg.MaxRingBytes <= 0 {
		cfg.MaxRingBytes = 64 * 1024 * 1024
	}
	if cfg.MaxRingSamples <= 0 {
		cfg.MaxRingSamples = int(cfg.MaxRingBytes / estSampleBytes)
		if cfg.MaxRingSamples < 1000 {
			cfg.MaxRingSamples = 1000
		}
	}
	if cfg.ChunkRotateSamples <= 0 {
		cfg.ChunkRotateSamples = 2000
	}
	if cfg.MaxDiskBytes <= 0 {
		cfg.MaxDiskBytes = 128 * 1024 * 1024
	}
	if cfg.GapThreshold <= 0 {
		cfg.GapThreshold = 30 * time.Second
	}
	if cfg.Dir != "" {
		if err := os.MkdirAll(cfg.Dir, 0o755); err != nil {
			return nil, fmt.Errorf("create telemetry store dir: %w", err)
		}
	}
	ts := &TelemetryStore{
		cfg:    cfg,
		ring:   make([]MetricSample, 0, 1024),
		latest: make(map[seriesKey]MetricSample, 256),
	}
	if cfg.Dir != "" {
		ts.scanExistingChunks()
		ts.warmLatestFromRecentChunks()
	}
	return ts, nil
}

func (ts *TelemetryStore) scanExistingChunks() {
	entries, err := os.ReadDir(ts.cfg.Dir)
	if err != nil {
		return
	}
	var chunks []chunkMeta
	var maxSeq uint64
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".jsonl.gz") || strings.Contains(e.Name(), ".tmp") {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		cm := chunkMeta{
			Filename: e.Name(),
			Path:     filepath.Join(ts.cfg.Dir, e.Name()),
			Bytes:    info.Size(),
		}
		// Filename convention: chunk_<minMs>_<maxMs>_<seq>.jsonl.gz
		base := strings.TrimSuffix(e.Name(), ".jsonl.gz")
		parts := strings.Split(base, "_")
		if len(parts) == 4 && parts[0] == "chunk" {
			cm.MinEpochMs, _ = strconv.ParseInt(parts[1], 10, 64)
			cm.MaxEpochMs, _ = strconv.ParseInt(parts[2], 10, 64)
			if seq, err := strconv.ParseUint(parts[3], 10, 64); err == nil && seq > maxSeq {
				maxSeq = seq
			}
		}
		chunks = append(chunks, cm)
	}
	sort.Slice(chunks, func(i, j int) bool {
		if chunks[i].MinEpochMs != chunks[j].MinEpochMs {
			return chunks[i].MinEpochMs < chunks[j].MinEpochMs
		}
		return chunks[i].Filename < chunks[j].Filename
	})
	ts.chunks = chunks
	ts.chunkSeq = maxSeq
}

func (ts *TelemetryStore) warmLatestFromRecentChunks() {
	if len(ts.chunks) == 0 {
		return
	}
	// Warm latest map from up to the last 2 chunks so restarts show recent stopped-run metrics immediately.
	start := len(ts.chunks) - 2
	if start < 0 {
		start = 0
	}
	for _, cm := range ts.chunks[start:] {
		rows, err := readGzipMetricChunk(cm.Path)
		if err != nil {
			continue
		}
		for _, s := range rows {
			k := seriesKey{Host: s.Host, Device: s.Device, RunID: s.RunID, Metric: s.Metric}
			if prev, ok := ts.latest[k]; !ok || s.WallEpochMs >= prev.WallEpochMs {
				ts.latest[k] = s
			}
		}
	}
}

func (ts *TelemetryStore) Append(samples []MetricSample) {
	if len(samples) == 0 {
		return
	}
	var toFlush []MetricSample
	ts.mu.Lock()
	for _, raw := range samples {
		s := sanitizeSample(raw)
		if s.WallEpochMs <= 0 || s.Metric == "" {
			ts.dropped++
			continue
		}
		if ts.lastIngestMs > 0 && s.WallEpochMs-ts.lastIngestMs > ts.cfg.GapThreshold.Milliseconds() {
			ts.gapsDetected++
		}
		if s.WallEpochMs > ts.lastIngestMs {
			ts.lastIngestMs = s.WallEpochMs
		}
		ts.ring = append(ts.ring, s)
		ts.pendingFlush = append(ts.pendingFlush, s)
		ts.totalIngested++

		k := seriesKey{Host: s.Host, Device: s.Device, RunID: s.RunID, Metric: s.Metric}
		if prev, ok := ts.latest[k]; !ok || s.WallEpochMs >= prev.WallEpochMs {
			ts.latest[k] = s
		}
	}
	ts.evictLocked(time.Now().UTC().UnixMilli())
	if ts.cfg.Dir != "" && len(ts.pendingFlush) >= ts.cfg.ChunkRotateSamples {
		toFlush = ts.pendingFlush
		ts.pendingFlush = nil
	}
	ts.mu.Unlock()

	if len(toFlush) > 0 {
		if err := ts.writeChunk(toFlush); err != nil {
			ts.mu.Lock()
			ts.flushErrors++
			ts.mu.Unlock()
		}
	}
}

func (ts *TelemetryStore) evictLocked(nowMs int64) {
	cutoff := nowMs - ts.cfg.Retention.Milliseconds()
	dropCount := 0
	for dropCount < len(ts.ring) && ts.ring[dropCount].WallEpochMs < cutoff {
		dropCount++
	}
	if len(ts.ring)-dropCount > ts.cfg.MaxRingSamples {
		dropCount = len(ts.ring) - ts.cfg.MaxRingSamples
	}
	if dropCount > 0 {
		remaining := len(ts.ring) - dropCount
		copy(ts.ring, ts.ring[dropCount:])
		ts.ring = ts.ring[:remaining]
		ts.ringEvicted += uint64(dropCount)
	}
}

func (ts *TelemetryStore) Flush() error {
	if ts.cfg.Dir == "" {
		return nil
	}
	ts.mu.Lock()
	if len(ts.pendingFlush) == 0 {
		ts.mu.Unlock()
		return nil
	}
	batch := ts.pendingFlush
	ts.pendingFlush = nil
	ts.mu.Unlock()

	if err := ts.writeChunk(batch); err != nil {
		ts.mu.Lock()
		ts.flushErrors++
		ts.mu.Unlock()
		return err
	}
	return nil
}

func (ts *TelemetryStore) writeChunk(batch []MetricSample) error {
	if len(batch) == 0 || ts.cfg.Dir == "" {
		return nil
	}
	minMs := batch[0].WallEpochMs
	maxMs := batch[0].WallEpochMs
	for _, s := range batch[1:] {
		if s.WallEpochMs < minMs {
			minMs = s.WallEpochMs
		}
		if s.WallEpochMs > maxMs {
			maxMs = s.WallEpochMs
		}
	}
	ts.mu.Lock()
	ts.chunkSeq++
	seq := ts.chunkSeq
	ts.mu.Unlock()

	fname := fmt.Sprintf("chunk_%d_%d_%06d.jsonl.gz", minMs, maxMs, seq)
	target := filepath.Join(ts.cfg.Dir, fname)
	tmp, err := os.CreateTemp(ts.cfg.Dir, ".chunk.tmp.*")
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

	gz := gzip.NewWriter(tmp)
	enc := json.NewEncoder(gz)
	for _, s := range batch {
		if err := enc.Encode(s); err != nil {
			_ = gz.Close()
			_ = tmp.Close()
			return err
		}
	}
	if err := gz.Close(); err != nil {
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

	var sz int64
	if info, err := os.Stat(target); err == nil {
		sz = info.Size()
	}

	ts.mu.Lock()
	ts.chunks = append(ts.chunks, chunkMeta{
		Filename:    fname,
		Path:        target,
		MinEpochMs:  minMs,
		MaxEpochMs:  maxMs,
		SampleCount: len(batch),
		Bytes:       sz,
	})
	ts.chunksWritten++
	ts.pruneDiskChunksLocked()
	ts.mu.Unlock()
	return nil
}

func (ts *TelemetryStore) pruneDiskChunksLocked() {
	var totalBytes int64
	for _, c := range ts.chunks {
		totalBytes += c.Bytes
	}
	for len(ts.chunks) > 1 && totalBytes > ts.cfg.MaxDiskBytes {
		old := ts.chunks[0]
		ts.chunks = ts.chunks[1:]
		totalBytes -= old.Bytes
		_ = os.Remove(old.Path)
		ts.chunksPruned++
	}
}

func readGzipMetricChunk(path string) ([]MetricSample, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, err
	}
	defer gz.Close()
	var out []MetricSample
	sc := bufio.NewScanner(gz)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var s MetricSample
		if err := json.Unmarshal([]byte(line), &s); err == nil {
			out = append(out, s)
		}
	}
	return out, sc.Err()
}

func matchFilter(s MetricSample, f HistoryFilter) bool {
	if f.Host != "" && s.Host != f.Host {
		return false
	}
	if f.Device != "" && s.Device != f.Device {
		return false
	}
	if f.RunID != "" && s.RunID != f.RunID {
		return false
	}
	if len(f.Metrics) > 0 && !f.Metrics[s.Metric] {
		return false
	}
	if f.FromMs != nil && s.WallEpochMs < *f.FromMs {
		return false
	}
	if f.ToMs != nil && s.WallEpochMs > *f.ToMs {
		return false
	}
	return true
}

func (ts *TelemetryStore) Latest(f HistoryFilter, staleAfter time.Duration) []MetricSample {
	nowMs := time.Now().UTC().UnixMilli()
	staleMs := staleAfter.Milliseconds()
	ts.mu.RLock()
	out := make([]MetricSample, 0, len(ts.latest))
	for _, s := range ts.latest {
		if !matchFilter(s, f) {
			continue
		}
		s.SampleAgeMs = nowMs - s.WallEpochMs
		if s.SampleAgeMs < 0 {
			s.SampleAgeMs = 0
		}
		if staleMs > 0 && s.SampleAgeMs > staleMs {
			s.Stale = true
		}
		out = append(out, s)
	}
	ts.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		if out[i].Scope != out[j].Scope {
			return out[i].Scope < out[j].Scope
		}
		if out[i].Host != out[j].Host {
			return out[i].Host < out[j].Host
		}
		if out[i].RunID != out[j].RunID {
			return out[i].RunID < out[j].RunID
		}
		if out[i].Device != out[j].Device {
			return out[i].Device < out[j].Device
		}
		return out[i].Metric < out[j].Metric
	})
	return out
}

func encodeCursor(offset int) string {
	return base64.RawURLEncoding.EncodeToString([]byte(strconv.Itoa(offset)))
}

func decodeCursor(cur string) (int, error) {
	if cur == "" {
		return 0, nil
	}
	b, err := base64.RawURLEncoding.DecodeString(cur)
	if err != nil {
		return 0, fmt.Errorf("invalid cursor encoding")
	}
	off, err := strconv.Atoi(string(b))
	if err != nil || off < 0 {
		return 0, fmt.Errorf("invalid cursor offset")
	}
	return off, nil
}

func (ts *TelemetryStore) Query(f HistoryFilter) (HistoryResult, error) {
	limit := f.Limit
	if limit <= 0 {
		limit = defaultHistoryLimit
	}
	if limit > maxHistoryLimit {
		limit = maxHistoryLimit
	}
	offset, err := decodeCursor(f.Cursor)
	if err != nil {
		return HistoryResult{}, err
	}

	var matched []MetricSample
	var ringOldest *int64
	var chunksCopy []chunkMeta
	var retInfo HistoryRetentionInfo

	ts.mu.RLock()
	retInfo.RingSamples = len(ts.ring)
	retInfo.DiskChunks = len(ts.chunks)
	retInfo.RingEvicted = ts.ringEvicted
	retInfo.DroppedSamples = ts.dropped
	retInfo.GapsDetected = ts.gapsDetected
	if len(ts.ring) > 0 {
		o := ts.ring[0].WallEpochMs
		n := ts.ring[len(ts.ring)-1].WallEpochMs
		ringOldest = &o
		retInfo.OldestEpochMs = &o
		retInfo.NewestEpochMs = &n
	}
	needDisk := false
	if len(ts.chunks) > 0 {
		if len(ts.ring) == 0 || f.FromMs == nil || (ringOldest != nil && *f.FromMs < *ringOldest) {
			needDisk = true
		}
	}
	if needDisk {
		chunksCopy = make([]chunkMeta, len(ts.chunks))
		copy(chunksCopy, ts.chunks)
		if chunksCopy[0].MinEpochMs > 0 {
			co := chunksCopy[0].MinEpochMs
			if retInfo.OldestEpochMs == nil || co < *retInfo.OldestEpochMs {
				retInfo.OldestEpochMs = &co
			}
		}
		if cn := chunksCopy[len(chunksCopy)-1].MaxEpochMs; cn > 0 {
			if retInfo.NewestEpochMs == nil || cn > *retInfo.NewestEpochMs {
				retInfo.NewestEpochMs = &cn
			}
		}
	}
	for _, s := range ts.ring {
		if matchFilter(s, f) {
			matched = append(matched, s)
		}
	}
	ts.mu.RUnlock()

	if needDisk {
		retInfo.DiskRead = true
		seen := make(map[string]bool, len(matched))
		for _, s := range matched {
			seen[fmt.Sprintf("%d|%s|%s|%s|%s", s.WallEpochMs, s.Host, s.Device, s.RunID, s.Metric)] = true
		}
		var diskRows []MetricSample
		for _, cm := range chunksCopy {
			if f.FromMs != nil && cm.MaxEpochMs > 0 && cm.MaxEpochMs < *f.FromMs {
				continue
			}
			if f.ToMs != nil && cm.MinEpochMs > 0 && cm.MinEpochMs > *f.ToMs {
				continue
			}
			rows, err := readGzipMetricChunk(cm.Path)
			if err != nil {
				continue
			}
			for _, s := range rows {
				if !matchFilter(s, f) {
					continue
				}
				dk := fmt.Sprintf("%d|%s|%s|%s|%s", s.WallEpochMs, s.Host, s.Device, s.RunID, s.Metric)
				if !seen[dk] {
					seen[dk] = true
					diskRows = append(diskRows, s)
				}
			}
		}
		if len(diskRows) > 0 {
			matched = append(diskRows, matched...)
		}
	}

	sort.Slice(matched, func(i, j int) bool {
		if matched[i].WallEpochMs != matched[j].WallEpochMs {
			return matched[i].WallEpochMs < matched[j].WallEpochMs
		}
		if matched[i].Host != matched[j].Host {
			return matched[i].Host < matched[j].Host
		}
		if matched[i].RunID != matched[j].RunID {
			return matched[i].RunID < matched[j].RunID
		}
		return matched[i].Metric < matched[j].Metric
	})

	if f.BucketSec > 0 {
		buckets := downsampleSamples(matched, int64(f.BucketSec)*1000)
		total := len(buckets)
		if offset > total {
			offset = total
		}
		end := offset + limit
		hasMore := false
		if end > total {
			end = total
		} else if end < total {
			hasMore = true
		}
		page := buckets[offset:end]
		res := HistoryResult{
			Buckets:     page,
			Downsampled: true,
			TotalMatch:  total,
			Returned:    len(page),
			HasMore:     hasMore,
			Retention:   retInfo,
		}
		if hasMore {
			res.NextCursor = encodeCursor(end)
		}
		return res, nil
	}

	total := len(matched)
	if offset > total {
		offset = total
	}
	end := offset + limit
	hasMore := false
	if end > total {
		end = total
	} else if end < total {
		hasMore = true
	}
	page := matched[offset:end]
	res := HistoryResult{
		Samples:     page,
		Downsampled: false,
		TotalMatch:  total,
		Returned:    len(page),
		HasMore:     hasMore,
		Retention:   retInfo,
	}
	if hasMore {
		res.NextCursor = encodeCursor(end)
	}
	return res, nil
}

func downsampleSamples(samples []MetricSample, bucketMs int64) []BucketedSample {
	type bKey struct {
		Start  int64
		Host   string
		Device string
		RunID  string
		Metric string
	}
	type acc struct {
		b      BucketedSample
		sum    float64
		minVal float64
		maxVal float64
	}
	m := make(map[bKey]*acc)
	for _, s := range samples {
		start := (s.WallEpochMs / bucketMs) * bucketMs
		k := bKey{Start: start, Host: s.Host, Device: s.Device, RunID: s.RunID, Metric: s.Metric}
		a, ok := m[k]
		if !ok {
			a = &acc{
				b: BucketedSample{
					BucketStartMs: start,
					BucketEndMs:   start + bucketMs,
					Scope:         s.Scope,
					Host:          s.Host,
					Device:        s.Device,
					RunID:         s.RunID,
					Metric:        s.Metric,
					Unit:          s.Unit,
				},
				minVal: math.Inf(1),
				maxVal: math.Inf(-1),
			}
			m[k] = a
		}
		if s.Value == nil || math.IsNaN(*s.Value) || math.IsInf(*s.Value, 0) {
			a.b.NullCount++
			continue
		}
		v := *s.Value
		a.b.Count++
		a.sum += v
		if v < a.minVal {
			a.minVal = v
		}
		if v > a.maxVal {
			a.maxVal = v
		}
	}
	out := make([]BucketedSample, 0, len(m))
	for _, a := range m {
		if a.b.Count > 0 {
			a.b.Min = finitePtr(a.minVal)
			a.b.Max = finitePtr(a.maxVal)
			a.b.Mean = finitePtr(a.sum / float64(a.b.Count))
		}
		out = append(out, a.b)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].BucketStartMs != out[j].BucketStartMs {
			return out[i].BucketStartMs < out[j].BucketStartMs
		}
		if out[i].Host != out[j].Host {
			return out[i].Host < out[j].Host
		}
		if out[i].RunID != out[j].RunID {
			return out[i].RunID < out[j].RunID
		}
		return out[i].Metric < out[j].Metric
	})
	return out
}

func (ts *TelemetryStore) Stats() StoreStats {
	ts.mu.RLock()
	defer ts.mu.RUnlock()
	st := StoreStats{
		Dir:               ts.cfg.Dir,
		RetentionHours:    ts.cfg.Retention.Hours(),
		RingSamples:       len(ts.ring),
		RingBytesEstimate: int64(len(ts.ring)) * estSampleBytes,
		MaxRingBytes:      ts.cfg.MaxRingBytes,
		MaxRingSamples:    ts.cfg.MaxRingSamples,
		DiskChunkCount:    len(ts.chunks),
		MaxDiskBytes:      ts.cfg.MaxDiskBytes,
		TotalIngested:     ts.totalIngested,
		RingEvicted:       ts.ringEvicted,
		DroppedSamples:    ts.dropped,
		ChunksWritten:     ts.chunksWritten,
		ChunksPruned:      ts.chunksPruned,
		GapsDetected:      ts.gapsDetected,
		FlushErrors:       ts.flushErrors,
		PendingFlush:      len(ts.pendingFlush),
	}
	if len(ts.ring) > 0 {
		o := ts.ring[0].WallEpochMs
		n := ts.ring[len(ts.ring)-1].WallEpochMs
		st.RingOldestMs = &o
		st.RingNewestMs = &n
	}
	for _, c := range ts.chunks {
		st.DiskBytes += c.Bytes
	}
	return st
}
