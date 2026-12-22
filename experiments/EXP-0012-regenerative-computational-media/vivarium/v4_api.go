package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	v4APIMaxPathBytes     = 512
	v4APIMaxQueryBytes    = 2048
	v4APIMaxResponseBytes = 4 * 1024 * 1024
)

type V4APIConfig struct {
	Bind           string
	HostID         string
	SampleInterval time.Duration
	History        time.Duration
	StaleAfter     time.Duration
	MaxRingBytes   int64
	MaxDiskBytes   int64
	Peers          []PeerConfig
	Observatory    bool
	SSEMaxConns    int
	SSE            *SSEBroadcaster
}

type apiErrorBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Details any    `json:"details,omitempty"`
}

type apiErrorEnvelope struct {
	Error apiErrorBody `json:"error"`
}

func writeAPIError(w http.ResponseWriter, status int, code, message string, details any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(apiErrorEnvelope{
		Error: apiErrorBody{
			Code:    code,
			Message: message,
			Details: details,
		},
	})
}

func writeAPIJSON(w http.ResponseWriter, status int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		writeAPIError(w, http.StatusInternalServerError, "encode_error", "failed to encode JSON response", nil)
		return
	}
	if len(b) > v4APIMaxResponseBytes {
		writeAPIError(
			w,
			http.StatusRequestEntityTooLarge,
			"response_too_large",
			fmt.Sprintf("JSON response (%d bytes) exceeds limit (%d bytes); narrow filters or lower limit", len(b), v4APIMaxResponseBytes),
			map[string]int{"bytes": len(b), "max_bytes": v4APIMaxResponseBytes},
		)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_, _ = w.Write(b)
	_, _ = w.Write([]byte{'\n'})
}

func parsePeersFlag(raw string) ([]PeerConfig, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}
	var out []PeerConfig
	for _, entry := range strings.Split(raw, ",") {
		entry = strings.TrimSpace(entry)
		if entry == "" {
			continue
		}
		parts := strings.SplitN(entry, "=", 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("invalid peer entry %q; expected name=http://host:port", entry)
		}
		name := strings.TrimSpace(parts[0])
		uStr := strings.TrimSpace(parts[1])
		if name == "" || uStr == "" {
			return nil, fmt.Errorf("invalid peer entry %q; name and URL must be non-empty", entry)
		}
		u, err := url.Parse(uStr)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return nil, fmt.Errorf("invalid peer URL %q", uStr)
		}
		out = append(out, PeerConfig{Name: name, URL: strings.TrimRight(uStr, "/")})
	}
	return out, nil
}

func parseTimestampMs(raw string) (int64, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return 0, errors.New("empty timestamp")
	}
	if n, err := strconv.ParseInt(raw, 10, 64); err == nil {
		if n > 1e11 {
			return n, nil // epoch ms
		}
		return n * 1000, nil // epoch sec
	}
	t, err := parseUTC(raw)
	if err != nil {
		return 0, err
	}
	return t.UnixMilli(), nil
}

func parseMetricSet(raw string) map[string]bool {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil
	}
	set := make(map[string]bool)
	for _, tok := range strings.Split(raw, ",") {
		m := strings.TrimSpace(tok)
		if m != "" {
			set[m] = true
		}
	}
	if len(set) == 0 {
		return nil
	}
	return set
}

func (s *V4Sampler) individualDetailScoped(ctx context.Context, id, hostFilter string, localOnly bool) (any, bool) {
	if det, ok := s.IndividualDetail(id); ok {
		if hostFilter == "" || det.Host == hostFilter {
			return det, true
		}
	}
	if localOnly || len(s.peers) == 0 {
		return nil, false
	}
	for _, p := range s.peers {
		if hostFilter != "" && p.Name != hostFilter {
			continue
		}
		pCtx, cancel := context.WithTimeout(ctx, 1200*time.Millisecond)
		u := strings.TrimRight(p.URL, "/") + "/api/v1/individuals/" + url.PathEscape(id) + "?_local=1"
		if hostFilter != "" {
			u += "&host=" + url.QueryEscape(hostFilter)
		}
		var remote map[string]any
		err := s.fetchPeerJSON(pCtx, u, &remote)
		cancel()
		if err != nil || remote == nil {
			continue
		}
		if _, hasErr := remote["error"]; hasErr {
			continue
		}
		if hostFilter != "" {
			if rh, _ := remote["host"].(string); rh != "" && rh != hostFilter {
				continue
			}
		}
		return remote, true
	}
	return nil, false
}

func NewV4APIHandler(sampler *V4Sampler, store *TelemetryStore, cfg V4APIConfig) http.Handler {
	staleAfter := cfg.StaleAfter
	if staleAfter <= 0 {
		staleAfter = 10 * time.Second
	}

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if len(r.URL.Path) > v4APIMaxPathBytes {
			writeAPIError(w, http.StatusRequestURITooLong, "path_too_long", "request path exceeds maximum length", map[string]int{"max_bytes": v4APIMaxPathBytes})
			return
		}
		if len(r.URL.RawQuery) > v4APIMaxQueryBytes {
			writeAPIError(w, http.StatusRequestEntityTooLarge, "query_too_long", "query string exceeds maximum length", map[string]int{"max_bytes": v4APIMaxQueryBytes})
			return
		}
		// Strictly read-only API: reject all mutating / non-GET/HEAD methods with 405.
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			writeAPIError(
				w,
				http.StatusMethodNotAllowed,
				"method_not_allowed",
				fmt.Sprintf("HTTP %s is not allowed; V4 observability API is strictly read-only", r.Method),
				map[string]string{"method": r.Method, "allowed": "GET, HEAD"},
			)
			return
		}

		path := r.URL.Path
		q := r.URL.Query()

		switch {
		case path == "/api/v1/health":
			h := sampler.HealthSnapshot(cfg.Bind)
			if cfg.SSE != nil {
				h["sse"] = cfg.SSE.Stats()
			}
			writeAPIJSON(w, http.StatusOK, h)

		case path == "/api/v1/hosts":
			hosts := sampler.HostsSnapshot()
			writeAPIJSON(w, http.StatusOK, map[string]any{
				"wall_utc": time.Now().UTC().Format(time.RFC3339Nano),
				"count":    len(hosts),
				"hosts":    hosts,
			})

		case path == "/api/v1/individuals":
			stateFilter := q.Get("state")
			if stateFilter != "" {
				sf := strings.ToLower(strings.TrimSpace(stateFilter))
				if sf != "running" && sf != "stopped" && sf != "paused" && sf != "faulted" && sf != "all" {
					writeAPIError(w, http.StatusBadRequest, "invalid_state_filter", "state must be one of running, stopped, paused, faulted, all", map[string]string{"state": stateFilter})
					return
				}
			}
			runFilter := q.Get("run_id")
			if runFilter == "" {
				runFilter = q.Get("run")
			}
			inds := sampler.IndividualsSnapshot(stateFilter, q.Get("host"), q.Get("backend"), runFilter)
			writeAPIJSON(w, http.StatusOK, map[string]any{
				"wall_utc":    time.Now().UTC().Format(time.RFC3339Nano),
				"count":       len(inds),
				"individuals": inds,
			})

		case strings.HasPrefix(path, "/api/v1/individuals/"):
			id := strings.TrimPrefix(path, "/api/v1/individuals/")
			if strings.Contains(id, "/") {
				writeAPIError(w, http.StatusNotFound, "not_found", "unknown endpoint", map[string]string{"path": path})
				return
			}
			if err := validateIndividualID(id); err != nil {
				writeAPIError(w, http.StatusBadRequest, "invalid_individual_id", err.Error(), map[string]string{"id": id})
				return
			}
			det, ok := sampler.individualDetailScoped(r.Context(), id, strings.TrimSpace(q.Get("host")), q.Get("_local") == "1")
			if !ok {
				writeAPIError(w, http.StatusNotFound, "individual_not_found", fmt.Sprintf("individual %q not found", id), map[string]string{"id": id})
				return
			}
			writeAPIJSON(w, http.StatusOK, det)

		case path == "/api/v1/metrics/catalog":
			cat := MetricsCatalog()
			writeAPIJSON(w, http.StatusOK, map[string]any{
				"count":   len(cat),
				"metrics": cat,
			})

		case path == "/api/v1/telemetry/latest":
			runFilter := q.Get("run")
			if runFilter == "" {
				runFilter = q.Get("individual")
			}
			if runFilter == "" {
				runFilter = q.Get("run_id")
			}
			f := HistoryFilter{
				Host:    q.Get("host"),
				Device:  q.Get("device"),
				RunID:   runFilter,
				Metrics: parseMetricSet(q.Get("metric")),
			}
			samples := store.Latest(f, staleAfter)
			writeAPIJSON(w, http.StatusOK, map[string]any{
				"wall_utc": time.Now().UTC().Format(time.RFC3339Nano),
				"count":    len(samples),
				"samples":  samples,
			})

		case path == "/api/v1/telemetry/history":
			f, err := parseHistoryFilter(q)
			if err != nil {
				writeAPIError(w, http.StatusBadRequest, "invalid_query", err.Error(), nil)
				return
			}
			res, err := store.Query(f)
			if err != nil {
				writeAPIError(w, http.StatusBadRequest, "invalid_cursor", err.Error(), nil)
				return
			}
			writeAPIJSON(w, http.StatusOK, res)

		case path == "/api/v1/microscope":
			sampler.HandleMicroscope(w, r)

		case path == "/api/v1/organ/events":
			sampler.HandleOrganEvents(w, r)

		case path == "/api/v1/events":
			if cfg.SSE == nil {
				writeAPIError(w, http.StatusNotFound, "sse_disabled", "SSE stream is not enabled on this API instance", nil)
				return
			}
			cfg.SSE.ServeHTTP(w, r)

		default:
			writeAPIError(w, http.StatusNotFound, "not_found", "route not found", map[string]string{"path": path})
		}
	})
}

func parseHistoryFilter(q url.Values) (HistoryFilter, error) {
	runFilter := q.Get("run")
	if runFilter == "" {
		runFilter = q.Get("individual")
	}
	if runFilter == "" {
		runFilter = q.Get("run_id")
	}
	f := HistoryFilter{
		Host:    q.Get("host"),
		Device:  q.Get("device"),
		RunID:   runFilter,
		Metrics: parseMetricSet(q.Get("metric")),
		Cursor:  q.Get("cursor"),
	}
	if ls := strings.TrimSpace(q.Get("last_sec")); ls != "" {
		sec, err := strconv.ParseFloat(ls, 64)
		if err != nil || sec <= 0 || sec > 7*24*3600 {
			return f, fmt.Errorf("invalid last_sec %q (must be >0 and <=604800)", ls)
		}
		from := time.Now().UTC().Add(-time.Duration(sec * float64(time.Second))).UnixMilli()
		f.FromMs = &from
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
	if bs := strings.TrimSpace(q.Get("bucket_sec")); bs != "" {
		sec, err := strconv.Atoi(bs)
		if err != nil || sec < 0 || sec > 86400 {
			return f, fmt.Errorf("invalid bucket_sec %q (must be 0..86400)", bs)
		}
		f.BucketSec = sec
	}
	if lim := strings.TrimSpace(q.Get("limit")); lim != "" {
		n, err := strconv.Atoi(lim)
		if err != nil || n <= 0 {
			return f, fmt.Errorf("invalid limit %q (must be positive integer)", lim)
		}
		if n > maxHistoryLimit {
			n = maxHistoryLimit
		}
		f.Limit = n
	} else {
		f.Limit = defaultHistoryLimit
	}
	return f, nil
}

func runServeAPI(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("serve-api", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var (
		bind        string
		hostID      string
		intervalSec float64
		historyHrs  float64
		staleSec    float64
		maxRingMB   int64
		maxDiskMB   int64
		peersRaw    string
		observatory bool
		sseMaxConns int
	)
	fs.StringVar(&bind, "bind", "127.0.0.1:8420", "Listen address (e.g. 127.0.0.1:8420 or 0.0.0.0:8420)")
	fs.StringVar(&hostID, "host-id", "", "Logical host ID (defaults to hostname)")
	fs.Float64Var(&intervalSec, "sample-interval-sec", 2.0, "Background sampler interval in seconds")
	fs.Float64Var(&historyHrs, "history-hours", 6.0, "In-memory ring retention window in hours")
	fs.Float64Var(&staleSec, "stale-after-sec", 0.0, "Seconds before a sample is marked stale (default: max(10, 3*interval))")
	fs.Int64Var(&maxRingMB, "max-ring-mb", 64, "Max in-memory telemetry ring buffer size in MiB")
	fs.Int64Var(&maxDiskMB, "max-disk-mb", 128, "Max rotating gzip history archive size in MiB")
	fs.StringVar(&peersRaw, "peers", "", "Optional comma-separated peers: name=http://ip:8420,...")
	fs.BoolVar(&observatory, "observatory", false, "Serve embedded read-only React live observatory UI and SSE stream")
	fs.IntVar(&sseMaxConns, "sse-max-conns", defaultSSEMaxConns, "Max concurrent SSE subscriber connections")

	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return fmt.Errorf("create root dir: %w", err)
	}
	if intervalSec < 0.2 {
		intervalSec = 0.2
	}
	if historyHrs <= 0 {
		historyHrs = 6.0
	}
	peers, err := parsePeersFlag(peersRaw)
	if err != nil {
		return err
	}
	if hostID == "" {
		hostID = currentHost()
	}
	interval := time.Duration(intervalSec * float64(time.Second))
	staleAfter := time.Duration(staleSec * float64(time.Second))
	if staleAfter <= 0 {
		staleAfter = 3 * interval
		if staleAfter < 10*time.Second {
			staleAfter = 10 * time.Second
		}
	}

	histDir := filepath.Join(root, "_v4_api_history")
	store, err := NewTelemetryStore(StoreConfig{
		Dir:          histDir,
		Retention:    time.Duration(historyHrs * float64(time.Hour)),
		MaxRingBytes: maxRingMB * 1024 * 1024,
		MaxDiskBytes: maxDiskMB * 1024 * 1024,
		GapThreshold: 5 * interval,
	})
	if err != nil {
		return err
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sampler := NewV4Sampler(root, hostID, interval, staleAfter, store, peers)
	sampler.Start(ctx)
	defer sampler.Stop()

	var sse *SSEBroadcaster
	if observatory {
		sse = NewSSEBroadcaster(sampler, store, bind, SSEConfig{
			MaxConns: sseMaxConns,
		})
		sse.Start(ctx)
		defer sse.Stop()
	}

	cfg := V4APIConfig{
		Bind:           bind,
		HostID:         hostID,
		SampleInterval: interval,
		History:        time.Duration(historyHrs * float64(time.Hour)),
		StaleAfter:     staleAfter,
		MaxRingBytes:   maxRingMB * 1024 * 1024,
		MaxDiskBytes:   maxDiskMB * 1024 * 1024,
		Peers:          peers,
		Observatory:    observatory,
		SSEMaxConns:    sseMaxConns,
		SSE:            sse,
	}

	handler := NewV4APIHandler(sampler, store, cfg)
	if observatory {
		obsHandler, oerr := NewObservatoryHandler(handler)
		if oerr != nil {
			return fmt.Errorf("init observatory handler: %w", oerr)
		}
		handler = obsHandler
	}

	srv := &http.Server{
		Addr:              bind,
		Handler:           handler,
		ReadHeaderTimeout: 3 * time.Second,
		ReadTimeout:       5 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       30 * time.Second,
		MaxHeaderBytes:    16 * 1024,
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	errCh := make(chan error, 1)
	go func() {
		mode := "api-only"
		if observatory {
			mode = "api+observatory+sse"
		}
		fmt.Fprintf(os.Stderr, "vivarium serve-api listening on http://%s (host=%s, root=%s, mode=%s, read-only)\n", bind, hostID, root, mode)
		errCh <- srv.ListenAndServe()
	}()

	select {
	case sig := <-sigCh:
		fmt.Fprintf(os.Stderr, "vivarium serve-api received %s, shutting down...\n", sig)
		cancel()
		shutCtx, shutCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer shutCancel()
		_ = srv.Shutdown(shutCtx)
		_ = store.Flush()
		return nil
	case err := <-errCh:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	}
}
