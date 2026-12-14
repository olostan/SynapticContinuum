package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type WatchdogConfig struct {
	IntervalSec         float64
	Once                bool
	StopTimeoutSec      float64
	MaxAbsAct           float64
	SeizureConsecutive  int
	DeadQuietFrac       float64
	DeadMaxAbsAct       float64
	DeadConsecutive     int
	HeartbeatTimeoutSec float64
	MinFreeMemPct       float64
	MaxTempC            float64
	IgnoreHostHeadroom  bool
	JSON                bool
	LogPath             string
}

type HostHealth struct {
	Host             string   `json:"host"`
	OS               string   `json:"os"`
	FreeMemPct       *float64 `json:"free_mem_pct"`
	MaxTempC         *float64 `json:"max_temp_c"`
	ThermalWarning   bool     `json:"thermal_warning"`
	ThermalDetail    string   `json:"thermal_detail,omitempty"`
	HeadroomBreached bool     `json:"headroom_breached"`
	BreachReason     string   `json:"breach_reason,omitempty"`
}

func probeHostHealth(minFreeMemPct, maxTempC float64) HostHealth {
	hh := HostHealth{
		Host: currentHost(),
		OS:   runtime.GOOS,
	}
	switch runtime.GOOS {
	case "darwin":
		if memPct, err := probeDarwinMemFreePct(); err == nil {
			hh.FreeMemPct = &memPct
		}
		warn, detail := probeDarwinThermal()
		hh.ThermalWarning = warn
		hh.ThermalDetail = detail
	case "linux":
		if memPct, err := probeLinuxMemFreePct(); err == nil {
			hh.FreeMemPct = &memPct
		}
		if tempC, detail := probeLinuxTempC(); tempC != nil {
			hh.MaxTempC = tempC
			hh.ThermalDetail = detail
		}
	}

	var reasons []string
	if hh.FreeMemPct != nil && minFreeMemPct > 0 && *hh.FreeMemPct < minFreeMemPct {
		reasons = append(reasons, fmt.Sprintf("free_mem_pct=%.2f<%.2f", *hh.FreeMemPct, minFreeMemPct))
	}
	if hh.MaxTempC != nil && maxTempC > 0 && *hh.MaxTempC > maxTempC {
		reasons = append(reasons, fmt.Sprintf("max_temp_c=%.1f>%.1f", *hh.MaxTempC, maxTempC))
	}
	if hh.ThermalWarning {
		reasons = append(reasons, "thermal_warning:"+hh.ThermalDetail)
	}
	if len(reasons) > 0 {
		hh.HeadroomBreached = true
		hh.BreachReason = strings.Join(reasons, ";")
	}
	return hh
}

func probeDarwinMemFreePct() (float64, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	totalOut, err := exec.CommandContext(ctx, "sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		return 0, err
	}
	totalBytes, err := strconv.ParseFloat(strings.TrimSpace(string(totalOut)), 64)
	if err != nil || totalBytes <= 0 {
		return 0, fmt.Errorf("invalid hw.memsize")
	}
	vmOut, err := exec.CommandContext(ctx, "vm_stat").Output()
	if err != nil {
		return 0, err
	}
	text := string(vmOut)
	pageSize := 16384.0
	if m := regexp.MustCompile(`page size of (\d+) bytes`).FindStringSubmatch(text); len(m) == 2 {
		if ps, err := strconv.ParseFloat(m[1], 64); err == nil && ps > 0 {
			pageSize = ps
		}
	}
	var availPages float64
	for _, label := range []string{"Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"} {
		re := regexp.MustCompile(label + `:\s+(\d+)\.`)
		if m := re.FindStringSubmatch(text); len(m) == 2 {
			if v, err := strconv.ParseFloat(m[1], 64); err == nil {
				availPages += v
			}
		}
	}
	pct := ((availPages * pageSize) / totalBytes) * 100.0
	if pct > 100.0 {
		pct = 100.0
	}
	return pct, nil
}

func probeDarwinThermal() (bool, string) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "pmset", "-g", "therm").CombinedOutput()
	if err != nil {
		return false, ""
	}
	s := string(out)
	if m := regexp.MustCompile(`CPU_Speed_Limit\s*=\s*(\d+)`).FindStringSubmatch(s); len(m) == 2 {
		if lim, err := strconv.Atoi(m[1]); err == nil && lim < 80 {
			return true, fmt.Sprintf("CPU_Speed_Limit=%d", lim)
		}
	}
	if strings.Contains(s, "Thermal_Level") && !strings.Contains(s, "No thermal warning level") {
		if m := regexp.MustCompile(`Thermal_Level\s*=\s*(\d+)`).FindStringSubmatch(s); len(m) == 2 {
			if lvl, err := strconv.Atoi(m[1]); err == nil && lvl >= 2 {
				return true, fmt.Sprintf("Thermal_Level=%d", lvl)
			}
		}
	}
	return false, ""
}

func probeLinuxMemFreePct() (float64, error) {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, err
	}
	var totalKB, availKB float64
	for _, line := range strings.Split(string(b), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		v, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			totalKB = v
		case "MemAvailable:":
			availKB = v
		}
	}
	if totalKB <= 0 {
		return 0, fmt.Errorf("MemTotal missing")
	}
	return (availKB / totalKB) * 100.0, nil
}

func probeLinuxTempC() (*float64, string) {
	var maxT float64
	hasMax := false
	var src string

	zones, _ := filepath.Glob("/sys/class/thermal/thermal_zone*/temp")
	for _, zp := range zones {
		b, err := os.ReadFile(zp)
		if err != nil {
			continue
		}
		raw, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64)
		if err != nil || raw <= 0 {
			continue
		}
		c := raw
		if c > 1000 {
			c = c / 1000.0
		}
		if !hasMax || c > maxT {
			maxT = c
			hasMax = true
			src = filepath.Base(filepath.Dir(zp))
		}
	}

	if _, err := exec.LookPath("nvidia-smi"); err == nil {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits").Output()
		cancel()
		if err == nil {
			for idx, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
				if v, err := strconv.ParseFloat(strings.TrimSpace(line), 64); err == nil && v > 0 {
					if !hasMax || v > maxT {
						maxT = v
						hasMax = true
						src = fmt.Sprintf("gpu%d", idx)
					}
				}
			}
		}
	}
	if !hasMax {
		return nil, ""
	}
	return &maxT, src
}

func appendAuditLog(root string, event map[string]any) {
	p := filepath.Join(root, "watchdog_audit.jsonl")
	b, err := json.Marshal(event)
	if err != nil {
		return
	}
	f, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(b, '\n'))
}

func markFaulted(root, indDir, indID, reason string) {
	statusP := filepath.Join(indDir, "status.json")
	st, _ := readJSONFile[Status](statusP)
	st.SchemaVersion = SchemaVersion
	st.IndividualID = indID
	st.State = "faulted"
	fFalse := false
	if strings.Contains(reason, "non_finite") {
		st.FiniteOK = &fFalse
	}
	st.ExitReason = &reason
	st.LastHeartbeatUTC = utcNowISO()
	_ = writeJSONAtomic(statusP, st)
	if meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json")); err == nil {
		_ = updateRegistryEntry(root, indID, func(_ *RegistryEntry) RegistryEntry {
			return metaToRegistryEntry(meta, &st)
		})
	}
}

func runWatchdogPass(root string, cfg WatchdogConfig) map[string]any {
	now := time.Now().UTC()
	var hostHealth HostHealth
	if !cfg.IgnoreHostHeadroom {
		hostHealth = probeHostHealth(cfg.MinFreeMemPct, cfg.MaxTempC)
	} else {
		hostHealth = HostHealth{Host: currentHost(), OS: runtime.GOOS}
	}

	ids, err := discoverIndividualIDs(root)
	if err != nil {
		return map[string]any{
			"utc":   now.Format(time.RFC3339),
			"error": err.Error(),
		}
	}

	actions := make([]map[string]any, 0)
	localHost := currentHost()

	for _, id := range ids {
		indDir := filepath.Join(root, id)
		statusP := filepath.Join(indDir, "status.json")
		st, err := readJSONFile[Status](statusP)
		if err != nil {
			continue
		}
		if st.Host != "" && st.Host != localHost {
			continue
		}
		// Never auto-restart faulted or stopped individuals.
		if st.State != "running" && st.State != "paused" {
			continue
		}

		// 1. PID liveness check
		if !isPIDAlive(st.PID) {
			reason := "unexpected_process_exit"
			markFaulted(root, indDir, id, reason)
			ev := map[string]any{
				"utc":           utcNowISO(),
				"individual_id": id,
				"action":        "marked_faulted",
				"reason":        reason,
				"pid":           st.PID,
			}
			appendAuditLog(root, ev)
			actions = append(actions, ev)
			continue
		}

		stopReason := ""
		doCheckpoint := true
		markFaultAfter := false

		// 2. Hard lease deadline
		if st.LeaseUntilUTC != nil && *st.LeaseUntilUTC != "" {
			if leaseT, err := parseUTC(*st.LeaseUntilUTC); err == nil && !now.Before(leaseT) {
				stopReason = "lease_expired"
			}
		}

		// 3. Telemetry checks: finite_ok, seizure, dead dynamics
		tailN := cfg.SeizureConsecutive
		if cfg.DeadConsecutive > tailN {
			tailN = cfg.DeadConsecutive
		}
		if tailN < 1 {
			tailN = 1
		}
		telRows, _ := readTelemetryTail(indDir, tailN)

		if stopReason == "" {
			if st.FiniteOK != nil && !*st.FiniteOK {
				stopReason = "non_finite_state"
				doCheckpoint = false
				markFaultAfter = true
			} else if len(telRows) > 0 && !telRows[len(telRows)-1].FiniteOK {
				stopReason = "non_finite_state"
				doCheckpoint = false
				markFaultAfter = true
			}
		}

		if stopReason == "" && cfg.SeizureConsecutive > 0 && len(telRows) >= cfg.SeizureConsecutive {
			recent := telRows[len(telRows)-cfg.SeizureConsecutive:]
			allSeizure := true
			for _, r := range recent {
				if r.MaxAbsAct <= cfg.MaxAbsAct {
					allSeizure = false
					break
				}
			}
			if allSeizure {
				stopReason = fmt.Sprintf("seizure_threshold(max_abs_act>%.4g_x%d)", cfg.MaxAbsAct, cfg.SeizureConsecutive)
			}
		}

		if stopReason == "" && cfg.DeadConsecutive > 0 && len(telRows) >= cfg.DeadConsecutive {
			recent := telRows[len(telRows)-cfg.DeadConsecutive:]
			allDead := true
			for _, r := range recent {
				if r.QuietFrac < cfg.DeadQuietFrac || r.MaxAbsAct > cfg.DeadMaxAbsAct {
					allDead = false
					break
				}
			}
			if allDead {
				stopReason = fmt.Sprintf("dead_threshold(quiet>=%.4f,act<=%.4g_x%d)", cfg.DeadQuietFrac, cfg.DeadMaxAbsAct, cfg.DeadConsecutive)
			}
		}

		// 4. Heartbeat timeout
		if stopReason == "" && cfg.HeartbeatTimeoutSec > 0 && st.LastHeartbeatUTC != "" && st.State == "running" {
			if hbT, err := parseUTC(st.LastHeartbeatUTC); err == nil {
				if now.Sub(hbT).Seconds() > cfg.HeartbeatTimeoutSec {
					stopReason = fmt.Sprintf("heartbeat_timeout(>%.0fs)", cfg.HeartbeatTimeoutSec)
				}
			}
		}

		// 5. Host memory / thermal headroom
		if stopReason == "" && hostHealth.HeadroomBreached {
			stopReason = "host_headroom:" + hostHealth.BreachReason
		}

		if stopReason != "" {
			res, err := gracefulStopIndividual(
				indDir,
				stopReason,
				time.Duration(cfg.StopTimeoutSec*float64(time.Second)),
				doCheckpoint,
				false,
			)
			if markFaultAfter {
				markFaulted(root, indDir, id, stopReason)
			} else if meta, err := readJSONFile[Meta](filepath.Join(indDir, "meta.json")); err == nil {
				postSt, _ := readJSONFile[Status](statusP)
				_ = updateRegistryEntry(root, id, func(_ *RegistryEntry) RegistryEntry {
					return metaToRegistryEntry(meta, &postSt)
				})
			}
			ev := map[string]any{
				"utc":           utcNowISO(),
				"individual_id": id,
				"action":        "graceful_stop",
				"reason":        stopReason,
				"checkpoint":    doCheckpoint,
				"stop_result":   res,
			}
			if err != nil {
				ev["error"] = err.Error()
			}
			appendAuditLog(root, ev)
			actions = append(actions, ev)
		}
	}

	return map[string]any{
		"utc":           utcNowISO(),
		"root":          root,
		"checked_count": len(ids),
		"host_health":   hostHealth,
		"actions":       actions,
	}
}

func runWatchdog(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("watchdog", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var cfg WatchdogConfig
	fs.Float64Var(&cfg.IntervalSec, "interval-sec", 30.0, "Polling interval in seconds")
	fs.BoolVar(&cfg.Once, "once", false, "Run a single check pass and exit")
	fs.Float64Var(&cfg.StopTimeoutSec, "stop-timeout-sec", 20.0, "Graceful checkpoint-and-stop timeout before SIGTERM")
	fs.Float64Var(&cfg.MaxAbsAct, "max-abs-act", 1000.0, "Seizure threshold on max_abs_act")
	fs.IntVar(&cfg.SeizureConsecutive, "seizure-consecutive", 3, "Consecutive telemetry samples above max-abs-act to trigger stop (0 disables)")
	fs.Float64Var(&cfg.DeadQuietFrac, "dead-quiet-frac", 0.9999, "Dead threshold minimum quiet_frac")
	fs.Float64Var(&cfg.DeadMaxAbsAct, "dead-max-abs-act", 1e-9, "Dead threshold maximum max_abs_act")
	fs.IntVar(&cfg.DeadConsecutive, "dead-consecutive", 0, "Consecutive telemetry samples meeting dead thresholds to trigger stop (0 disables)")
	fs.Float64Var(&cfg.HeartbeatTimeoutSec, "heartbeat-timeout-sec", 300.0, "Max seconds without status.json heartbeat before stop (0 disables)")
	fs.Float64Var(&cfg.MinFreeMemPct, "min-free-mem-pct", 5.0, "Minimum host free/available memory percentage before stop (0 disables)")
	fs.Float64Var(&cfg.MaxTempC, "max-temp-c", 92.0, "Maximum host CPU/GPU temperature in Celsius before stop (0 disables)")
	fs.BoolVar(&cfg.IgnoreHostHeadroom, "ignore-host-headroom", false, "Skip host memory/thermal checks")
	fs.BoolVar(&cfg.JSON, "json", false, "Emit JSON pass summaries")
	fs.StringVar(&cfg.LogPath, "log", "", "Optional path to append watchdog JSON log lines")

	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}

	var logF *os.File
	if cfg.LogPath != "" {
		lp, err := filepath.Abs(expandUser(cfg.LogPath))
		if err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(lp), 0o755); err != nil {
			return err
		}
		logF, err = os.OpenFile(lp, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return fmt.Errorf("open watchdog log %s: %w", lp, err)
		}
		defer logF.Close()
		startEv, _ := json.Marshal(map[string]any{
			"utc":          utcNowISO(),
			"event":        "watchdog_started",
			"pid":          os.Getpid(),
			"root":         root,
			"interval_sec": cfg.IntervalSec,
		})
		_, _ = logF.Write(append(startEv, '\n'))
		_ = logF.Sync()
	}

	if cfg.Once {
		summary := runWatchdogPass(root, cfg)
		if logF != nil {
			if b, err := json.Marshal(summary); err == nil {
				_, _ = logF.Write(append(b, '\n'))
				_ = logF.Sync()
			}
		}
		printJSON(summary)
		return nil
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	interval := time.Duration(cfg.IntervalSec * float64(time.Second))
	if interval < 500*time.Millisecond {
		interval = 500 * time.Millisecond
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		summary := runWatchdogPass(root, cfg)
		b, _ := json.Marshal(summary)
		if logF != nil {
			_, _ = logF.Write(append(b, '\n'))
			_ = logF.Sync()
		}
		if cfg.JSON || len(summary["actions"].([]map[string]any)) > 0 {
			fmt.Println(string(b))
		}
		select {
		case <-sigCh:
			return nil
		case <-ticker.C:
		}
	}
}
