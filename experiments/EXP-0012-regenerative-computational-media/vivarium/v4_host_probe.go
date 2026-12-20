package main

import (
	"bufio"
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type CPUSnapshot struct {
	Cores         int      `json:"cores"`
	Load1         *float64 `json:"load_1m"`
	Load5         *float64 `json:"load_5m"`
	Load15        *float64 `json:"load_15m"`
	UtilPct       *float64 `json:"util_pct"`
	MissingReason string   `json:"missing_reason,omitempty"`
}

type MemorySnapshot struct {
	TotalBytes          *uint64  `json:"total_bytes"`
	UsedBytes           *uint64  `json:"used_bytes"`
	AvailableBytes      *uint64  `json:"available_bytes"`
	FreeBytes           *uint64  `json:"free_bytes"`
	UsedPct             *float64 `json:"used_pct"`
	SwapTotalBytes      *uint64  `json:"swap_total_bytes"`
	SwapUsedBytes       *uint64  `json:"swap_used_bytes"`
	PressureSomeAvg10   *float64 `json:"pressure_some_avg10"`
	PressureMissingNote string   `json:"pressure_missing_reason,omitempty"`
	UnifiedMemory       bool     `json:"unified_memory"`
	MissingReason       string   `json:"missing_reason,omitempty"`
}

type DiskSnapshot struct {
	Path           string  `json:"path"`
	TotalBytes     *uint64 `json:"total_bytes"`
	FreeBytes      *uint64 `json:"free_bytes"`
	AvailableBytes *uint64 `json:"available_bytes"`
	MissingReason  string  `json:"missing_reason,omitempty"`
}

type ThermalSnapshot struct {
	MaxTempC       *float64 `json:"max_temp_c"`
	Source         string   `json:"source,omitempty"`
	ThermalWarning bool     `json:"thermal_warning"`
	Detail         string   `json:"detail,omitempty"`
	MissingReason  string   `json:"missing_reason,omitempty"`
}

type GPUDeviceSnapshot struct {
	DeviceID           string   `json:"device_id"`
	UUID               string   `json:"uuid,omitempty"`
	Name               string   `json:"name"`
	Backend            string   `json:"backend"`
	UnifiedMemory      bool     `json:"unified_memory"`
	UtilPct            *float64 `json:"util_pct"`
	UtilMissingReason  string   `json:"util_missing_reason,omitempty"`
	DedicatedVRAMBytes *uint64  `json:"dedicated_vram_bytes"`
	VRAMUsedBytes      *uint64  `json:"vram_used_bytes"`
	VRAMFreeBytes      *uint64  `json:"vram_free_bytes"`
	VRAMTotalBytes     *uint64  `json:"vram_total_bytes"`
	VRAMMissingReason  string   `json:"vram_missing_reason,omitempty"`
	TempC              *float64 `json:"temp_c"`
	TempMissingReason  string   `json:"temp_missing_reason,omitempty"`
	PowerWatts         *float64 `json:"power_watts"`
	PowerMissingReason string   `json:"power_missing_reason,omitempty"`
}

type WatchdogSummary struct {
	AuditLogPresent bool   `json:"audit_log_present"`
	AuditEvents     int    `json:"audit_events"`
	LastAuditLine   string `json:"last_audit_utc,omitempty"`
	LastAuditAction string `json:"last_audit_action,omitempty"`
}

type HostSnapshot struct {
	HostID          string              `json:"host_id"`
	Hostname        string              `json:"hostname"`
	OS              string              `json:"os"`
	Arch            string              `json:"arch"`
	WallUTC         string              `json:"wall_utc"`
	WallEpochMs     int64               `json:"wall_epoch_ms"`
	ProbeDurationMs int64               `json:"probe_duration_ms"`
	SampleAgeMs     int64               `json:"sample_age_ms"`
	Stale           bool                `json:"stale"`
	Status          string              `json:"status"`
	CPU             CPUSnapshot         `json:"cpu"`
	Memory          MemorySnapshot      `json:"memory"`
	Disk            DiskSnapshot        `json:"disk"`
	Thermal         ThermalSnapshot     `json:"thermal"`
	GPUs            []GPUDeviceSnapshot `json:"gpus"`
	GPUMissing      string              `json:"gpu_missing_reason,omitempty"`
	Watchdog        WatchdogSummary     `json:"watchdog"`
}

type cpuStatTotals struct {
	idle  uint64
	total uint64
	valid bool
}

type HostProbe struct {
	hostID   string
	rootDir  string
	mu       sync.Mutex
	prevCPU  cpuStatTotals
	probeTimeout time.Duration
}

func NewHostProbe(hostID, rootDir string) *HostProbe {
	if hostID == "" {
		hostID = currentHost()
	}
	return &HostProbe{
		hostID:       hostID,
		rootDir:      rootDir,
		probeTimeout: 2 * time.Second,
	}
}

func finitePtr(v float64) *float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	x := v
	return &x
}

func uint64Ptr(v uint64) *uint64 {
	x := v
	return &x
}

func (hp *HostProbe) Probe(ctx context.Context) HostSnapshot {
	start := time.Now().UTC()
	snap := HostSnapshot{
		HostID:      hp.hostID,
		Hostname:    currentHost(),
		OS:          runtime.GOOS,
		Arch:        runtime.GOARCH,
		WallUTC:     start.Format(time.RFC3339Nano),
		WallEpochMs: start.UnixMilli(),
		Status:      "ok",
		CPU:         CPUSnapshot{Cores: runtime.NumCPU()},
		GPUs:        []GPUDeviceSnapshot{},
	}

	switch runtime.GOOS {
	case "linux":
		hp.probeLinuxCPU(&snap.CPU)
		probeLinuxMemory(&snap.Memory)
		probeLinuxThermal(&snap.Thermal)
		gpus, reason := hp.probeNvidiaGPUs(ctx)
		snap.GPUs = gpus
		snap.GPUMissing = reason
	case "darwin":
		hp.probeDarwinCPU(ctx, &snap.CPU)
		probeDarwinMemory(ctx, &snap.Memory)
		probeDarwinThermalV4(ctx, &snap.Thermal)
		gpus, reason := probeDarwinUnifiedGPU(ctx)
		snap.GPUs = gpus
		snap.GPUMissing = reason
	default:
		snap.CPU.MissingReason = "unsupported_os:" + runtime.GOOS
		snap.Memory.MissingReason = "unsupported_os:" + runtime.GOOS
		snap.Thermal.MissingReason = "unsupported_os:" + runtime.GOOS
		snap.GPUMissing = "unsupported_os:" + runtime.GOOS
	}

	snap.Disk = probeDiskFree(hp.rootDir)
	snap.Watchdog = probeWatchdogSummary(hp.rootDir)
	snap.ProbeDurationMs = time.Since(start).Milliseconds()
	return snap
}

func (hp *HostProbe) probeLinuxCPU(out *CPUSnapshot) {
	if b, err := os.ReadFile("/proc/loadavg"); err == nil {
		fields := strings.Fields(string(b))
		if len(fields) >= 3 {
			if v, err := strconv.ParseFloat(fields[0], 64); err == nil {
				out.Load1 = finitePtr(v)
			}
			if v, err := strconv.ParseFloat(fields[1], 64); err == nil {
				out.Load5 = finitePtr(v)
			}
			if v, err := strconv.ParseFloat(fields[2], 64); err == nil {
				out.Load15 = finitePtr(v)
			}
		}
	}

	cur, err := readLinuxCPUStat()
	if err != nil {
		out.MissingReason = "proc_stat_unreadable"
		return
	}
	hp.mu.Lock()
	prev := hp.prevCPU
	hp.prevCPU = cur
	hp.mu.Unlock()

	if !prev.valid {
		out.MissingReason = "warming_up_first_sample"
		return
	}
	dTotal := cur.total - prev.total
	dIdle := cur.idle - prev.idle
	if dTotal == 0 {
		out.MissingReason = "zero_cpu_delta"
		return
	}
	util := (1.0 - float64(dIdle)/float64(dTotal)) * 100.0
	if util < 0 {
		util = 0
	} else if util > 100 {
		util = 100
	}
	out.UtilPct = finitePtr(util)
}

func readLinuxCPUStat() (cpuStatTotals, error) {
	f, err := os.Open("/proc/stat")
	if err != nil {
		return cpuStatTotals{}, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	if !sc.Scan() {
		return cpuStatTotals{}, fmt.Errorf("empty /proc/stat")
	}
	fields := strings.Fields(sc.Text())
	if len(fields) < 5 || fields[0] != "cpu" {
		return cpuStatTotals{}, fmt.Errorf("unexpected /proc/stat header")
	}
	var total, idle uint64
	for i := 1; i < len(fields); i++ {
		v, err := strconv.ParseUint(fields[i], 10, 64)
		if err != nil {
			continue
		}
		total += v
		if i == 4 || i == 5 { // idle + iowait
			idle += v
		}
	}
	return cpuStatTotals{idle: idle, total: total, valid: true}, nil
}

func probeLinuxMemory(out *MemorySnapshot) {
	out.UnifiedMemory = false
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		out.MissingReason = "proc_meminfo_unreadable"
		return
	}
	var totalKB, availKB, freeKB, swapTotalKB, swapFreeKB uint64
	var hasTotal, hasAvail, hasFree, hasSwapTotal, hasSwapFree bool
	for _, line := range strings.Split(string(b), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		v, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			totalKB, hasTotal = v, true
		case "MemAvailable:":
			availKB, hasAvail = v, true
		case "MemFree:":
			freeKB, hasFree = v, true
		case "SwapTotal:":
			swapTotalKB, hasSwapTotal = v, true
		case "SwapFree:":
			swapFreeKB, hasSwapFree = v, true
		}
	}
	if !hasTotal || totalKB == 0 {
		out.MissingReason = "memtotal_missing"
		return
	}
	totalB := totalKB * 1024
	out.TotalBytes = uint64Ptr(totalB)
	if hasFree {
		out.FreeBytes = uint64Ptr(freeKB * 1024)
	}
	if hasAvail {
		availB := availKB * 1024
		out.AvailableBytes = uint64Ptr(availB)
		if totalB >= availB {
			usedB := totalB - availB
			out.UsedBytes = uint64Ptr(usedB)
			out.UsedPct = finitePtr((float64(usedB) / float64(totalB)) * 100.0)
		}
	}
	if hasSwapTotal {
		out.SwapTotalBytes = uint64Ptr(swapTotalKB * 1024)
		if hasSwapFree && swapTotalKB >= swapFreeKB {
			out.SwapUsedBytes = uint64Ptr((swapTotalKB - swapFreeKB) * 1024)
		}
	}
	if pb, err := os.ReadFile("/proc/pressure/memory"); err == nil {
		for _, line := range strings.Split(string(pb), "\n") {
			if strings.HasPrefix(line, "some ") {
				for _, tok := range strings.Fields(line) {
					if strings.HasPrefix(tok, "avg10=") {
						if v, err := strconv.ParseFloat(strings.TrimPrefix(tok, "avg10="), 64); err == nil {
							out.PressureSomeAvg10 = finitePtr(v)
						}
					}
				}
			}
		}
	} else {
		out.PressureMissingNote = "psi_unavailable"
	}
}

func probeLinuxThermal(out *ThermalSnapshot) {
	var maxT float64
	hasMax := false
	var src string

	checkFile := func(p, label string) {
		b, err := os.ReadFile(p)
		if err != nil {
			return
		}
		raw, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64)
		if err != nil || raw <= 0 {
			return
		}
		c := raw
		if c > 1000 {
			c /= 1000.0
		}
		if c > 200 {
			return
		}
		if !hasMax || c > maxT {
			maxT = c
			hasMax = true
			src = label
		}
	}

	zones, _ := filepath.Glob("/sys/class/thermal/thermal_zone*/temp")
	for _, zp := range zones {
		checkFile(zp, filepath.Base(filepath.Dir(zp)))
	}
	hwmons, _ := filepath.Glob("/sys/class/hwmon/hwmon*/temp*_input")
	for _, hp := range hwmons {
		checkFile(hp, filepath.Base(filepath.Dir(hp))+"/"+filepath.Base(hp))
	}

	if hasMax {
		out.MaxTempC = finitePtr(maxT)
		out.Source = src
		if maxT >= 90.0 {
			out.ThermalWarning = true
			out.Detail = fmt.Sprintf("%s=%.1fC", src, maxT)
		}
	} else {
		out.MissingReason = "no_readable_thermal_sensors"
	}
}

func parseNvidiaFloat(s string) (*float64, string) {
	s = strings.TrimSpace(s)
	if s == "" || strings.Contains(s, "N/A") || strings.Contains(s, "Not Supported") || strings.Contains(s, "Unknown") {
		return nil, "unsupported_or_na"
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return nil, "parse_error"
	}
	return finitePtr(v), ""
}

func parseNvidiaMiB(s string) (*uint64, string) {
	fp, reason := parseNvidiaFloat(s)
	if fp == nil {
		return nil, reason
	}
	if *fp < 0 {
		return nil, "negative_value"
	}
	b := uint64(*fp * 1024 * 1024)
	return &b, ""
}

func (hp *HostProbe) probeNvidiaGPUs(parentCtx context.Context) ([]GPUDeviceSnapshot, string) {
	if _, err := exec.LookPath("nvidia-smi"); err != nil {
		return []GPUDeviceSnapshot{}, "nvidia_smi_not_found"
	}
	ctx, cancel := context.WithTimeout(parentCtx, hp.probeTimeout)
	defer cancel()
	out, err := exec.CommandContext(
		ctx,
		"nvidia-smi",
		"--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu,power.draw",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		if ctx.Err() != nil {
			return []GPUDeviceSnapshot{}, "nvidia_smi_timeout"
		}
		return []GPUDeviceSnapshot{}, "nvidia_smi_failed"
	}
	var gpus []GPUDeviceSnapshot
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) < 9 {
			continue
		}
		idx := strings.TrimSpace(parts[0])
		uuid := strings.TrimSpace(parts[1])
		name := strings.TrimSpace(parts[2])
		util, utilR := parseNvidiaFloat(parts[3])
		used, usedR := parseNvidiaMiB(parts[4])
		free, _ := parseNvidiaMiB(parts[5])
		total, totalR := parseNvidiaMiB(parts[6])
		temp, tempR := parseNvidiaFloat(parts[7])
		power, powerR := parseNvidiaFloat(parts[8])
		vramR := ""
		if used == nil && usedR != "" {
			vramR = usedR
		} else if total == nil && totalR != "" {
			vramR = totalR
		}
		gpus = append(gpus, GPUDeviceSnapshot{
			DeviceID:           "cuda:" + idx,
			UUID:               uuid,
			Name:               name,
			Backend:            "cuda",
			UnifiedMemory:      false,
			UtilPct:            util,
			UtilMissingReason:  utilR,
			DedicatedVRAMBytes: total,
			VRAMUsedBytes:      used,
			VRAMFreeBytes:      free,
			VRAMTotalBytes:     total,
			VRAMMissingReason:  vramR,
			TempC:              temp,
			TempMissingReason:  tempR,
			PowerWatts:         power,
			PowerMissingReason: powerR,
		})
	}
	if len(gpus) == 0 {
		return []GPUDeviceSnapshot{}, "no_nvidia_gpus_reported"
	}
	return gpus, ""
}

func (hp *HostProbe) probeDarwinCPU(parentCtx context.Context, out *CPUSnapshot) {
	ctx, cancel := context.WithTimeout(parentCtx, hp.probeTimeout)
	defer cancel()
	if raw, err := exec.CommandContext(ctx, "sysctl", "-n", "vm.loadavg").Output(); err == nil {
		s := strings.Trim(strings.TrimSpace(string(raw)), "{}")
		fields := strings.Fields(s)
		if len(fields) >= 3 {
			if v, err := strconv.ParseFloat(fields[0], 64); err == nil {
				out.Load1 = finitePtr(v)
			}
			if v, err := strconv.ParseFloat(fields[1], 64); err == nil {
				out.Load5 = finitePtr(v)
			}
			if v, err := strconv.ParseFloat(fields[2], 64); err == nil {
				out.Load15 = finitePtr(v)
			}
		}
	}
	out.MissingReason = "cpu_util_not_sampled_on_darwin"
}

func probeDarwinMemory(parentCtx context.Context, out *MemorySnapshot) {
	out.UnifiedMemory = true
	out.PressureMissingNote = "not_supported_on_darwin"
	ctx, cancel := context.WithTimeout(parentCtx, 2*time.Second)
	defer cancel()
	totalOut, err := exec.CommandContext(ctx, "sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		out.MissingReason = "sysctl_hw_memsize_failed"
		return
	}
	totalBytes, err := strconv.ParseUint(strings.TrimSpace(string(totalOut)), 10, 64)
	if err != nil || totalBytes == 0 {
		out.MissingReason = "invalid_hw_memsize"
		return
	}
	out.TotalBytes = uint64Ptr(totalBytes)

	vmOut, err := exec.CommandContext(ctx, "vm_stat").Output()
	if err != nil {
		out.MissingReason = "vm_stat_failed"
		return
	}
	text := string(vmOut)
	pageSize := uint64(16384)
	if m := regexp.MustCompile(`page size of (\d+) bytes`).FindStringSubmatch(text); len(m) == 2 {
		if ps, err := strconv.ParseUint(m[1], 10, 64); err == nil && ps > 0 {
			pageSize = ps
		}
	}
	var freePages, availPages uint64
	for _, label := range []string{"Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"} {
		re := regexp.MustCompile(label + `:\s+(\d+)\.`)
		if m := re.FindStringSubmatch(text); len(m) == 2 {
			if v, err := strconv.ParseUint(m[1], 10, 64); err == nil {
				availPages += v
				if label == "Pages free" {
					freePages = v
				}
			}
		}
	}
	availB := availPages * pageSize
	if availB > totalBytes {
		availB = totalBytes
	}
	out.FreeBytes = uint64Ptr(freePages * pageSize)
	out.AvailableBytes = uint64Ptr(availB)
	usedB := totalBytes - availB
	out.UsedBytes = uint64Ptr(usedB)
	out.UsedPct = finitePtr((float64(usedB) / float64(totalBytes)) * 100.0)

	if swOut, err := exec.CommandContext(ctx, "sysctl", "-n", "vm.swapusage").Output(); err == nil {
		s := string(swOut)
		if m := regexp.MustCompile(`total = ([0-9.]+)M`).FindStringSubmatch(s); len(m) == 2 {
			if v, err := strconv.ParseFloat(m[1], 64); err == nil && v >= 0 {
				out.SwapTotalBytes = uint64Ptr(uint64(v * 1024 * 1024))
			}
		}
		if m := regexp.MustCompile(`used = ([0-9.]+)M`).FindStringSubmatch(s); len(m) == 2 {
			if v, err := strconv.ParseFloat(m[1], 64); err == nil && v >= 0 {
				out.SwapUsedBytes = uint64Ptr(uint64(v * 1024 * 1024))
			}
		}
	}
}

func probeDarwinThermalV4(parentCtx context.Context, out *ThermalSnapshot) {
	out.MaxTempC = nil
	out.MissingReason = "celsius_sensor_restricted_on_darwin"
	ctx, cancel := context.WithTimeout(parentCtx, 2*time.Second)
	defer cancel()
	raw, err := exec.CommandContext(ctx, "pmset", "-g", "therm").CombinedOutput()
	if err != nil {
		out.Detail = "pmset_failed"
		return
	}
	s := string(raw)
	if m := regexp.MustCompile(`CPU_Speed_Limit\s*=\s*(\d+)`).FindStringSubmatch(s); len(m) == 2 {
		if lim, err := strconv.Atoi(m[1]); err == nil && lim < 80 {
			out.ThermalWarning = true
			out.Detail = fmt.Sprintf("CPU_Speed_Limit=%d", lim)
		}
	}
	if strings.Contains(s, "Thermal_Level") && !strings.Contains(s, "No thermal warning level") {
		if m := regexp.MustCompile(`Thermal_Level\s*=\s*(\d+)`).FindStringSubmatch(s); len(m) == 2 {
			if lvl, err := strconv.Atoi(m[1]); err == nil && lvl >= 2 {
				out.ThermalWarning = true
				out.Detail = fmt.Sprintf("Thermal_Level=%d", lvl)
			}
		}
	}
}

func probeDarwinUnifiedGPU(parentCtx context.Context) ([]GPUDeviceSnapshot, string) {
	name := "Apple GPU (Unified Memory)"
	ctx, cancel := context.WithTimeout(parentCtx, 1500*time.Millisecond)
	defer cancel()
	if out, err := exec.CommandContext(ctx, "sysctl", "-n", "machdep.cpu.brand_string").Output(); err == nil {
		s := strings.TrimSpace(string(out))
		if s != "" {
			name = s + " GPU"
		}
	}
	return []GPUDeviceSnapshot{{
		DeviceID:           "metal:0",
		Name:               name,
		Backend:            "metal",
		UnifiedMemory:      true,
		UtilPct:            nil,
		UtilMissingReason:  "requires_elevated_powermetrics",
		DedicatedVRAMBytes: nil,
		VRAMUsedBytes:      nil,
		VRAMFreeBytes:      nil,
		VRAMTotalBytes:     nil,
		VRAMMissingReason:  "apple_unified_memory_shared_with_host_ram",
		TempC:              nil,
		TempMissingReason:  "restricted_on_darwin",
		PowerWatts:         nil,
		PowerMissingReason: "requires_elevated_powermetrics",
	}}, ""
}

func probeDiskFree(path string) DiskSnapshot {
	ds := DiskSnapshot{Path: path}
	if path == "" {
		ds.MissingReason = "no_root_path"
		return ds
	}
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		ds.MissingReason = "statfs_failed"
		return ds
	}
	bsize := uint64(st.Bsize)
	ds.TotalBytes = uint64Ptr(st.Blocks * bsize)
	ds.FreeBytes = uint64Ptr(st.Bfree * bsize)
	ds.AvailableBytes = uint64Ptr(st.Bavail * bsize)
	return ds
}

func ProbeProcessRSSBytes(pid int) (*uint64, string) {
	if pid <= 0 {
		return nil, "invalid_pid"
	}
	if runtime.GOOS == "linux" {
		b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
		if err != nil {
			return nil, "proc_status_unreadable"
		}
		for _, line := range strings.Split(string(b), "\n") {
			if strings.HasPrefix(line, "VmRSS:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					kb, err := strconv.ParseUint(fields[1], 10, 64)
					if err == nil {
						bytes := kb * 1024
						return &bytes, ""
					}
				}
			}
		}
		return nil, "vmrss_missing"
	}
	if runtime.GOOS == "darwin" {
		ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
		defer cancel()
		out, err := exec.CommandContext(ctx, "ps", "-o", "rss=", "-p", strconv.Itoa(pid)).Output()
		if err != nil {
			return nil, "ps_failed"
		}
		kb, err := strconv.ParseUint(strings.TrimSpace(string(out)), 10, 64)
		if err != nil {
			return nil, "ps_parse_error"
		}
		bytes := kb * 1024
		return &bytes, ""
	}
	return nil, "unsupported_os"
}

func probeWatchdogSummary(root string) WatchdogSummary {
	ws := WatchdogSummary{}
	if root == "" {
		return ws
	}
	p := filepath.Join(root, "watchdog_audit.jsonl")
	f, err := os.Open(p)
	if err != nil {
		return ws
	}
	defer f.Close()
	ws.AuditLogPresent = true
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 16*1024), 256*1024)
	var last string
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line != "" {
			ws.AuditEvents++
			last = line
		}
	}
	if last != "" {
		if m := regexp.MustCompile(`"utc"\s*:\s*"([^"]+)"`).FindStringSubmatch(last); len(m) == 2 {
			ws.LastAuditLine = m[1]
		}
		if m := regexp.MustCompile(`"action"\s*:\s*"([^"]+)"`).FindStringSubmatch(last); len(m) == 2 {
			ws.LastAuditAction = m[1]
		}
	}
	return ws
}
