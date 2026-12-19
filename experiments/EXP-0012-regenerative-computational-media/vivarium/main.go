package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
)

func printUsage() {
	fmt.Print(`vivarium — Persistent Developmental Lifetime Supervisor & Safety Watchdog (Contract v1.0 / v2.0)

Usage:
  vivarium [--root <dir>] <subcommand> [flags]

Subcommands:
  init        Initialize individual directory, immutable meta.json, and register in lifetime_registry.json
  launch      Start native binary detached (setsid), record PID and lease_until_utc
  status      Show status, PID liveness, wall age, active compute sec, ticks, and health
  observe     Read-only tail of telemetry (telemetry_chunks/*.jsonl.gz + telemetry.jsonl)
  inspect     Inspect full live status, telemetry summary, capability manifest, and morphology stats
  compare     Side-by-side tabular/JSON comparison of multiple individuals or parent vs fork
  control     Typed, versioned, idempotent dynamic control dispatch (fork-safe reference guard)
  ui          Lightweight embedded HTTP live lab bench (sparklines, lineage tree, fork-only controls)
  serve-api   Strictly read-only versioned HTTP/JSON observability API (/api/v1/*)
  steer       Enqueue typed idempotent command (.cmd.json) into commands/ (max 64)
  checkpoint  Request consistent checkpoint and wait for ack (or --no-wait)
  fork        Fork child from verified parent checkpoint (optionally --launch)
  stop        Graceful checkpoint-and-stop with SIGTERM fallback
  lineage     Export compact repo-committable lifetime_registry_manifest.json
  watchdog    Deterministic zero-LLM safety monitor (lease, finite_ok, PID, seizure/dead, host headroom)
  help        Show this help message

Run 'vivarium <subcommand> --help' for subcommand flags.
`)
}

func dispatch(argv []string) int {
	if len(argv) == 0 {
		printUsage()
		return 0
	}

	var globalRoot string
	i := 0
	for i < len(argv) {
		a := argv[i]
		if a == "-h" || a == "--help" || a == "help" {
			printUsage()
			return 0
		}
		if a == "--root" && i+1 < len(argv) {
			globalRoot = argv[i+1]
			i += 2
			continue
		}
		if strings.HasPrefix(a, "--root=") {
			globalRoot = strings.TrimPrefix(a, "--root=")
			i++
			continue
		}
		break
	}

	if i >= len(argv) {
		printUsage()
		return 0
	}

	sub := argv[i]
	subArgs := argv[i+1:]

	var err error
	switch sub {
	case "init":
		err = runInit(globalRoot, subArgs)
	case "launch":
		err = runLaunch(globalRoot, subArgs)
	case "status":
		err = runStatus(globalRoot, subArgs)
	case "observe":
		err = runObserve(globalRoot, subArgs)
	case "inspect":
		err = runInspect(globalRoot, subArgs)
	case "compare":
		err = runCompare(globalRoot, subArgs)
	case "control":
		err = runControl(globalRoot, subArgs)
	case "ui":
		err = runUI(globalRoot, subArgs)
	case "serve-api":
		err = runServeAPI(globalRoot, subArgs)
	case "steer":
		err = runSteer(globalRoot, subArgs)
	case "checkpoint":
		err = runCheckpoint(globalRoot, subArgs)
	case "fork":
		err = runFork(globalRoot, subArgs)
	case "stop":
		err = runStop(globalRoot, subArgs)
	case "lineage":
		err = runLineage(globalRoot, subArgs)
	case "watchdog":
		err = runWatchdog(globalRoot, subArgs)
	default:
		fmt.Fprintf(os.Stderr, "unknown subcommand %q\n", sub)
		printUsage()
		return 2
	}

	if err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		b, _ := json.Marshal(map[string]string{"error": err.Error()})
		fmt.Fprintln(os.Stderr, string(b))
		return 1
	}
	return 0
}

func main() {
	os.Exit(dispatch(os.Args[1:]))
}
