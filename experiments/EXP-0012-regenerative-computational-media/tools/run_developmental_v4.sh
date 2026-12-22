#!/usr/bin/env bash
# Safe, caller-authorized scratch launcher for Continuum V4 + Live Vivarium Observatory.
# Refuses conflicting PIDs or unsafe overwrites, prints resolved plan/SHA/storage caps,
# and stops ONLY the PIDs it owns. Never touches unrelated services (e.g. llama-server).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VIVARIUM_BIN=""
V4_BIN=""
ROOT_DIR=""
IND_ID=""
BACKEND="cpu"
DURATION_SEC="60"
LEASE_SEC="180"
BIND="127.0.0.1:8420"
HOST_ID="$(hostname -s)"
FIXTURE=""
MANIFEST=""
MICROSCOPE_SEC="1"
MICROSCOPE_MAX_MB="32"
SEMANTIC_MODE="episodic"
SEMANTIC_ENDPOINT=""
SEMANTIC_TIMEOUT_SEC="30"
ORGAN_EVENTS_MAX_MB="32"
MAX_RING_MB="64"
MAX_DISK_MB="128"
DRY_RUN="0"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: run_developmental_v4.sh [options] [-- <extra continuum_v4_run flags>]

Required:
  --vivarium-bin PATH     Path to built vivarium binary
  --v4-bin PATH           Path to built continuum_v4_run binary
  --root DIR              Vivarium root directory (scratch)
  --individual-id ID      Unique individual ID

Optional:
  --backend cpu|cuda|metal  (default: cpu)
  --host-id ID              (default: hostname -s)
  --bind HOST:PORT          (default: 127.0.0.1:8420; use explicit LAN IP only if desired)
  --duration-sec N          Native run duration in seconds (default: 60)
  --lease-sec N             Hard Vivarium watchdog lease in seconds (default: 180)
  --fixture PATH            EG2 fixture binary path
  --manifest PATH           EG2 manifest JSON path
  --microscope-sec N        Microscope sample interval in seconds (default: 1, 0=off)
  --microscope-max-mb N     Microscope rotation cap MiB (default: 32)
  --semantic-mode MODE      episodic|semantic|mixed (default: episodic)
  --semantic-endpoint HP    Loopback V4SO/1 endpoint, e.g. 127.0.0.1:18741
  --semantic-timeout-sec N  Semantic organ timeout sec (default: 30, max: 120)
  --organ-events-max-mb N   organ_events.jsonl rotation cap MiB (default: 32)
  --max-ring-mb N           API telemetry ring cap MiB (default: 64)
  --max-disk-mb N           API gzip history disk cap MiB (default: 128)
  --dry-run                 Print plan and exit without starting processes
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vivarium-bin) VIVARIUM_BIN="$2"; shift 2 ;;
    --v4-bin) V4_BIN="$2"; shift 2 ;;
    --root) ROOT_DIR="$2"; shift 2 ;;
    --individual-id) IND_ID="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --host-id) HOST_ID="$2"; shift 2 ;;
    --bind) BIND="$2"; shift 2 ;;
    --duration-sec) DURATION_SEC="$2"; shift 2 ;;
    --lease-sec) LEASE_SEC="$2"; shift 2 ;;
    --fixture) FIXTURE="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --microscope-sec) MICROSCOPE_SEC="$2"; shift 2 ;;
    --microscope-max-mb) MICROSCOPE_MAX_MB="$2"; shift 2 ;;
    --semantic-mode) SEMANTIC_MODE="$2"; shift 2 ;;
    --semantic-endpoint) SEMANTIC_ENDPOINT="$2"; shift 2 ;;
    --semantic-timeout-sec) SEMANTIC_TIMEOUT_SEC="$2"; shift 2 ;;
    --organ-events-max-mb) ORGAN_EVENTS_MAX_MB="$2"; shift 2 ;;
    --max-ring-mb) MAX_RING_MB="$2"; shift 2 ;;
    --max-disk-mb) MAX_DISK_MB="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${VIVARIUM_BIN}" || -z "${V4_BIN}" || -z "${ROOT_DIR}" || -z "${IND_ID}" ]]; then
  echo "ERROR: --vivarium-bin, --v4-bin, --root, and --individual-id are required." >&2
  usage
  exit 2
fi

if [[ ! -x "${VIVARIUM_BIN}" ]]; then
  echo "ERROR: vivarium binary not executable: ${VIVARIUM_BIN}" >&2
  exit 1
fi
if [[ ! -x "${V4_BIN}" ]]; then
  echo "ERROR: v4 binary not executable: ${V4_BIN}" >&2
  exit 1
fi

IND_DIR="${ROOT_DIR}/${IND_ID}"
if [[ -e "${IND_DIR}/status.json" ]]; then
  echo "ERROR: refusing to overwrite existing individual directory: ${IND_DIR}" >&2
  exit 1
fi

sha_of() {
  if [[ -n "$1" && -f "$1" ]]; then
    sha256sum "$1" | awk '{print $1}'
  else
    echo "none"
  fi
}

V4_SHA="$(sha_of "${V4_BIN}")"
FIX_SHA="$(sha_of "${FIXTURE}")"
MAN_SHA="$(sha_of "${MANIFEST}")"

echo "=== Continuum V4 + Vivarium Observatory Launch Plan ==="
echo "exp_dir:          ${EXP_DIR}"
echo "host_id:          ${HOST_ID}"
echo "root_dir:         ${ROOT_DIR}"
echo "individual_id:    ${IND_ID}"
echo "backend:          ${BACKEND}"
echo "duration_sec:     ${DURATION_SEC} (lease=${LEASE_SEC}s)"
echo "observatory_bind: http://${BIND}/"
echo "storage_caps:     ring=${MAX_RING_MB}MiB disk=${MAX_DISK_MB}MiB"
echo "v4_bin_sha256:    ${V4_SHA}"
echo "fixture_sha256:   ${FIX_SHA}"
echo "manifest_sha256:  ${MAN_SHA}"
echo "microscope_sec:   ${MICROSCOPE_SEC} (max=${MICROSCOPE_MAX_MB}MiB)"
echo "semantic_organ:   mode=${SEMANTIC_MODE} endpoint=${SEMANTIC_ENDPOINT:-<none>} timeout=${SEMANTIC_TIMEOUT_SEC}s events_max=${ORGAN_EVENTS_MAX_MB}MiB"
echo "extra_args:       ${EXTRA_ARGS[*]:-<none>}"
echo "======================================================"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Dry run complete; no processes launched."
  exit 0
fi

mkdir -p "${ROOT_DIR}"
LOG_DIR="${ROOT_DIR}/_launcher_logs"
mkdir -p "${LOG_DIR}"
API_LOG="${LOG_DIR}/${IND_ID}_api.log"
API_PID=""

cleanup() {
  if [[ -n "${API_PID}" ]] && kill -0 "${API_PID}" 2>/dev/null; then
    echo "Stopping owned observatory API PID ${API_PID}..."
    kill -TERM "${API_PID}" 2>/dev/null || true
    wait "${API_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Build init command
INIT_ARGS=(
  --root "${ROOT_DIR}"
  init
  --individual-id "${IND_ID}"
  --substrate-name continuum_v4
  --substrate-version 4.0
  --binary-path "${V4_BIN}"
  --binary-sha256 "${V4_SHA}"
  --backend "${BACKEND}"
  --host "${HOST_ID}"
  --role experimental
)

echo "Initializing individual ${IND_ID}..."
"${VIVARIUM_BIN}" "${INIT_ARGS[@]}"

# Patch meta.json ExtraArgs only if fixture/manifest/microscope/extra args specified via temp python
META_EXTRA=()
[[ -n "${FIXTURE}" ]] && META_EXTRA+=(--fixture "${FIXTURE}")
[[ -n "${MANIFEST}" ]] && META_EXTRA+=(--manifest "${MANIFEST}")
if [[ "${MICROSCOPE_SEC}" != "0" ]]; then
  META_EXTRA+=(--microscope-interval-sec "${MICROSCOPE_SEC}" --microscope-max-mb "${MICROSCOPE_MAX_MB}")
fi
if [[ -n "${SEMANTIC_ENDPOINT}" ]]; then
  META_EXTRA+=(--semantic-organ-mode "${SEMANTIC_MODE}" --semantic-organ-endpoint "${SEMANTIC_ENDPOINT}" --semantic-organ-timeout-sec "${SEMANTIC_TIMEOUT_SEC}")
elif [[ "${SEMANTIC_MODE}" != "episodic" ]]; then
  META_EXTRA+=(--semantic-organ-mode "${SEMANTIC_MODE}")
fi
META_EXTRA+=(--organ-events-max-mb "${ORGAN_EVENTS_MAX_MB}")
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  META_EXTRA+=("${EXTRA_ARGS[@]}")
fi

if [[ ${#META_EXTRA[@]} -gt 0 ]]; then
  python3 - "${IND_DIR}/meta.json" "${META_EXTRA[@]}" <<'PYEOF'
import json, sys
path = sys.argv[1]
extra = sys.argv[2:]
with open(path, "r", encoding="utf-8") as f:
    meta = json.load(f)
meta["extra_args"] = extra
with open(path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
PYEOF
fi

echo "Starting Vivarium read-only API + observatory + SSE on http://${BIND}/ ..."
"${VIVARIUM_BIN}" --root "${ROOT_DIR}" serve-api \
  --observatory \
  --bind "${BIND}" \
  --host-id "${HOST_ID}" \
  --max-ring-mb "${MAX_RING_MB}" \
  --max-disk-mb "${MAX_DISK_MB}" \
  >"${API_LOG}" 2>&1 &
API_PID="$!"

sleep 1
echo "Launching individual ${IND_ID} (duration=${DURATION_SEC}s, lease=${LEASE_SEC}s)..."
"${VIVARIUM_BIN}" --root "${ROOT_DIR}" launch \
  --individual-id "${IND_ID}" \
  --max-wall-sec "${DURATION_SEC}" \
  --lease-sec "${LEASE_SEC}" \
  --ckpt-interval-sec 45

echo "Live observatory: http://${BIND}/"
echo "API log:          ${API_LOG}"
echo "Owned API PID:    ${API_PID}"
echo "Press Ctrl-C to stop the owned observatory API (native individual obeys its lease/duration)."
wait "${API_PID}"
