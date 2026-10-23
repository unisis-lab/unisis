# Sourced by MSTeleop launchers: start native RealSense UDP tracker with the sim,
# and stop it on exit when this launcher started it.
#
# Override path with MSTELEOP_TRACKER; skip auto-start with MSTELEOP_NO_TRACKER=1.

: "${MSTELEOP_TRACKER:=/Users/wt/Documents/Projects/ego-human-demonstration/run_native_demo.sh}"
: "${MSTELEOP_TRACKER_LOG:=/tmp/msteleop-native-demo.log}"
: "${MSTELEOP_TRACKER_READY_S:=12}"

_MSTELEOP_TRACKER_PID=""
_MSTELEOP_TRACKER_STARTED=0
_MSTELEOP_EGO_ROOT="$(cd "$(dirname "${MSTELEOP_TRACKER}")" && pwd)"

_msteleop_tracker_running() {
  pgrep -f "${_MSTELEOP_EGO_ROOT}/native_demo.py" >/dev/null 2>&1 \
    || pgrep -f "${_MSTELEOP_EGO_ROOT}/.venv/bin/python .*native_demo" >/dev/null 2>&1
}

_msteleop_stop_tracker() {
  if [[ "${_MSTELEOP_TRACKER_STARTED}" -ne 1 ]]; then
    return 0
  fi
  echo "[msteleop] stopping RealSense tracker…" >&2
  if [[ -n "${_MSTELEOP_TRACKER_PID}" ]]; then
    kill -TERM "${_MSTELEOP_TRACKER_PID}" 2>/dev/null || true
    pkill -TERM -P "${_MSTELEOP_TRACKER_PID}" 2>/dev/null || true
  fi
  pkill -TERM -f "${_MSTELEOP_EGO_ROOT}/native_demo.py" 2>/dev/null || true
  local i
  for i in 1 2 3 4 5 6 7 8 9 10; do
    _msteleop_tracker_running || break
    sleep 0.2
  done
  if [[ -n "${_MSTELEOP_TRACKER_PID}" ]]; then
    kill -KILL "${_MSTELEOP_TRACKER_PID}" 2>/dev/null || true
    pkill -KILL -P "${_MSTELEOP_TRACKER_PID}" 2>/dev/null || true
  fi
  pkill -KILL -f "${_MSTELEOP_EGO_ROOT}/native_demo.py" 2>/dev/null || true
  return 0
}

_msteleop_cleanup() {
  local code=$?
  trap - EXIT INT TERM
  _msteleop_stop_tracker
  exit "$code"
}

_msteleop_fail_tracker() {
  echo "[msteleop] RealSense tracker failed to start. Last log:" >&2
  if [[ -f "${MSTELEOP_TRACKER_LOG}" ]]; then
    tail -n 50 "${MSTELEOP_TRACKER_LOG}" >&2 || true
  fi
  echo "[msteleop] Common causes: camera unplugged, RealSense Viewer already open," >&2
  echo "  or another teleop holding the device. Full log: ${MSTELEOP_TRACKER_LOG}" >&2
  _MSTELEOP_TRACKER_STARTED=0
  _msteleop_stop_tracker
  exit 1
}

msteleop_start_tracker_if_needed() {
  if [[ "${MSTELEOP_NO_TRACKER:-0}" == "1" ]]; then
    echo "[msteleop] MSTELEOP_NO_TRACKER=1 — expecting an external tracker on UDP 8765" >&2
    return 0
  fi
  if [[ ! -f "${MSTELEOP_TRACKER}" ]]; then
    echo "[msteleop] tracker script missing: ${MSTELEOP_TRACKER}" >&2
    echo "Set MSTELEOP_TRACKER or install ego-human-demonstration." >&2
    exit 1
  fi
  if _msteleop_tracker_running; then
    echo "[msteleop] native_demo already running — reuse it (will not kill on exit)" >&2
    return 0
  fi

  # Cache sudo so background run_native_demo.sh can open RealSense on macOS.
  if [[ "$(uname -s)" == "Darwin" ]]; then
    if ! sudo -n true 2>/dev/null; then
      echo "[msteleop] RealSense on macOS needs sudo; enter password once:" >&2
      sudo -v
    fi
  fi

  echo "[msteleop] starting RealSense tracker: ${MSTELEOP_TRACKER}" >&2
  echo "[msteleop] tracker log (also teed here): ${MSTELEOP_TRACKER_LOG}" >&2
  : >"${MSTELEOP_TRACKER_LOG}"
  # Keep OpenCV window; mirror stdout/stderr so camera errors are visible.
  bash "${MSTELEOP_TRACKER}" > >(tee -a "${MSTELEOP_TRACKER_LOG}" >&2) 2>&1 &
  _MSTELEOP_TRACKER_PID=$!
  _MSTELEOP_TRACKER_STARTED=1
  trap _msteleop_cleanup EXIT INT TERM

  local waited=0
  local step=0.5
  local limit
  limit="$(python3 -c "print(int(float('${MSTELEOP_TRACKER_READY_S}') / ${step}))" 2>/dev/null || echo 24)"
  local i
  for i in $(seq 1 "${limit}"); do
    if _msteleop_tracker_running; then
      # native_demo stays up only if the camera opened; wait a beat then re-check.
      sleep 1.5
      if _msteleop_tracker_running; then
        local demo_pid
        demo_pid="$(pgrep -f "${_MSTELEOP_EGO_ROOT}/native_demo.py" | head -n 1 || true)"
        if [[ -n "${demo_pid}" ]]; then
          _MSTELEOP_TRACKER_PID="${demo_pid}"
        fi
        echo "[msteleop] tracker ready (pid ${_MSTELEOP_TRACKER_PID})" >&2
        return 0
      fi
      _msteleop_fail_tracker
    fi
    if ! kill -0 "${_MSTELEOP_TRACKER_PID}" 2>/dev/null && ! _msteleop_tracker_running; then
      _msteleop_fail_tracker
    fi
    sleep "${step}"
    waited=1
  done
  _msteleop_fail_tracker
}
