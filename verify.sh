#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
command -v uv >/dev/null || { printf '%s\n' 'uv is required' >&2; exit 1; }
case "${VIETQUANT_VERIFY_RL:-0}" in
  0) rl_extra=();;
  1) rl_extra=(--extra rl);;
  *) printf '%s\n' 'VIETQUANT_VERIFY_RL must be 0 or 1.' >&2; exit 1;;
esac
case "${VIETQUANT_VERIFY_DATA:-0}" in
  0) data_extra=();;
  1) data_extra=(--extra data);;
  *) printf '%s\n' 'VIETQUANT_VERIFY_DATA must be 0 or 1.' >&2; exit 1;;
esac
case "${VIETQUANT_VERIFY_R:-0}" in
  0) ;;
  1)
    if [[ "${VIETQUANT_VERIFY_DATA:-0}" != "1" ]]; then
      printf '%s\n' 'VIETQUANT_VERIFY_R=1 requires VIETQUANT_VERIFY_DATA=1.' >&2
      exit 1
    fi;;
  *) printf '%s\n' 'VIETQUANT_VERIFY_R must be 0 or 1.' >&2; exit 1;;
esac
case "${VIETQUANT_VERIFY_EXTRAS:-0}" in
  0) all_extra=();;
  1) all_extra=(--extra all --extra drl --extra jit --group studio);;
  *) printf '%s\n' 'VIETQUANT_VERIFY_EXTRAS must be 0 or 1.' >&2; exit 1;;
esac
case "${VIETQUANT_VERIFY_NATIVE:-0}" in
  0|1) ;;
  *) printf '%s\n' 'VIETQUANT_VERIFY_NATIVE must be 0 or 1.' >&2; exit 1;;
esac
# Stage switches.  Lint and tests run by default; CI cells that only prove the build and the
# clean install skip the test stage, and CI runs ruff once in its lint job.
for switch in VIETQUANT_VERIFY_SKIP_LINT VIETQUANT_VERIFY_SKIP_TESTS \
    VIETQUANT_VERIFY_STOP_AFTER_TESTS; do
  case "${!switch:-0}" in
    0|1) ;;
    *) printf '%s must be 0 or 1.\n' "$switch" >&2; exit 1;;
  esac
done
if [[ "${VIETQUANT_VERIFY_SKIP_TESTS:-0}" == "1" && "${VIETQUANT_VERIFY_STOP_AFTER_TESTS:-0}" == "1" ]]; then
  printf '%s\n' 'VIETQUANT_VERIFY_SKIP_TESTS and VIETQUANT_VERIFY_STOP_AFTER_TESTS exclude each other.' >&2
  exit 1
fi
case "${VIETQUANT_VERIFY_SMOKE_JOBS:-3}" in
  ''|*[!0-9]*|0) printf '%s\n' 'VIETQUANT_VERIFY_SMOKE_JOBS must be a positive integer.' >&2; exit 1;;
esac

scratch_root="${RUNNER_TEMP:-${TMPDIR:-}}"
if [[ -z "$scratch_root" || ! -d "$scratch_root" ]]; then
  printf '%s\n' 'Set TMPDIR or RUNNER_TEMP to an existing scratch directory.' >&2
  exit 1
fi
project_root="$(pwd -P)"
scratch_root="$(cd -- "$scratch_root" && pwd -P)"
if [[ "$scratch_root" == "$project_root" || "$scratch_root" == "$project_root/"* ]]; then
  printf '%s\n' 'Scratch directory must be outside the project source tree.' >&2
  exit 1
fi

uv sync --locked --group dev ${rl_extra[@]+"${rl_extra[@]}"} ${data_extra[@]+"${data_extra[@]}"} \
  ${all_extra[@]+"${all_extra[@]}"}
if [[ "${VIETQUANT_VERIFY_SKIP_LINT:-0}" != "1" ]]; then
  uv run --locked --no-sync ruff check src tests tools examples packages
  uv run --locked --no-sync ruff format --check src tests tools examples packages
fi
if [[ "${VIETQUANT_VERIFY_SKIP_TESTS:-0}" != "1" ]]; then
  # A plain local run uses half the cores through pytest-xdist; set PYTEST_ADDOPTS to choose
  # (CI does), or to ``-p no:xdist`` for a serial run.  The other half stays free for the machine.
  if [[ -z "${PYTEST_ADDOPTS+x}" && -z "${PYTEST_DISABLE_PLUGIN_AUTOLOAD:-}" ]] \
      && uv run --locked --no-sync python -c 'import xdist' 2>/dev/null; then
    cores="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)"
    if (( cores >= 4 )); then
      export PYTEST_ADDOPTS="-n $(( cores / 2 )) --dist loadfile"
    fi
  fi
  # Lower priority than the machine's other work (the workers inherit it); skipped where there
  # is no `nice`.
  test_runner=(uv run --locked --no-sync python tools/pytest_execution_guard.py)
  if command -v nice >/dev/null; then
    test_runner=(nice -n 10 "${test_runner[@]}")
  fi
  "${test_runner[@]}"
fi
if [[ "${VIETQUANT_VERIFY_STOP_AFTER_TESTS:-0}" == "1" ]]; then
  printf '%s\n' 'Stopped after the test stage (VIETQUANT_VERIFY_STOP_AFTER_TESTS=1).'
  exit 0
fi

scratch="$(mktemp -d "${scratch_root%/}/vietquant-verify.XXXXXXXX")"
printf 'Build and clean-install workspace: %s\n' "$scratch"
# Two distributions from one source tree: vietquant (the quant core) and vietquant-agents (the
# card, agent, media and product stack, built from packages/vietquant-agents).  The artifact
# check compares both wheels and both sdists with the repository, exactly.
uv build --no-build-isolation --python .venv/bin/python --package vietquant --out-dir "$scratch/dist"
uv build --no-build-isolation --python .venv/bin/python --package vietquant-agents \
  --out-dir "$scratch/dist"
uv run --locked --no-sync python tools/check_artifacts.py "$scratch/dist"
core_wheels=("$scratch"/dist/vietquant-*.whl)
agents_wheels=("$scratch"/dist/vietquant_agents-*.whl)
if [[ "${#core_wheels[@]}" != "1" || ! -f "${core_wheels[0]}" \
    || "${#agents_wheels[@]}" != "1" || ! -f "${agents_wheels[0]}" ]]; then
  printf '%s\n' 'Expected one built wheel per distribution.' >&2
  exit 1
fi
core_wheel="${core_wheels[0]}"
agents_wheel="${agents_wheels[0]}"
# The core alone: what `pip install vietquant` gives.  Every smoke below runs against it.
uv venv --python .venv/bin/python "$scratch/clean-venv"
uv pip install --python "$scratch/clean-venv/bin/python" --no-deps --no-index "$core_wheel"
for example in declared_temporal_adapter plugin_package; do
  uv build "examples/$example" --wheel --no-build-isolation \
    --python .venv/bin/python --out-dir "$scratch/example-dist/$example"
  uv pip install --python "$scratch/clean-venv/bin/python" --no-deps --no-index \
    "$scratch"/example-dist/"$example"/*.whl
done
# The installs above skip dependency resolution, so check that every installed requirement holds:
# an example that pins another version of the core fails here.
uv pip check --python "$scratch/clean-venv/bin/python"
# The core plus the agents distribution, for the smoke of the agents commands.
uv venv --python .venv/bin/python "$scratch/agents-venv"
uv pip install --python "$scratch/agents-venv/bin/python" --no-deps --no-index \
  "$core_wheel" "$agents_wheel"
uv pip check --python "$scratch/agents-venv/bin/python"
# One smoke script, in a fresh isolated interpreter and its own working directory (the scripts
# write relative paths); a failing script prints its log.  The independent scripts run in
# parallel; a failure (exit 255 for xargs) stops the ones not yet started.
smoke_one() {
  local name="$1" venv="${2:-clean-venv}" dir="$scratch/smoke/$1" status=0
  mkdir -p "$dir"
  (cd "$dir" && unset PYTHONPATH \
    && "$scratch/$venv/bin/python" -I "$project_root/tools/smoke/$name.py" "$project_root") \
    >"$scratch/smoke/$name.log" 2>&1 || status=$?
  if [[ "$status" != "0" ]]; then
    printf '=== smoke %s failed (exit %s) ===\n' "$name" "$status" >&2
    cat "$scratch/smoke/$name.log" >&2
    return "$status"
  fi
  printf 'smoke %s passed\n' "$name"
}
export -f smoke_one
export scratch project_root
mkdir -p "$scratch/smoke"
smoke() { smoke_one "$@"; }
(
  cd "$scratch"
  unset PYTHONPATH
  # core_only runs in the core-only environment (the agents hint, exit code 2); agents runs in
  # the environment with both distributions installed.
  printf '%s\n' install_metadata package_data wheel_api external_adapter plugins tool_session \
      asof research_manifest causal_research snapshot_store quality_policy temporal_backtest \
      snapshot_group_strategy examples_cli stream simulate local_tool lab kit_stdlib core_only \
    | xargs -P "${VIETQUANT_VERIFY_SMOKE_JOBS:-3}" -I{} bash -c 'smoke_one "$1" || exit 255' _ {}
  smoke agents agents-venv
  if [[ "${VIETQUANT_VERIFY_RL:-0}" == "1" ]]; then
    uv pip install --python "$scratch/clean-venv/bin/python" \
      "${core_wheel}[rl]"
    smoke rl
  fi
  if [[ "${VIETQUANT_VERIFY_DATA:-0}" == "1" ]]; then
    uv pip install --python "$scratch/clean-venv/bin/python" \
      "${core_wheel}[data]"
    smoke data
    smoke notebooks
  fi
  if [[ "${VIETQUANT_VERIFY_R:-0}" == "1" ]]; then
    RETICULATE_PYTHON="$scratch/clean-venv/bin/python" \
      bash "$project_root/tools/smoke/r_package.sh"
  fi
)
if [[ "${VIETQUANT_VERIFY_NATIVE:-0}" == "1" ]]; then
  (
    cd rust/vietquant-core
    cargo test --quiet
    cargo fmt --check
    cargo clippy --quiet --all-targets --features python -- -D warnings
  )
  uv run --locked --no-sync maturin build --release --quiet -o "$scratch/native" \
    --interpreter .venv/bin/python -m rust/vietquant-core/Cargo.toml
  mkdir "$scratch/native/site"
  native_wheels=("$scratch"/native/*.whl)
  uv run --locked --no-sync python -m zipfile -e "${native_wheels[0]}" "$scratch/native/site"
  PYTHONPATH="$scratch/native/site" VIETQUANT_REQUIRE_NATIVE=1 \
    uv run --locked --no-sync python tools/pytest_execution_guard.py -q -p no:cacheprovider \
    tests/test_native.py tests/test_hft_native.py tests/test_hft_impact.py \
    tests/test_hft_hotpath.py
fi
printf '%s\n' 'Local verification passed. Remote CI and release are separate gates.'
