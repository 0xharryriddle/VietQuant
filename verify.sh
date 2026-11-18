#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
command -v uv >/dev/null || { printf '%s\n' 'uv is required' >&2; exit 1; }
case "${VIETQUANT_VERIFY_RL:-0}" in
  0) rl_extra=();;
  1) rl_extra=(--extra rl);;
  *) printf '%s\n' 'VIETQUANT_VERIFY_RL must be 0 or 1.' >&2; exit 1;;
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

uv sync --locked --group dev ${rl_extra[@]+"${rl_extra[@]}"}
uv run --locked --no-sync ruff check src tests tools examples
uv run --locked --no-sync ruff format --check src tests tools examples
uv run --locked --no-sync python tools/pytest_execution_guard.py

scratch="$(mktemp -d "${scratch_root%/}/vietquant-verify.XXXXXXXX")"
printf 'Build and clean-install workspace: %s\n' "$scratch"
uv build --no-build-isolation --python .venv/bin/python --out-dir "$scratch/dist"
uv run --locked --no-sync python tools/check_artifacts.py "$scratch/dist"
uv venv --python .venv/bin/python "$scratch/clean-venv"
uv pip install --python "$scratch/clean-venv/bin/python" --no-deps --no-index "$scratch"/dist/*.whl
for example in declared_temporal_adapter plugin_package; do
  uv build "examples/$example" --wheel --no-build-isolation \
    --python .venv/bin/python --out-dir "$scratch/example-dist/$example"
  uv pip install --python "$scratch/clean-venv/bin/python" --no-deps --no-index \
    "$scratch"/example-dist/"$example"/*.whl
done
(
  cd "$scratch"
  unset PYTHONPATH
  smoke() {
    "$scratch/clean-venv/bin/python" -I "$project_root/tools/smoke/$1.py" "$project_root"
  }
  for name in install_metadata package_data wheel_api external_adapter plugins tool_session \
      asof research_manifest causal_research snapshot_store quality_policy temporal_backtest \
      snapshot_group_strategy examples_cli stream simulate local_tool lab; do
    smoke "$name"
  done
  if [[ "${VIETQUANT_VERIFY_RL:-0}" == "1" ]]; then
    wheel_files=("$scratch"/dist/*.whl)
    if [[ "${#wheel_files[@]}" != "1" || ! -f "${wheel_files[0]}" ]]; then
      printf '%s\n' 'Expected one built wheel for optional RL installation.' >&2
      exit 1
    fi
    uv pip install --python "$scratch/clean-venv/bin/python" \
      "${wheel_files[0]}[rl]"
    smoke rl
  fi
)
printf '%s\n' 'Local verification passed. Remote CI and release are separate gates.'
