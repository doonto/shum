#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
project_root="$(pwd -P)"
remaps=("--remap-path-prefix=$project_root=/shum-source")
sensitive_paths=("$project_root")
if [[ -n "${CARGO_HOME:-}" && "$CARGO_HOME" == /* ]]; then
  cargo_home="$(realpath -m -- "$CARGO_HOME")"
  remaps+=("--remap-path-prefix=$cargo_home=/cargo")
  sensitive_paths+=("$cargo_home")
elif [[ -n "${HOME:-}" && "$HOME" == /* ]]; then
  cargo_home="$(realpath -m -- "$HOME/.cargo")"
  remaps+=("--remap-path-prefix=$cargo_home=/cargo")
  sensitive_paths+=("$cargo_home")
fi
if [[ -n "${HOME:-}" && "$HOME" == /* && "$HOME" != / ]]; then
  build_home="$(realpath -m -- "$HOME")"
  remaps+=("--remap-path-prefix=$build_home=/build-home")
  sensitive_paths+=("$build_home")
fi
separator=$'\x1f'
if [[ ${CARGO_ENCODED_RUSTFLAGS+x} ]]; then
  encoded="${CARGO_ENCODED_RUSTFLAGS:-}"
else
  encoded=""
  read -r -a existing_flags <<< "${RUSTFLAGS:-}"
  for flag in "${existing_flags[@]}"; do
    encoded+="${encoded:+$separator}$flag"
  done
fi
for flag in "${remaps[@]}"; do
  encoded+="${encoded:+$separator}$flag"
done
export CARGO_ENCODED_RUSTFLAGS="$encoded"

version="$(cargo metadata --no-deps --format-version 1 | sed -n 's/.*"name":"shum","version":"\([^"]*\)".*/\1/p')"
if [[ -z "$version" ]]; then
  echo "Cannot determine Shum version" >&2
  exit 1
fi

output="${1:-dist/shum-${version}}"
if [[ -e "$output" ]]; then
  echo "Refusing to overwrite distribution at $output" >&2
  exit 1
fi
cargo build --release --locked
mkdir -p "$output/bin" "$output/runtime/adapters/asr" "$output/runtime/adapters/diarization" \
  "$output/runtime/adapters/alignment" "$output/runtime/scripts" "$output/runtime/docs"
cp "${CARGO_TARGET_DIR:-target}/release/shum" "$output/bin/shum"
cp README.md "$output/runtime/README.md"
cp shum.example.toml "$output/runtime/shum.example.toml"
cp adapters/asr/{main.py,pyproject.toml,uv.lock,README.md} "$output/runtime/adapters/asr/"
cp adapters/asr/{primeline_onnx_worker.py,primeline_local_features.py,primeline_onnx_README.md,primeline_onnx_requirements.txt} "$output/runtime/adapters/asr/"
cp adapters/diarization/{main.py,nemotron_worker.py,requirements.txt,README.md} "$output/runtime/adapters/diarization/"
cp adapters/alignment/{__init__.py,worker.py,core.py,backends.py,README.md,requirements-cpu.txt} "$output/runtime/adapters/alignment/"
cp scripts/provision-nemotron.py "$output/runtime/scripts/"
cp scripts/{shum_headless.py,onboarding-smoke.sh} "$output/runtime/scripts/"
cp docs/{USAGE.ru.md,API.md,ARCHITECTURE.md,BENCHMARKS.md,RESEARCH.md,document-writing.md} "$output/runtime/docs/"
cp LICENSE NOTICE SECURITY.md AGENTS.md "$output/runtime/"
cp LICENSE NOTICE "$output/"
for required in "$output/LICENSE" "$output/NOTICE" "$output/runtime/LICENSE" "$output/runtime/NOTICE" \
  "$output/runtime/SECURITY.md" "$output/runtime/AGENTS.md" "$output/runtime/docs/ARCHITECTURE.md" \
  "$output/runtime/docs/BENCHMARKS.md" "$output/runtime/docs/RESEARCH.md" "$output/runtime/docs/document-writing.md"; do
  [[ -s "$required" ]] || { echo "Missing distribution file: $required" >&2; exit 1; }
done
if command -v strip >/dev/null 2>&1; then
  strip --strip-debug "$output/bin/shum"
fi
for path in "${sensitive_paths[@]}"; do
  if grep -aFq -- "$path" "$output/bin/shum"; then
    echo "Release binary still embeds build path: $path" >&2
    exit 1
  fi
done
echo "Portable distribution: $output"
