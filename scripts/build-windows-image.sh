#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# != 1 ]]; then
  echo 'Usage: build-windows-image.sh IMAGE:TAG' >&2
  exit 2
fi
architecture=$(docker info --format '{{.Architecture}}')
case "$architecture" in
  aarch64|arm64) ;;
  *) echo 'Use an ARM64 Docker daemon to build the Windows RTX Spark image.' >&2; exit 1 ;;
esac

build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
cp -r "$root/runtime/windows/." "$build/"
cp "$root/patches/exllamav3-consistent-decode.patch" \
   "$root/patches/vllm-glm-exl3-v032.patch" "$build/"
engine_revision=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["spark"]["engine_revision"])' \
  "$root/glm_lala/runtime-lock.json")
docker build --platform linux/arm64 --build-arg "EXL3_REVISION=$engine_revision" \
  --label org.opencontainers.image.source=https://github.com/latencylabsai/GLM-5.3-Flash-lala \
  --tag "$1" "$build"
