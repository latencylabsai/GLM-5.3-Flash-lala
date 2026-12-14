#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
runtime=/opt/glm-lala-windows
image=glm-lala-windows:v0.32.0
model_revision=80392e4838ac8a9a43a5cf1eae38aa7904a1d2f7

case "${1:-}" in
  --start|'') ;;
  *) echo 'Usage: setup-windows-wsl.sh [--start]' >&2; exit 2 ;;
esac
if [[ $(uname -m) != aarch64 || $(uname -r) != *WSL2* || ! -c /dev/dxg ]]; then
  echo 'Use Ubuntu 24.04 ARM64 under WSL2 with an RTX Spark CUDA driver on Windows.' >&2
  exit 1
fi
if [[ $(ps -p 1 -o comm=) != systemd ]]; then
  echo 'Enable systemd in Ubuntu WSL before running setup.' >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
mkdir -p "$runtime"
exec 9>"$runtime/setup.lock"
flock -n 9 || { echo 'Another Lala setup is running.' >&2; exit 1; }

# Build and store the checkpoint in WSL's Linux filesystem.
if (( $(df -PB1 "$runtime" | awk 'NR==2 {print $4}') < 30000000000 )); then
  echo 'Reserve at least 30 GB free in WSL for build artifacts, plus about 100 GB for the checkpoint.' >&2
  exit 1
fi
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg python3-venv
command -v docker >/dev/null || apt-get install -y docker.io
if ! command -v nvidia-ctk >/dev/null; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
    gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g'     > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update
  apt-get install -y nvidia-container-toolkit
fi
systemctl start docker
if ! docker info --format '{{json .Runtimes}}' | grep -q '"nvidia"'; then
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
fi

# Stage only the files required by the container build.
build="$runtime/build"
mkdir -p "$build"
cp -r "$root/runtime/windows/." "$build/"
cp "$root/patches/exllamav3-consistent-decode.patch"    "$root/patches/vllm-glm-exl3-v032.patch" "$build/"
engine_revision=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["spark"]["engine_revision"])'   "$root/glm_lala/runtime-lock.json")
docker build --platform linux/arm64 --build-arg "EXL3_REVISION=$engine_revision" -t "$image" "$build"
docker run --rm --gpus all --entrypoint python3 "$image" /opt/lala/cuda-check.py

model="$runtime/model"
if [[ ! -s "$model/lala-download.json" ]] &&
   (( $(df -PB1 "$runtime" | awk 'NR==2 {print $4}') + $(du -sb "$model" 2>/dev/null | cut -f1 || echo 0) < 105000000000 )); then
  echo 'Need about 100 GB for the checkpoint. Free disk space and rerun setup to resume.' >&2
  exit 1
fi
if ! python3 "$build/check-receipt.py" "$model" "$model_revision"; then
  python3 -m venv "$runtime/download-venv"
  "$runtime/download-venv/bin/python" -m pip install 'huggingface_hub==1.33.0'
  PYTHONPATH="$root" "$runtime/download-venv/bin/python" -m glm_lala.cli     download --revision "$model_revision" --output "$model"
fi
install -m 755 "$build/serve.sh" "$runtime/serve.sh"
echo 'Setup complete. From Windows, start the server with:'
echo '  wsl.exe -d Ubuntu-24.04 -u root -- /opt/glm-lala-windows/serve.sh'
if [[ ${1:-} == --start ]]; then
  flock -u 9
  exec "$runtime/serve.sh"
fi
