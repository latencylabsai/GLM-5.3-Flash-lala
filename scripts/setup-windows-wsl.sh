#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
runtime=/opt/glm-lala-windows
image=glm-lala-windows:v0.32.0
model_revision=80392e4838ac8a9a43a5cf1eae38aa7904a1d2f7

start=false
runtime_image=docker.io/latencylabsai/glm-5.3-flash-lala-windows@sha256:e02f7020015a45ec50ba6dff0ca5f1c48352e6a60f910e70be94e6e185df91fd
while [[ $# -gt 0 ]]; do
  case "$1" in
    --start) start=true; shift ;;
    --runtime-image)
      if [[ ! ${2:-} =~ ^docker\.io/latencylabsai/glm-5\.3-flash-lala-windows@sha256:[0-9a-f]{64}$ ]]; then
        echo 'Use the published Docker Hub runtime image with its sha256 digest.' >&2
        exit 2
      fi
      runtime_image=$2
      shift 2
      ;;
    *) echo 'Usage: setup-windows-wsl.sh [--start] [--runtime-image IMAGE@sha256:DIGEST]' >&2; exit 2 ;;
  esac
done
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

if ! docker image inspect "$runtime_image" >/dev/null 2>&1; then
  if (( $(df -PB1 "$runtime" | awk 'NR==2 {print $4}') < 30000000000 )); then
    echo 'Reserve at least 30 GB free in WSL for the runtime image, plus about 100 GB for the checkpoint.' >&2
    exit 1
  fi
  echo 'Downloading the prebuilt Lala runtime image.'
  docker pull --platform linux/arm64 "$runtime_image"
fi
docker run --rm --gpus all --entrypoint python3 "$runtime_image" /opt/lala/cuda-check.py
docker image tag "$runtime_image" "$image"

model="$runtime/model"
if [[ ! -s "$model/lala-download.json" ]] &&
   (( $(df -PB1 "$runtime" | awk 'NR==2 {print $4}') + $(du -sb "$model" 2>/dev/null | cut -f1 || echo 0) < 105000000000 )); then
  echo 'Need about 100 GB for the checkpoint. Free disk space and rerun setup to resume.' >&2
  exit 1
fi
if ! python3 "$root/runtime/windows/check-receipt.py" "$model" "$model_revision"; then
  python3 -m venv "$runtime/download-venv"
  "$runtime/download-venv/bin/python" -m pip install 'huggingface_hub==1.33.0'
  PYTHONPATH="$root" "$runtime/download-venv/bin/python" -m glm_lala.cli \
    download --revision "$model_revision" --output "$model"
fi

echo 'Preparing the embedded MTP head from the cached checkpoint.'
stage=$(mktemp -d "$runtime/.mtp-setup.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
docker run --rm --network none --entrypoint cat "$runtime_image" \
  /usr/local/lib/python3.12/dist-packages/vllm/models/glm5next/common/mtp.py > "$stage/stock-mtp.py"
python3 "$root/runtime/windows/prepare-mtp.py" "$model" "$stage/stock-mtp.py" "$stage"
install -m 755 "$root/runtime/windows/serve.sh" "$stage/serve.sh"
install -d -m 755 "$runtime/mtp"
for file in mtp.py quantization_config.json; do
  chmod 644 "$stage/$file"
  mv -T -- "$stage/$file" "$runtime/mtp/$file"
done
mv -T -- "$stage/serve.sh" "$runtime/serve.sh"
rm -rf -- "$stage"
trap - EXIT

echo 'Setup complete. From Windows, start the server with:'
echo '  wsl.exe -d Ubuntu-24.04 -u root -- /opt/glm-lala-windows/serve.sh'
if "$start"; then
  flock -u 9
  exec "$runtime/serve.sh"
fi
