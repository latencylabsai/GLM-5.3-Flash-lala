# Windows on NVIDIA RTX Spark

This setup targets Windows 11 ARM64 and an RTX Spark N1X system with 128 GB
of unified memory. Use the current NVIDIA Windows driver with WSL CUDA support,
and leave about 150 GB of free disk space for the checkpoint, image, and cache.
The installer uses Ubuntu 24.04 ARM64 under WSL2. It installs Docker Engine
and NVIDIA Container Toolkit inside Ubuntu. Keep the PowerShell session open
while serving.

Run this one line in Administrator PowerShell:

~~~powershell
$setup = Join-Path $env:TEMP 'glm-lala-setup.ps1'; Invoke-WebRequest -UseBasicParsing -ErrorAction Stop -Uri 'https://raw.githubusercontent.com/latencylabsai/GLM-5.3-Flash-lala/main/scripts/setup-windows.ps1' -OutFile $setup; powershell.exe -NoProfile -ExecutionPolicy Bypass -File $setup -Start
~~~

From a Git checkout, you can also run
`powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-windows.ps1 -Start`
to use the installer and sources in that checkout.

On a fresh Windows installation, enabling WSL2 may require a restart. After
restarting, rerun the same line to finish setup and start serving. The installer
builds the pinned vLLM/EXL3 image by default, tests CUDA, and downloads the
approximately 100 GB public checkpoint into WSL's Linux filesystem. No Hugging
Face login is required. Rerun the same command after an interrupted download.

To use a published prebuilt image, append
`-RuntimeImage ghcr.io/latencylabsai/glm-lala-windows@sha256:<digest>` to the
PowerShell command, replacing `<digest>` with the release's full digest.
The installer skips the CUDA extension build and reuses the image on later
runs if Docker already has that digest. It downloads the checkpoint separately.

Omit `-Start` to install without starting the API. To start an existing install,
run:

~~~powershell
wsl.exe -d Ubuntu-24.04 -u root -- /opt/glm-lala-windows/serve.sh
~~~

To stop the server from another PowerShell session, run:

~~~powershell
wsl.exe -d Ubuntu-24.04 -u root -- docker stop glm-lala-windows
~~~

Check it from a second terminal:

~~~powershell
(Invoke-RestMethod http://127.0.0.1:8000/v1/models).data | Select-Object id, max_model_len
~~~

Use `http://127.0.0.1:8000/v1` as the OpenAI-compatible base URL and
`glm-5.3-flash-lala` as the model ID. The installer does not enable startup
at sign-in or expose the endpoint beyond loopback.

The Windows profile supports **262,144 tokens per request**, including input and
output. It serves one active request with an 8 GiB FP8 KV cache, text input,
and no MTP. Allow several minutes for the model to load. The Windows checkpoint
revision is `80392e4838ac8a9a43a5cf1eae38aa7904a1d2f7`.

On a 128 GB Surface Laptop Ultra with RTX Spark N1X, vLLM reported a
262,144-token limit and 824,794 tokens of aggregate KV cache capacity. A
request through `/v1/completions` consumed **250,000 input tokens** and generated
**32 output tokens** in about **28 minutes 35 seconds**. A short chat request
completed afterward. The long request repeated a public text fixture and
checks context capacity and generation, not retrieval quality.

WSL guest RAM is separate from the larger CUDA budget exposed by the Windows
driver. The included vLLM change keeps the CUDA reading under WSL. The GPU
check requires at least 100 GiB of free CUDA memory. Quit other GPU
workloads and retry if the check fails. If Ubuntu starts without GPU access, verify the Windows driver,
`wsl.exe --list --verbose`, and `/dev/dxg` in Ubuntu. See
[Microsoft's WSL CUDA guide](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl).

The vLLM patch applies to [vLLM 0.32.0](https://github.com/vllm-project/vllm)
under [Apache-2.0](../patches/VLLM-LICENSE). ExLlamaV3 retains its
[upstream license](../patches/EXLLAMAV3-LICENSE).

## Publishing the runtime image

From a release checkout with Python 3 and an ARM64 Docker daemon, build and
push to GitHub Container Registry. Allow at least 50 GB of Docker disk space
for the base image, build, and cache. The build does not use a GPU.

~~~bash
image="ghcr.io/latencylabsai/glm-lala-windows:v0.32.0-$(git rev-parse --short=12 HEAD)"
bash scripts/build-windows-image.sh "$image"
docker push "$image"
~~~

Authenticate Docker to GHCR with an account authorized to publish packages for
the organization. Make the package public after its first push, then verify
that a clean ARM64 Docker client can pull it by digest without logging in and
that the Windows installer starts the API. Record the verified digest in the
Windows release instructions. See [GitHub's container registry guide](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).
