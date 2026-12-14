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

If the WSL installation requests a Windows restart, restart, then repeat the
same command. The installer never schedules a reboot. It builds the pinned
vLLM/EXL3 image, tests CUDA, and downloads the approximately 100 GB public
checkpoint into WSL's Linux filesystem. No Hugging Face login is required.
Interrupted downloads can be resumed with the same command.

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
(Invoke-RestMethod http://127.0.0.1:8000/v1/models).data.id
~~~

Use `http://127.0.0.1:8000/v1` as the OpenAI-compatible base URL and
`glm-5.3-flash-lala` as the model ID. The installer does not enable startup
at sign-in or expose the endpoint beyond loopback.

The same serving profile ran on a 128 GB Surface Laptop Ultra (RTX Spark N1X),
with 16,384 tokens, one active request, 2 GiB FP8 KV, and text-only input.
The process loaded about 89 GiB of weights and passed streamed chat and a tool
call. Loading took several minutes. That deployment used a prebuilt corrected
ExLlamaV3 extension. This installer builds that extension from the pinned
public ExLlamaV3 source and patch. The Windows checkpoint revision is
`80392e4838ac8a9a43a5cf1eae38aa7904a1d2f7`.

WSL guest RAM is separate from the larger CUDA budget exposed by the Windows
driver. The included vLLM change keeps the CUDA reading under WSL. If the
GPU check reports insufficient free memory, quit other GPU workloads and
retry. If Ubuntu starts without GPU access, verify the Windows driver,
`wsl.exe --list --verbose`, and `/dev/dxg` in Ubuntu. See
[Microsoft's WSL CUDA guide](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl).

The vLLM patch applies to [vLLM 0.32.0](https://github.com/vllm-project/vllm)
under [Apache-2.0](../patches/VLLM-LICENSE). ExLlamaV3 retains its
[upstream license](../patches/EXLLAMAV3-LICENSE).
