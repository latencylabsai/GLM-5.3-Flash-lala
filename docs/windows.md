# Windows on NVIDIA RTX Spark

This setup targets Windows 11 ARM64 and an RTX Spark N1X system with 128 GB
of unified memory. Use the current NVIDIA Windows driver with WSL CUDA support,
and leave about 150 GB of free disk space for the checkpoint, image, and cache.
The installer uses Ubuntu 24.04 ARM64 under WSL2. It installs Docker Engine
and NVIDIA Container Toolkit inside Ubuntu. Keep the PowerShell session open
while serving. With `-Start`, the installer requests that Windows stay awake
until the launcher exits. Plug in the laptop and leave its lid open while
serving. Modern Standby's battery policy and manual sleep can override the
[Windows power request](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-powersetrequest).
Some Modern Standby laptops enter standby when the display turns off,
even with the plugged-in sleep timeout set to **Never**. If that interrupts
serving, set the plugged-in screen timeout to **Never** while using Lala
under **Settings** → **System** → **Power & battery** →
**Screen, sleep, & hibernate timeouts**.

Run this one line in Administrator PowerShell:

~~~powershell
$setup = Join-Path $env:TEMP 'glm-lala-setup.ps1'; Invoke-WebRequest -UseBasicParsing -ErrorAction Stop -Uri 'https://raw.githubusercontent.com/latencylabsai/GLM-5.3-Flash-lala/main/scripts/setup-windows.ps1' -OutFile $setup; powershell.exe -NoProfile -ExecutionPolicy Bypass -File $setup -Start
~~~

From a Git checkout, you can also run
`powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-windows.ps1 -Start`
to use the installer and sources in that checkout.

On a fresh Windows installation, enabling WSL2 may require a restart. After
restarting, rerun the same line to finish setup and start serving. The installer
pulls the pinned [prebuilt vLLM/EXL3 image](https://hub.docker.com/r/latencylabsai/glm-5.3-flash-lala-windows)
(10.39 GB compressed), tests CUDA, and downloads the approximately 100 GB
public checkpoint into WSL's Linux filesystem. Rerun the same command after an
interruption. The installer reuses a cached image and checkpoint.

To use another published image from the same repository, append
`-RuntimeImage docker.io/latencylabsai/glm-5.3-flash-lala-windows@sha256:<digest>` to the
PowerShell command, replacing `<digest>` with the release's full digest.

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

The default Windows profile serves one active text request with a
**262,144-token input-plus-output limit**, 4,096-token prefill batches and a 6 GiB
FP8 KV cache. It uses eager execution with two draft tokens per step from Lala’s
embedded MTP head. Setup derives the draft manifest from the safetensors headers
and installs the EXL3 draft projection loader alongside it. Both are mounted
read-only at launch. The prebuilt Docker image and the checkpoint weights can
be reused. The pinned checkpoint revision is
`80392e4838ac8a9a43a5cf1eae38aa7904a1d2f7`.

vLLM uses 64-token prefix matching and saves recurrent state at shared-prefix
checkpoints. Context can be reused while it remains in the live cache. The first
request after a restart pays the full prefill and may also warm kernels. On
Furiosa, one MTP startup took about 41 minutes because vLLM scanned the shards
twice.

To temporarily serve with the 8 GiB FP8 cache and the single-request
CUDA decode graph, stop the server and use the serial fallback:

~~~powershell
wsl.exe -d Ubuntu-24.04 -u root -- env LALA_MTP=0 /opt/glm-lala-windows/serve.sh
~~~

The Windows GPU initialized a 262,144-token window with MTP enabled. In an
earlier serial-profile capacity test, the same machine generated 32 tokens from
250,000 input tokens in 14 minutes 16 seconds with 2,048-token prefill batches.

WSL guest RAM is separate from the larger CUDA budget exposed by the Windows
driver. The included vLLM change keeps the CUDA reading under WSL. The GPU
check requires at least 100 GiB of free CUDA memory. Quit other GPU
workloads and retry if the check fails. If Ubuntu starts without GPU access, verify the Windows driver,
`wsl.exe --list --verbose`, and `/dev/dxg` in Ubuntu. See
[Microsoft's WSL CUDA guide](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl).

The vLLM patch applies to [vLLM 0.32.0](https://github.com/vllm-project/vllm)
under [Apache-2.0](../patches/VLLM-LICENSE). ExLlamaV3 retains its
[upstream license](../patches/EXLLAMAV3-LICENSE).

## Use Lala in OpenCode

Configure a local OpenAI-compatible provider to use `http://127.0.0.1:8000/v1`
and model ID `glm-5.3-flash-lala`. The benchmark used OpenCode Build on Furiosa,
with tools enabled and automatic session titles disabled. After the first
request, Build reused 5,952 input tokens even when the question changed.

| Test | MTP without shared-prefix checkpoints | MTP with shared-prefix checkpoints |
| --- | ---: | ---: |
| Exact replay | 26.77 s | 3.55 s |
| Changed question, same Build prefix | 26.33 s | 4.53 s |
| File read and follow-up | 56.65 s | 11.21 s |

## Use Lala in VS Code Copilot Chat

With the Lala server running, open desktop VS Code on the same Windows
machine. Enable `chat.agentHost.byokModels.enabled` in VS Code Settings
to use a custom model in a local Copilot session.

1. Press **Ctrl+Shift+P** and run **Chat: Manage Language Models**.
2. Select **Add Models** → **Custom Endpoint**. Name the group **Lala**,
   enter `local` if prompted for an API key, and choose **Chat Completions**.
3. In the `chatLanguageModels.json` file that VS Code opens, replace the
   generated Lala entry with the object below. Keep any existing provider entries.

~~~json
{
  "name": "Lala",
  "vendor": "customendpoint",
  "apiKey": "local",
  "apiType": "chat-completions",
  "models": [
    {
      "id": "glm-5.3-flash-lala",
      "name": "GLM-5.3-Flash-lala",
      "url": "http://127.0.0.1:8000/v1/chat/completions",
      "toolCalling": true,
      "vision": false,
      "maxInputTokens": 253952,
      "maxOutputTokens": 8192
    }
  ]
}
~~~

`local` is a placeholder for the loopback server, which has no API key
configured. The input and output budgets add up to the server's 262,144-token
limit. Select **GLM-5.3-Flash-lala** in a new local Copilot chat. To check
basic connectivity, choose **Ask** and send a short prompt. Set
`toolCalling` to `false` temporarily if you want to test plain chat by itself.
See
[VS Code's custom endpoint guide](https://code.visualstudio.com/docs/agent-customization/model-providers#add-a-custom-endpoint-model).

Copilot sends its own instructions and context with each prompt. On a 128 GB
RTX Spark N1X, an Ask request to reply with `OK` sent 8,574 input tokens and
took 39.7 seconds to the first model token and 40.8 seconds to finish,
measured by Copilot. Comparable Ask requests on the earlier profile took
89.6–97.5 seconds to the first model token. The earlier tuned serial profile decoded at
11.3–12.0 tokens per second in the 8,480-input-token API probes. The server
processes one request at a time.

For clients using the Responses API, set `apiType` to `responses`, use
`http://127.0.0.1:8000/v1/responses`, and set `statefulResponses` to
`false` on the model. This sends conversation history with each request, since
the server runs with response storage disabled.

## Publishing the runtime image

From a release checkout with Python 3 and an ARM64 Docker daemon, build and
push to Docker Hub. Allow at least 50 GB of Docker disk space
for the base image, build, and cache. The build does not use a GPU.

~~~bash
image="docker.io/latencylabsai/glm-5.3-flash-lala-windows:v0.32.0-$(git rev-parse --short=12 HEAD)"
bash scripts/build-windows-image.sh "$image"
docker push "$image"
~~~

Run `docker login` with an account that has push access to the public
`latencylabsai/glm-5.3-flash-lala-windows` repository before publishing.
Verify that a clean ARM64 Docker client can pull the image by digest without
logging in and that the Windows installer starts the API. Update the digest
in `scripts/setup-windows-wsl.sh` for the release. See the
[Docker Hub push guide](https://docs.docker.com/docker-hub/repos/manage/hub-images/push/).
