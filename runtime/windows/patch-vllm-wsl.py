"""Keep CUDA's memory reading for WSL while preserving vLLM's native UMA path."""

from pathlib import Path

path = Path("/usr/local/lib/python3.12/dist-packages/vllm/utils/mem_utils.py")
source = path.read_text()
original = "        if current_platform.is_integrated_gpu(device.index):\n"
if source.count(original) != 1 or source.count("import gc\n") != 1:
    raise SystemExit("Unexpected memory profiler in the pinned vLLM image")
source = source.replace("import gc\n", "import gc\nimport os\n")
source = source.replace(
    original,
    '        # WSL CUDA can use Windows memory outside the Linux guest.\n'
    '        if (current_platform.is_integrated_gpu(device.index)\n'
    '                and "microsoft" not in os.uname().release.lower()):\n',
)
compile(source, str(path), "exec")
path.write_text(source)
