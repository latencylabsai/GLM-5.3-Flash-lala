"""Reuse a complete pinned download without rehashing every shard on setup reruns."""

import json
from pathlib import Path
import sys

model = Path(sys.argv[1])
try:
    receipt = json.loads((model / "lala-download.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())
    files = {entry["file"]: entry["bytes"] for entry in receipt["verified_files"]}
    valid = (
        receipt["repo"] == "latencylabs/GLM-5.3-Flash-lala"
        and receipt["revision"] == sys.argv[2]
        and receipt["all_selected_files_verified"]
        and not receipt["metadata_only"]
        and set(index["weight_map"].values()) <= files.keys()
        and all((model / name).stat().st_size == size for name, size in files.items())
    )
except (OSError, ValueError, KeyError, TypeError):
    valid = False
sys.exit(0 if valid else 1)
