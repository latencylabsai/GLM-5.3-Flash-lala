"""Apply a measured static expert permutation before EXL3 weights load."""

import functools
import hashlib
import os
import pathlib

import checkpoint
import torch
import yaml

_RECEIPTS = {}


@functools.lru_cache(maxsize=1)
def read_plan(path):
    """Bind one immutable placement plan to its file digest."""
    data = pathlib.Path(path).read_bytes()
    plan = yaml.safe_load(data)
    if plan.get("schema_version") != 1 or plan.get("ep_size") != 8:
        raise ValueError("The static EXL3 placement plan requires EP8")
    return plan, hashlib.sha256(data).hexdigest()


def validate_assignments(assignments, count, size):
    """Require each global expert once and preserve every local count."""
    if len(assignments) != size:
        raise ValueError("The static placement rank count differs")
    expected = [
        count // size + int(rank < count % size) for rank in range(size)
    ]
    if [len(ids) for ids in assignments] != expected:
        raise ValueError("The static placement local counts differ")
    flattened = [expert for ids in assignments for expert in ids]
    if any(
        not isinstance(expert, int) or isinstance(expert, bool)
        for expert in flattened
    ):
        raise ValueError("The static placement requires integer expert IDs")
    if sorted(flattened) != list(range(count)):
        raise ValueError("The static placement must contain each expert once")


def apply(layer):
    """Replace only the canonical maps before the expert partition exists."""
    path = os.environ.get("EXL3_EP_PLACEMENT_PLAN")
    if not path:
        return
    parallel = layer.moe_config.moe_parallel_config
    manager = layer.expert_map_manager
    if (
        not parallel.use_ep
        or parallel.ep_size != 8
        or parallel.tp_size != 1
        or any(
            getattr(parallel, name, 1) != 1
            for name in ("dp_size", "pcp_size", "sp_size")
        )
        or getattr(parallel, "enable_eplb", False)
        or parallel.use_all2all_kernels
        or manager.routing_tables is not None
        or manager.expert_mask is not None
    ):
        raise ValueError("The static EXL3 map requires plain EP8 with DP1")
    plan, digest = read_plan(path)
    source = checkpoint.checkpoint_names(
        layer.layer_name.removesuffix(".routed_experts")
    )[0]
    entry = plan["layers"][source]
    assignments = entry["assignments"]
    validate_assignments(
        assignments, layer.global_num_experts, parallel.ep_size
    )
    selected = assignments[parallel.ep_rank]
    if len(selected) != layer.local_num_experts:
        raise ValueError("The static EXL3 map changes the local expert count")
    canonical = layer._expert_map  # pylint: disable=protected-access
    mapping = torch.full_like(canonical, -1)
    ids = torch.tensor(selected, dtype=torch.long, device=canonical.device)
    mapping[ids] = torch.arange(
        len(selected), dtype=mapping.dtype, device=mapping.device
    )
    with torch.no_grad():
        canonical.copy_(mapping)
        if manager.expert_map is not canonical:
            manager.expert_map.copy_(mapping)
    _RECEIPTS[source] = {
        "source": source,
        "requested_base_strategy": layer.expert_placement_strategy,
        "override": "static_route_frequency",
        "plan_path": path,
        "plan_sha256": digest,
        "ep_rank": parallel.ep_rank,
        "ep_size": parallel.ep_size,
        "global_experts": layer.global_num_experts,
        "local_experts": len(selected),
        "global_ids": selected,
        "added_weight_bytes": 0,
    }


def receipts():
    """Return the actual startup maps for the final idle-worker receipt."""
    return [_RECEIPTS[key] for key in sorted(_RECEIPTS)]
