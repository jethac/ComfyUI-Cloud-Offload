"""Bit-exact ComfyUI-isomorphic partition sharding and chunk reassembly."""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import uuid
from typing import Any, Mapping, Sequence

try:
    from .client import CloudOffloadError
    from .partition_protocol import pack_execution_values, unpack_execution_values
    from .shard_analysis import analyze_partition_execution_contract
except ImportError:
    from client import CloudOffloadError
    from partition_protocol import pack_execution_values, unpack_execution_values
    from shard_analysis import analyze_partition_execution_contract


SHARD_MODES = frozenset({"auto_safe", "execution_list_only", "force_batch_dim", "off"})

CONDITIONING_META_ALLOWLIST = frozenset(
    {
        "pooled_output",
        "guidance",
        "area",
        "strength",
        "set_area_to_bounds",
        "conditioning_timestep_range",
    }
)

_LIVE_CONTROL_HOOK_CLASS_NAMES = frozenset(
    {
        "ControlBase",
        "ControlNet",
        "ControlLora",
        "T2IAdapter",
        "HookGroup",
        "Hook",
        "HookKeyframeGroup",
    }
)
_LIVE_CONTROL_HOOK_KEYS = frozenset({"control", "hooks"})


class ShardSlicerError(CloudOffloadError, ValueError):
    """Raised when a partition boundary or sharding parameter is unsafe or invalid."""


def _is_tensor(value: Any) -> bool:
    try:
        import torch

        return isinstance(value, torch.Tensor)
    except ImportError:
        return False


def _is_live_control_or_hook(value: Any) -> bool:
    if value is None:
        return False
    for cls in type(value).__mro__:
        if cls.__name__ in _LIVE_CONTROL_HOOK_CLASS_NAMES:
            return True
    if callable(getattr(value, "get_control", None)) or callable(
        getattr(value, "copy_all", None)
    ):
        return True
    return False


def _slice_tensor_batch(
    tensor: Any, b_start: int, b_count: int, batch_size: int
) -> Any:
    if not _is_tensor(tensor) or tensor.ndim == 0:
        return tensor
    if batch_size <= 1 or b_count >= batch_size:
        return tensor
    dim0 = int(tensor.shape[0])
    if dim0 == batch_size:
        return tensor[b_start : b_start + b_count].clone()
    if dim0 == 1:
        return tensor
    return tensor


def sanitize_conditioning(
    value: Any,
    *,
    residency: str = "cloud",
    b_start: int = 0,
    b_count: int | None = None,
    batch_size: int = 1,
) -> list[Any]:
    """Validate, slice, and sanitize a ComfyUI CONDITIONING boundary value.

    Rejects live ControlBase/HookGroup objects, preserves the outer additive
    term list, slices tensors where ``shape[0] == batch_size`` and broadcasts
    ``shape[0] == 1``, and strictly allowlists ``meta_dict`` keys when crossing
    into ``cloud`` residency.
    """
    if not isinstance(value, (list, tuple)):
        raise ShardSlicerError("CONDITIONING boundary value must be a list of terms")
    normalized_residency = (
        "on-prem" if str(residency or "").strip().lower() == "on-prem" else "cloud"
    )
    allowlist_meta = normalized_residency != "on-prem"
    sanitized_terms: list[Any] = []

    for term in value:
        if not isinstance(term, (list, tuple)) or len(term) < 2:
            raise ShardSlicerError("CONDITIONING term must be [tensor, meta_dict]")
        cond_tensor = term[0]
        meta_dict = term[1]
        if meta_dict is None:
            meta_dict = {}
        if not isinstance(meta_dict, Mapping):
            raise ShardSlicerError("CONDITIONING term metadata must be a dictionary")

        for key, meta_val in meta_dict.items():
            if key in _LIVE_CONTROL_HOOK_KEYS and meta_val is not None:
                raise ShardSlicerError(
                    "Live ControlBase/HookGroup objects cannot cross a cloud boundary; "
                    "Move ControlNetApply inside the Cloud Offload box"
                )
            if _is_live_control_or_hook(meta_val):
                raise ShardSlicerError(
                    "Live ControlBase/HookGroup objects cannot cross a cloud boundary; "
                    "Move ControlNetApply inside the Cloud Offload box"
                )

        if b_count is not None:
            new_cond = _slice_tensor_batch(cond_tensor, b_start, b_count, batch_size)
        else:
            new_cond = cond_tensor

        new_meta: dict[str, Any] = {}
        for key, meta_val in meta_dict.items():
            if allowlist_meta and key not in CONDITIONING_META_ALLOWLIST:
                continue
            if b_count is not None and _is_tensor(meta_val):
                new_meta[str(key)] = _slice_tensor_batch(
                    meta_val, b_start, b_count, batch_size
                )
            else:
                new_meta[str(key)] = copy.deepcopy(meta_val)

        sanitized_terms.append([new_cond, new_meta])

    return sanitized_terms


def _slice_boundary_item(
    value: Any,
    type_name: str,
    *,
    residency: str,
    b_start: int,
    b_count: int,
    batch_size: int,
) -> Any:
    normalized_type = str(type_name or "").strip().upper()
    if normalized_type == "CONDITIONING":
        return sanitize_conditioning(
            value,
            residency=residency,
            b_start=b_start,
            b_count=b_count,
            batch_size=batch_size,
        )
    if normalized_type in {"IMAGE", "MASK"}:
        return _slice_tensor_batch(value, b_start, b_count, batch_size)
    if normalized_type == "LATENT" and isinstance(value, Mapping) and "samples" in value:
        samples = value["samples"]
        sliced = dict(value)
        if _is_tensor(samples) and samples.ndim > 0 and batch_size > 1 and b_count < batch_size:
            dim0 = int(samples.shape[0])
            if dim0 == batch_size:
                sliced["samples"] = samples[b_start : b_start + b_count].clone()
                if "noise_mask" in value and _is_tensor(value["noise_mask"]):
                    mask = value["noise_mask"]
                    if mask.ndim > 0 and int(mask.shape[0]) == batch_size:
                        sliced["noise_mask"] = mask[b_start : b_start + b_count].clone()
                    elif mask.ndim > 0 and int(mask.shape[0]) == 1:
                        sliced["noise_mask"] = mask.clone()
                if isinstance(value.get("batch_index"), (list, tuple)):
                    sliced["batch_index"] = list(
                        value["batch_index"][b_start : b_start + b_count]
                    )
                else:
                    sliced["batch_index"] = list(range(b_start, b_start + b_count))
        return sliced
    return value


def _internal_empty_latent_batches(workflow: Mapping[str, Any]) -> dict[str, int]:
    found: dict[str, int] = {}
    for node_id, node in (workflow or {}).items():
        if not isinstance(node, Mapping):
            continue
        class_type = str(node.get("class_type") or "")
        if fnmatch.fnmatchcase(class_type, "Empty*LatentImage"):
            raw = (node.get("inputs") or {}).get("batch_size")
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
                found[str(node_id)] = raw
    return found


def _boundary_item_batch_size(
    item_values: Mapping[str, Any], input_types: Mapping[str, str]
) -> int:
    sizes: set[int] = set()
    for key, val in item_values.items():
        tname = str(input_types.get(key) or "").strip().upper()
        if tname in {"IMAGE", "MASK"} and _is_tensor(val) and val.ndim > 0:
            dim0 = int(val.shape[0])
            if dim0 > 1:
                sizes.add(dim0)
        elif tname == "LATENT" and isinstance(val, Mapping) and _is_tensor(val.get("samples")):
            dim0 = int(val["samples"].shape[0])
            if dim0 > 1:
                sizes.add(dim0)
        elif tname == "CONDITIONING" and isinstance(val, (list, tuple)):
            for term in val:
                if (
                    isinstance(term, (list, tuple))
                    and len(term) >= 1
                    and _is_tensor(term[0])
                    and term[0].ndim > 0
                ):
                    dim0 = int(term[0].shape[0])
                    if dim0 > 1:
                        sizes.add(dim0)
    if len(sizes) == 1:
        return next(iter(sizes))
    if len(sizes) > 1:
        return 1
    return 1


def _resolve_batch_size_for_item(
    workflow: Mapping[str, Any],
    item_values: Mapping[str, Any],
    input_types: Mapping[str, str],
) -> int:
    internal = {b for b in _internal_empty_latent_batches(workflow).values() if b > 1}
    boundary = _boundary_item_batch_size(item_values, input_types)
    candidates = set(internal)
    if boundary > 1:
        candidates.add(boundary)
    if len(candidates) == 1:
        return next(iter(candidates))
    return 1


def _rewrite_chunk_workflow(
    workflow: Mapping[str, Any],
    *,
    b_start: int,
    b_count: int,
    batch_size: int,
    group_id: str,
    chunk_index: int,
    rewrite_save_image: bool,
) -> dict[str, Any]:
    cloned: dict[str, Any] = copy.deepcopy(dict(workflow))

    if batch_size > 1 and b_count < batch_size:
        empty_nodes = _internal_empty_latent_batches(cloned)
        for empty_id, node_batch in empty_nodes.items():
            if node_batch != batch_size:
                continue
            lfb_id = f"__co_lfb_{empty_id}"
            while lfb_id in cloned:
                lfb_id = f"{lfb_id}_s"
            for other_id, other_node in cloned.items():
                if not isinstance(other_node, dict):
                    continue
                inputs = other_node.get("inputs")
                if not isinstance(inputs, dict):
                    continue
                for input_name, raw_val in list(inputs.items()):
                    if (
                        isinstance(raw_val, list)
                        and len(raw_val) == 2
                        and str(raw_val[0]) == empty_id
                        and raw_val[1] == 0
                    ):
                        inputs[input_name] = [lfb_id, 0]
            cloned[lfb_id] = {
                "class_type": "LatentFromBatch",
                "inputs": {
                    "samples": [empty_id, 0],
                    "batch_index": int(b_start),
                    "length": int(b_count),
                },
            }

    if rewrite_save_image:
        for node in cloned.values():
            if not isinstance(node, dict):
                continue
            if node.get("class_type") == "SaveImage":
                inputs = node.setdefault("inputs", {})
                orig = str(inputs.get("filename_prefix") or "ComfyUI").lstrip("/\\")
                inputs["filename_prefix"] = (
                    f"cloud_offload/{group_id}/item_{chunk_index:04d}_{orig}"
                )

    return cloned


def _fingerprint_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes_sha256__": hashlib.sha256(bytes(value)).hexdigest()}
    if _is_tensor(value):
        from safetensors.torch import save

        raw = save({"t": value.detach().to(device="cpu").contiguous()})
        return {
            "__tensor_sha256__": hashlib.sha256(raw).hexdigest(),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, list):
        return [_fingerprint_value(item) for item in value]
    if isinstance(value, tuple):
        return {"__tuple__": [_fingerprint_value(item) for item in value]}
    if isinstance(value, Mapping):
        return {
            str(k): _fingerprint_value(v)
            for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return repr(value)


def compute_shard_digest(
    workflow: Mapping[str, Any],
    boundary_values: Mapping[str, Any],
    *,
    l_index: int = 0,
    b_start: int = 0,
    b_count: int = 1,
) -> str:
    """Compute a deterministic SHA-256 digest for one shard chunk."""
    canonical = {
        "schema": "comfy.partition.shard.v1",
        "workflow": workflow,
        "boundary_values": _fingerprint_value(boundary_values),
        "l_index": int(l_index),
        "b_start": int(b_start),
        "b_count": int(b_count),
    }
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _input_types_map(partition: Mapping[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for entry in partition.get("inputs") or ():
        if isinstance(entry, Mapping) and entry.get("key"):
            mapping[str(entry["key"])] = str(entry.get("type") or "")
    return mapping


def _unpack_inputs(boundary_values: Mapping[str, Any]) -> dict[str, list[Any]]:
    return {
        str(key): unpack_execution_values(val)
        for key, val in (boundary_values or {}).items()
    }


def _resolve_contract(
    partition: Mapping[str, Any], execution_contract: Mapping[str, Any] | None
) -> Mapping[str, Any]:
    if execution_contract is not None:
        return execution_contract
    if isinstance(partition.get("execution_contract"), Mapping):
        return partition["execution_contract"]
    workflow = partition.get("workflow")
    if isinstance(workflow, Mapping) and workflow:
        return analyze_partition_execution_contract(workflow)
    return {"execution_list_eligible": True, "tensor_batch_auto_safe": False}


def plan_partition_sharding(
    partition: Mapping[str, Any],
    boundary_values: Mapping[str, Any],
    *,
    sharding_mode: str = "auto_safe",
    execution_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute shardable ``work_units`` and detected ``batch_size`` before preflight."""
    mode = str(sharding_mode or "auto_safe").strip() or "auto_safe"
    if mode not in SHARD_MODES:
        raise ShardSlicerError(f"Unsupported sharding_mode: {sharding_mode!r}")
    workflow = partition.get("workflow") or {}
    unpacked = _unpack_inputs(boundary_values)
    input_types = _input_types_map(partition)
    list_len = max((len(items) for items in unpacked.values()), default=1)
    list_len = max(1, list_len)

    contract = _resolve_contract(partition, execution_contract)
    outer_eligible = bool(contract.get("execution_list_eligible", True))
    inner_eligible = mode == "force_batch_dim" or (
        mode == "auto_safe" and bool(contract.get("tensor_batch_auto_safe", False))
    )

    per_item_batches: list[int] = []
    for l_idx in range(list_len):
        item_vals = {
            k: items[l_idx if len(items) > l_idx else -1]
            for k, items in unpacked.items()
            if items
        }
        per_item_batches.append(
            _resolve_batch_size_for_item(workflow, item_vals, input_types)
        )

    detected_batch_size = max(
        [
            int(contract.get("detected_batch_size") or 1),
            *per_item_batches,
        ]
    )

    if mode == "off":
        return {
            "sharding_mode": mode,
            "work_units": 1,
            "batch_size": detected_batch_size,
            "execution_list_length": list_len,
            "outer_sharding": False,
            "inner_sharding": False,
        }

    outer_sharding = outer_eligible and (mode in {"auto_safe", "execution_list_only", "force_batch_dim"})
    if not outer_eligible and list_len > 1:
        # INPUT_IS_LIST = True inside the box cannot be sliced across list items.
        return {
            "sharding_mode": mode,
            "work_units": 1,
            "batch_size": detected_batch_size,
            "execution_list_length": list_len,
            "outer_sharding": False,
            "inner_sharding": False,
        }

    if inner_eligible:
        work_units = sum(per_item_batches)
    else:
        work_units = list_len if outer_sharding else 1

    return {
        "sharding_mode": mode,
        "work_units": max(1, int(work_units)),
        "batch_size": max(1, int(detected_batch_size)),
        "execution_list_length": list_len,
        "outer_sharding": outer_sharding,
        "inner_sharding": inner_eligible,
    }


def slice_partition(
    partition: Mapping[str, Any],
    boundary_values: Mapping[str, Any],
    *,
    sharding_mode: str = "auto_safe",
    execution_contract: Mapping[str, Any] | None = None,
    chunk_size: int = 1,
    group_id: str | None = None,
    residency: str | None = None,
) -> list[dict[str, Any]]:
    """Slice a partition + boundary inputs into deterministic shard chunks."""
    mode = str(sharding_mode or "auto_safe").strip() or "auto_safe"
    if mode not in SHARD_MODES:
        raise ShardSlicerError(f"Unsupported sharding_mode: {sharding_mode!r}")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ShardSlicerError("chunk_size must be an integer >= 1")

    resolved_residency = (
        "on-prem"
        if str(residency or partition.get("residency") or "cloud").strip().lower() == "on-prem"
        else "cloud"
    )
    resolved_group_id = str(group_id or f"grp-{uuid.uuid4().hex[:12]}")
    workflow = partition.get("workflow") or {}
    unpacked = _unpack_inputs(boundary_values)
    input_types = _input_types_map(partition)

    # Validate & sanitize CONDITIONING across all list items upfront (even if unsharded).
    for key, items in unpacked.items():
        if str(input_types.get(key) or "").strip().upper() == "CONDITIONING":
            unpacked[key] = [
                sanitize_conditioning(item, residency=resolved_residency)
                for item in items
            ]

    plan = plan_partition_sharding(
        partition,
        boundary_values,
        sharding_mode=mode,
        execution_contract=execution_contract,
    )
    list_len = plan["execution_list_length"]

    if mode == "off" or (not plan["outer_sharding"] and not plan["inner_sharding"]):
        packed_full = {
            key: pack_execution_values(items) for key, items in unpacked.items()
        }
        chunk_partition = copy.deepcopy(dict(partition))
        digest = compute_shard_digest(chunk_partition.get("workflow") or {}, packed_full)
        return [
            {
                "chunk_index": 0,
                "l_index": 0,
                "b_start": 0,
                "b_count": plan["batch_size"],
                "total_batch_for_l": plan["batch_size"],
                "partition": chunk_partition,
                "boundary_values": packed_full,
                "shard_digest": digest,
            }
        ]

    raw_specs: list[tuple[int, int, int, int, dict[str, Any]]] = []
    for l_idx in range(list_len):
        item_vals = {
            key: items[l_idx if len(items) > l_idx else -1]
            for key, items in unpacked.items()
            if items
        }
        batch_for_l = _resolve_batch_size_for_item(workflow, item_vals, input_types)
        if plan["inner_sharding"] and batch_for_l > 1:
            for b_start in range(0, batch_for_l, chunk_size):
                b_count = min(chunk_size, batch_for_l - b_start)
                raw_specs.append((l_idx, b_start, b_count, batch_for_l, item_vals))
        else:
            raw_specs.append((l_idx, 0, batch_for_l, batch_for_l, item_vals))

    is_multi_chunk = len(raw_specs) > 1
    chunks: list[dict[str, Any]] = []
    for chunk_index, (l_idx, b_start, b_count, batch_for_l, item_vals) in enumerate(
        raw_specs
    ):
        chunk_boundary: dict[str, Any] = {}
        for key, val in item_vals.items():
            tname = input_types.get(key, "")
            sliced_val = _slice_boundary_item(
                val,
                tname,
                residency=resolved_residency,
                b_start=b_start,
                b_count=b_count,
                batch_size=batch_for_l,
            )
            chunk_boundary[key] = pack_execution_values([sliced_val])

        chunk_partition = copy.deepcopy(dict(partition))
        chunk_partition["workflow"] = _rewrite_chunk_workflow(
            workflow,
            b_start=b_start,
            b_count=b_count,
            batch_size=batch_for_l,
            group_id=resolved_group_id,
            chunk_index=chunk_index,
            rewrite_save_image=is_multi_chunk,
        )
        digest = compute_shard_digest(
            chunk_partition["workflow"],
            chunk_boundary,
            l_index=l_idx,
            b_start=b_start,
            b_count=b_count,
        )
        chunks.append(
            {
                "chunk_index": chunk_index,
                "l_index": l_idx,
                "b_start": b_start,
                "b_count": b_count,
                "total_batch_for_l": batch_for_l,
                "partition": chunk_partition,
                "boundary_values": chunk_boundary,
                "shard_digest": digest,
            }
        )
    return chunks


def _merge_batch_items(items: Sequence[Any], type_name: str) -> Any:
    if len(items) == 1:
        return items[0]
    normalized_type = str(type_name or "").strip().upper()
    if all(_is_tensor(item) for item in items):
        import torch

        return torch.cat(list(items), dim=0)
    if normalized_type == "LATENT" and all(
        isinstance(item, Mapping) and _is_tensor(item.get("samples")) for item in items
    ):
        import torch

        merged = dict(items[0])
        merged["samples"] = torch.cat([item["samples"] for item in items], dim=0)
        if all("noise_mask" in item and _is_tensor(item["noise_mask"]) for item in items):
            merged["noise_mask"] = torch.cat(
                [item["noise_mask"] for item in items], dim=0
            )
        if all(isinstance(item.get("batch_index"), (list, tuple)) for item in items):
            combined_idx: list[Any] = []
            for item in items:
                combined_idx.extend(item["batch_index"])
            merged["batch_index"] = combined_idx
        else:
            merged.pop("batch_index", None)
        return merged
    if normalized_type == "CONDITIONING" and all(
        isinstance(item, (list, tuple)) for item in items
    ):
        import torch

        term_count = len(items[0])
        if all(len(item) == term_count for item in items):
            merged_terms = []
            for t_idx in range(term_count):
                first_term = items[0][t_idx]
                tensors = [item[t_idx][0] for item in items]
                meta = copy.deepcopy(first_term[1]) if len(first_term) > 1 else {}
                cat_tensor = (
                    torch.cat(tensors, dim=0)
                    if all(_is_tensor(t) for t in tensors)
                    else tensors[0]
                )
                merged_terms.append([cat_tensor, meta])
            return merged_terms
    return list(items)


def merge_chunk_results(
    partition: Mapping[str, Any],
    chunk_results: Sequence[Mapping[str, Any]],
    chunks_meta: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Merge per-chunk execution results back into exact boundary outputs & files."""
    meta_by_index = {
        int(item["chunk_index"]): item
        for item in (chunks_meta or ())
        if "chunk_index" in item
    }
    ordered_entries: list[tuple[int, int, int, Mapping[str, Any]]] = []
    for fallback_idx, res in enumerate(chunk_results):
        c_idx = int(res.get("chunk_index", fallback_idx))
        meta = meta_by_index.get(c_idx, {})
        l_idx = int(res.get("l_index", meta.get("l_index", 0)))
        b_start = int(res.get("b_start", meta.get("b_start", c_idx)))
        ordered_entries.append((l_idx, b_start, c_idx, res))
    ordered_entries.sort(key=lambda row: (row[0], row[1], row[2]))

    by_l: dict[int, list[Mapping[str, Any]]] = {}
    merged_files: list[dict[str, Any]] = []
    for l_idx, _b_start, _c_idx, res in ordered_entries:
        by_l.setdefault(l_idx, []).append(res)
        for file_item in res.get("files") or ():
            merged_files.append(dict(file_item))

    merged_values: dict[str, Any] = {}
    outputs = partition.get("outputs") or ()
    output_types = {
        str(item["key"]): str(item.get("type") or "")
        for item in outputs
        if isinstance(item, Mapping) and item.get("key")
    }
    all_keys = list(output_types.keys())
    if not all_keys and ordered_entries:
        all_keys = list((ordered_entries[0][3].get("values") or {}).keys())

    for key in all_keys:
        type_name = output_types.get(key, "")
        outer_items: list[Any] = []
        for l_idx in sorted(by_l.keys()):
            l_chunks = by_l[l_idx]
            unpacked_per_chunk = [
                unpack_execution_values((chunk.get("values") or {}).get(key))
                for chunk in l_chunks
                if key in (chunk.get("values") or {})
            ]
            if not unpacked_per_chunk:
                continue
            if len(l_chunks) == 1:
                outer_items.extend(unpacked_per_chunk[0])
            elif any(len(items) != 1 for items in unpacked_per_chunk):
                for items in unpacked_per_chunk:
                    outer_items.extend(items)
            else:
                merged_item = _merge_batch_items(
                    [items[0] for items in unpacked_per_chunk],
                    type_name,
                )
                outer_items.append(merged_item)
        merged_values[key] = pack_execution_values(outer_items)

    return {"values": merged_values, "files": merged_files}
