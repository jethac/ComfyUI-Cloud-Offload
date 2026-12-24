"""Compile-time shardability analysis for Cloud Offload partition subgraphs."""

from __future__ import annotations

import fnmatch
from typing import Any, Iterable, Mapping

try:
    from .node_requirements import is_core_module
except ImportError:
    from node_requirements import is_core_module


PROTOCOL_BRIDGE_CLASSES = frozenset({"CloudPartitionInput", "CloudPartitionOutput"})

AUTO_SAFE_CLASS_PATTERNS = (
    "Empty*LatentImage",
    "KSampler*",
    "SamplerCustom*",
    "RandomNoise",
    "*Guider",
    "VAEDecode*",
    "VAEEncode*",
    "SaveImage",
    "PreviewImage",
    "ImageScale*",
    "LatentUpscale*",
    "CLIPTextEncode*",
    "CheckpointLoaderSimple",
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "LoraLoader*",
    "CloudPartitionInput",
    "CloudPartitionOutput",
    "LatentFromBatch",
)

_UNSAFE_CLASS_SUBSTRINGS = ("video", "multiview", "audio", "temporal")


def _default_node_class_mappings() -> Mapping[str, Any]:
    try:
        import nodes

        return getattr(nodes, "NODE_CLASS_MAPPINGS", {}) or {}
    except ImportError:
        return {}


def _v3_schema(node_cls: Any) -> Any | None:
    define_schema = getattr(node_cls, "define_schema", None)
    if not callable(define_schema):
        return None
    try:
        return define_schema()
    except Exception:
        return None


def _has_input_is_list(node_cls: Any, schema: Any | None) -> bool:
    if bool(getattr(node_cls, "INPUT_IS_LIST", False)):
        return True
    if schema is not None and bool(getattr(schema, "is_input_list", False)):
        return True
    return False


def _has_output_is_list(node_cls: Any, schema: Any | None) -> bool:
    raw = getattr(node_cls, "OUTPUT_IS_LIST", False)
    if isinstance(raw, (list, tuple, set)):
        if any(bool(item) for item in raw):
            return True
    elif bool(raw):
        return True
    if schema is not None:
        for output in getattr(schema, "outputs", None) or ():
            options = getattr(output, "options", None)
            if isinstance(options, dict) and bool(options.get("is_output_list", False)):
                return True
            if bool(getattr(output, "is_output_list", False)):
                return True
    return False


def _is_non_idempotent(node_cls: Any, schema: Any | None) -> bool:
    if bool(getattr(node_cls, "NOT_IDEMPOTENT", False)):
        return True
    if callable(getattr(node_cls, "IS_CHANGED", None)):
        return True
    if callable(getattr(node_cls, "fingerprint_inputs", None)):
        return True
    if schema is not None and bool(getattr(schema, "not_idempotent", False)):
        return True
    return False


def _matches_auto_safe_pattern(class_type: str) -> bool:
    lowered = class_type.lower()
    if any(token in lowered for token in _UNSAFE_CLASS_SUBSTRINGS):
        return False
    return any(fnmatch.fnmatchcase(class_type, pattern) for pattern in AUTO_SAFE_CLASS_PATTERNS)


def _is_core_or_protocol_class(class_type: str, node_cls: Any) -> bool:
    if class_type in PROTOCOL_BRIDGE_CLASSES:
        return True
    rel_module = getattr(node_cls, "RELATIVE_PYTHON_MODULE", None)
    if rel_module is None:
        # Unloaded / unit-test stub classes do not carry RELATIVE_PYTHON_MODULE.
        return True
    return is_core_module(str(rel_module))


def _is_auto_safe_class(class_type: str, node_cls: Any | None) -> bool:
    if class_type in PROTOCOL_BRIDGE_CLASSES:
        return True
    if node_cls is None:
        return False
    if not _is_core_or_protocol_class(class_type, node_cls):
        return False
    return _matches_auto_safe_pattern(class_type)


def analyze_partition_execution_contract(
    prompt: Mapping[str, Any],
    member_ids: Iterable[Any] | None = None,
    *,
    node_class_mappings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect boxed ComfyUI node classes and emit a shardability execution_contract."""
    mappings = (
        node_class_mappings
        if node_class_mappings is not None
        else _default_node_class_mappings()
    )
    prompt_map = prompt if isinstance(prompt, Mapping) else {}
    target_ids = (
        [str(item) for item in member_ids]
        if member_ids is not None
        else [str(key) for key in prompt_map.keys()]
    )

    input_is_list_nodes: list[str] = []
    output_is_list_nodes: list[str] = []
    non_idempotent_nodes: list[str] = []
    non_auto_safe_classes: list[str] = []
    unknown_nodes: list[str] = []
    detected_batch_size = 1
    saw_member = False

    for node_id in target_ids:
        node = prompt_map.get(node_id)
        if not isinstance(node, Mapping):
            continue
        saw_member = True
        class_type = str(node.get("class_type") or "").strip()
        if not class_type:
            unknown_nodes.append(node_id)
            continue

        if fnmatch.fnmatchcase(class_type, "Empty*LatentImage"):
            raw_batch = (node.get("inputs") or {}).get("batch_size")
            if isinstance(raw_batch, int) and not isinstance(raw_batch, bool) and raw_batch >= 1:
                detected_batch_size = max(detected_batch_size, raw_batch)

        if class_type in PROTOCOL_BRIDGE_CLASSES:
            continue

        node_cls = mappings.get(class_type)
        if node_cls is None:
            unknown_nodes.append(node_id)
            if class_type not in non_auto_safe_classes:
                non_auto_safe_classes.append(class_type)
            continue

        schema = _v3_schema(node_cls)
        if _has_input_is_list(node_cls, schema):
            input_is_list_nodes.append(node_id)
        if _has_output_is_list(node_cls, schema):
            output_is_list_nodes.append(node_id)
        if _is_non_idempotent(node_cls, schema):
            non_idempotent_nodes.append(node_id)
        if not _is_auto_safe_class(class_type, node_cls):
            if class_type not in non_auto_safe_classes:
                non_auto_safe_classes.append(class_type)

    execution_list_eligible = len(input_is_list_nodes) == 0
    tensor_batch_auto_safe = (
        saw_member
        and execution_list_eligible
        and len(unknown_nodes) == 0
        and len(non_auto_safe_classes) == 0
    )

    if tensor_batch_auto_safe:
        recommended_sharding_mode = "auto_safe"
    elif execution_list_eligible:
        recommended_sharding_mode = "execution_list_only"
    else:
        recommended_sharding_mode = "off"

    return {
        "input_is_list_nodes": input_is_list_nodes,
        "output_is_list_nodes": output_is_list_nodes,
        "non_idempotent_nodes": non_idempotent_nodes,
        "execution_list_eligible": execution_list_eligible,
        "tensor_batch_auto_safe": tensor_batch_auto_safe,
        "detected_batch_size": detected_batch_size,
        "recommended_sharding_mode": recommended_sharding_mode,
        "non_auto_safe_classes": non_auto_safe_classes,
        "unknown_nodes": unknown_nodes,
    }
