"""V3 dynamic bridge nodes for transparent Cloud Offload graph partitions."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from comfy_api.latest import ComfyExtension, io

try:
    from .client import CloudMeshArtifact, CloudOffloadError, _file_3d_glb, client, restore_partition_files
    from .confirmation import ConfirmationError, confirmation_broker
    from .partition_protocol import (
        ARTIFACT_MARKER,
        dump_bundle,
        load_bundle,
        pack_execution_values,
        unpack_execution_values,
        validate_boundary_type,
    )
except ImportError:
    from client import CloudMeshArtifact, CloudOffloadError, _file_3d_glb, client, restore_partition_files
    from confirmation import ConfirmationError, confirmation_broker
    from partition_protocol import ARTIFACT_MARKER, dump_bundle, load_bundle, pack_execution_values, unpack_execution_values, validate_boundary_type


PartitionResult = io.Custom("CLOUD_PARTITION_RESULT")


def _restore_file_artifact(value: Any, type_name: str) -> Any:
    if not isinstance(value, dict) or ARTIFACT_MARKER not in value:
        return value
    artifact_type = value.get(ARTIFACT_MARKER)
    normalized_type = str(type_name or "").upper()
    if artifact_type == "cloud_mesh" and normalized_type != "CLOUD_MESH":
        raise CloudOffloadError("Cloud partition returned a mesh for an incompatible socket")
    if artifact_type == "file_3d" and not normalized_type.startswith("FILE_3D"):
        raise CloudOffloadError("Cloud partition returned a 3D file for an incompatible socket")
    file_format = str(value.get("format") or "glb").lower()
    output_dir = Path(tempfile.gettempdir()) / "comfyui-cloud-offload" / "partitions"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{uuid.uuid4().hex}.{file_format}"
    path.write_bytes(bytes(value.get("data") or b""))
    if artifact_type == "cloud_mesh":
        return CloudMeshArtifact(path, value.get("metadata") or {})
    return _file_3d_glb(path)


def _partition_path(value: str, *, must_exist: bool) -> Path:
    root = Path(os.environ.get("COMFY_PARTITION_ROOT", "")).resolve()
    if not str(root) or str(root) == str(Path(".").resolve()):
        raise CloudOffloadError("COMFY_PARTITION_ROOT is not configured for partition bridge nodes")
    path = Path(value).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise CloudOffloadError("Partition artifact path escapes COMFY_PARTITION_ROOT") from exc
    if must_exist and not path.is_file():
        raise CloudOffloadError(f"Partition input artifact does not exist: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _single_control(values: list[Any], name: str) -> Any:
    if not isinstance(values, list) or len(values) != 1:
        raise ValueError(f"Partition control {name} must contain exactly one value")
    return values[0]


def _optional_single_control(values: Any, name: str, default: Any) -> Any:
    if values is None:
        return default
    if isinstance(values, list):
        return _single_control(values, name)
    return values


def _glob_match(pattern: str, value: str) -> bool:
    """Case-insensitive fnmatch-style glob matching JS globMatch (* and ? only)."""
    escaped = re.escape(str(pattern)).replace(r"\*", ".*").replace(r"\?", ".")
    return re.fullmatch(escaped, str(value), flags=re.IGNORECASE | re.DOTALL) is not None


def _normalize_on_prem_patterns(entries: Any) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for entry in entries or []:
        if isinstance(entry, str):
            pattern = entry.strip()
            if pattern:
                normalized.append({"pattern": pattern, "scope": "derived"})
        elif isinstance(entry, dict):
            pattern = str(entry.get("pattern") or "").strip()
            if pattern:
                scope = "weights" if entry.get("scope") == "weights" else "derived"
                normalized.append({"pattern": pattern, "scope": scope})
    return normalized


def _extract_boundary_taint(boundary_values: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    for key, raw_value in (boundary_values or {}).items():
        items = raw_value if isinstance(raw_value, (list, tuple)) else [raw_value]
        for item in items:
            if not isinstance(item, dict):
                continue
            taint = item.get("taint")
            residency = str(item.get("residency") or "").strip().lower()
            taint_scope = str(item.get("taint_scope") or "").strip().lower()
            if item.get("tainted") is True:
                if isinstance(taint, dict) and str(taint.get("scope") or "").lower() == "weights":
                    continue
                reasons.append(f"incoming PartitionResult on {key} is tainted")
                continue
            if isinstance(taint, dict):
                if (
                    str(taint.get("residency") or "").strip().lower() == "on-prem"
                    and str(taint.get("scope") or "").strip().lower() != "weights"
                ):
                    reasons.append(f"incoming PartitionResult on {key} carries on-prem derived taint")
                    continue
            if residency == "on-prem" and taint_scope != "weights":
                reasons.append(f"incoming PartitionResult on {key} has residency='on-prem'")
    return reasons


def taint_guard(
    partition: dict[str, Any],
    provider: str,
    boundary_values: dict[str, Any] | None = None,
    *,
    on_prem_assets: Any = (),
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Fail-closed Python residency guard run before any upload/preflight/submit.

    Closes raw ``POST /prompt`` API bypasses by re-evaluating ``on_prem_assets``
    patterns, explicit ``residency`` / ``routing_mode``, and incoming
    ``PartitionResult`` taint metadata locally before any network upload occurs.
    """
    patterns = _normalize_on_prem_patterns(on_prem_assets)
    reasons: list[str] = []
    has_derived_taint = False

    explicit_residency = str(partition.get("residency") or "").strip().lower()
    routing_mode = str(partition.get("routing_mode") or "").strip().lower()
    if explicit_residency == "on-prem":
        reasons.append("partition explicitly declares residency='on-prem'")
        has_derived_taint = True
    if routing_mode == "on_prem_only":
        reasons.append("partition declares routing_mode='on_prem_only'")
    if partition.get("tainted"):
        reasons.append("partition is marked tainted")
        has_derived_taint = True

    boundary_reasons = _extract_boundary_taint(boundary_values or {})
    if boundary_reasons:
        reasons.extend(boundary_reasons)
        has_derived_taint = True

    workflow = partition.get("workflow") or {}
    if isinstance(workflow, dict) and patterns:
        for node_id, node in workflow.items():
            if not isinstance(node, dict):
                continue
            for input_name, value in (node.get("inputs") or {}).items():
                if not isinstance(value, str):
                    continue
                hit = next((entry for entry in patterns if _glob_match(entry["pattern"], value)), None)
                if hit is not None:
                    reasons.append(
                        f"workflow node {node_id}.{input_name} references on-prem asset {value!r}"
                    )
                    if hit["scope"] != "weights":
                        has_derived_taint = True

    for asset in partition.get("assets") or []:
        if not isinstance(asset, dict):
            continue
        filename = str(asset.get("filename") or "")
        if not filename:
            continue
        hit = next((entry for entry in patterns if _glob_match(entry["pattern"], filename)), None)
        if hit is not None:
            reasons.append(f"declared asset {filename!r} matches on-prem policy")
            if hit["scope"] != "weights":
                has_derived_taint = True

    is_tainted = bool(reasons)
    raw_provider = str(provider or "auto").strip() or "auto"
    normalized_provider = raw_provider.lower()
    if is_tainted and normalized_provider not in {"auto", "fleet"}:
        detail = "; ".join(dict.fromkeys(reasons))
        raise CloudOffloadError(
            f"Refusing to send on-prem partition to cloud provider {raw_provider!r}: {detail}. "
            "Switch to On-Prem Fleet ('fleet') or 'auto'."
        )

    updated_partition = dict(partition)
    effective_provider = raw_provider
    if is_tainted:
        updated_partition["residency"] = "on-prem"
        if normalized_provider == "auto":
            effective_provider = "fleet"

    return (
        updated_partition,
        effective_provider,
        {
            "tainted": is_tainted,
            "derived": has_derived_taint,
            "reasons": list(dict.fromkeys(reasons)),
        },
    )


class CloudPartitionGateway(io.ComfyNode):
    """Invisible local proxy that pauses execution while a cloud subgraph runs."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CloudPartitionGateway",
            display_name="Cloud Offload Partition Gateway",
            category="Cloud Offload/Internal",
            description="Compiler-generated asynchronous Cloud Offload gateway.",
            inputs=[
                io.String.Input("partition_json", multiline=True),
                io.Combo.Input("provider", options=["auto", "fleet", "runpod", "vast.ai"], default="auto"),
                io.Int.Input("timeout_seconds", default=3600, min=1, max=86400),
                io.Combo.Input(
                    "routing_mode",
                    options=["auto", "on_prem_only", "cloud_cheapest", "cloud_fastest"],
                    default="auto",
                    optional=True,
                ),
                io.Combo.Input(
                    "sharding_mode",
                    options=["auto_safe", "execution_list_only", "force_batch_dim", "off"],
                    default="auto_safe",
                    optional=True,
                ),
                io.Int.Input("max_slots", default=1, min=1, max=16, optional=True),
                io.Combo.Input(
                    "idle_ttl_seconds",
                    options=[0, 300, 900, 1800],
                    default=0,
                    optional=True,
                ),
            ],
            outputs=[PartitionResult.Output(display_name="partition result")],
            accept_all_inputs=True,
            is_input_list=True,
            is_output_node=True,
            is_dev_only=True,
            not_idempotent=True,
        )

    @classmethod
    async def execute(
        cls,
        partition_json: str,
        provider: str = "auto",
        timeout_seconds: int = 3600,
        routing_mode: Any = "auto",
        sharding_mode: Any = "auto_safe",
        max_slots: Any = 1,
        idle_ttl_seconds: Any = 0,
        **boundary_values: Any,
    ) -> io.NodeOutput:
        partition_json = _single_control(partition_json, "partition_json")
        provider = _single_control(provider, "provider")
        timeout_seconds = _single_control(timeout_seconds, "timeout_seconds")
        routing_mode = str(_optional_single_control(routing_mode, "routing_mode", "auto") or "auto")
        sharding_mode = str(_optional_single_control(sharding_mode, "sharding_mode", "auto_safe") or "auto_safe")
        max_slots = max(1, min(16, int(_optional_single_control(max_slots, "max_slots", 1))))
        idle_ttl_seconds = int(_optional_single_control(idle_ttl_seconds, "idle_ttl_seconds", 0))
        try:
            partition = json.loads(partition_json)
        except json.JSONDecodeError as exc:
            raise CloudOffloadError(f"Compiled partition JSON is invalid: {exc}") from exc
        if partition.get("schema") != "comfy.partition.job.v1":
            raise CloudOffloadError("Unsupported compiled partition schema")

        if str(partition.get("routing_mode") or "").strip().lower() == "on_prem_only":
            routing_mode = "on_prem_only"
        elif routing_mode == "on_prem_only":
            partition = {**partition, "routing_mode": "on_prem_only"}

        try:
            config_payload = await asyncio.to_thread(client.get_config)
        except Exception as exc:
            raise CloudOffloadError(
                f"Cloud Offload cannot verify on-prem residency policy from coordinator: {exc}"
            ) from exc
        if not isinstance(config_payload, dict):
            raise CloudOffloadError("Invalid coordinator config response for on-prem residency check")
        cloud_cfg = config_payload.get("cloud") if isinstance(config_payload.get("cloud"), dict) else config_payload
        on_prem_assets = cloud_cfg.get("on_prem_assets")
        if on_prem_assets is not None and not isinstance(on_prem_assets, list):
            raise CloudOffloadError("Invalid on_prem_assets policy in coordinator config")

        partition, effective_provider, taint_info = taint_guard(
            partition,
            provider,
            boundary_values,
            on_prem_assets=on_prem_assets or [],
        )
        inputs = {key: pack_execution_values(value) for key, value in boundary_values.items() if key.startswith("input_")}

        try:
            from comfy.utils import ProgressBar
            from server import PromptServer
        except ImportError:  # pragma: no cover - only possible outside ComfyUI
            ProgressBar = None
            PromptServer = None
        progress_bar = ProgressBar(100) if ProgressBar is not None else None

        def report(event: dict[str, Any]) -> None:
            overall = event.get("overall_progress")
            if progress_bar is not None and overall is not None:
                progress_bar.update_absolute(max(0, min(100, int(overall))), 100)
            if PromptServer is not None:
                server = PromptServer.instance
                server.send_sync(
                    "comfy.partition.progress",
                    {
                        "partition_id": partition.get("partition_id"),
                        "event": event,
                    },
                    server.client_id,
                )

        cancellation_event = threading.Event()

        def confirm_rental(report: dict[str, Any]) -> dict[str, Any]:
            if PromptServer is None:
                raise CloudOffloadError(
                    "Rental confirmation requires an active ComfyUI browser"
                )
            confirmation_id = confirmation_broker.open(
                report, str(partition.get("partition_id") or "")
            )
            server = PromptServer.instance
            try:
                server.send_sync(
                    "cloud_offload.confirmation",
                    {
                        "confirmation_id": confirmation_id,
                        "partition_id": partition.get("partition_id"),
                        "report": report,
                    },
                    server.client_id,
                )
                return confirmation_broker.wait(
                    confirmation_id,
                    cancellation_event=cancellation_event,
                    timeout_seconds=300,
                )
            except ConfirmationError as exc:
                raise CloudOffloadError(str(exc)) from exc
            finally:
                confirmation_broker.discard(confirmation_id)

        try:
            result = await asyncio.to_thread(
                client.run_comfyui_partition,
                partition,
                inputs,
                provider=effective_provider,
                timeout_seconds=int(timeout_seconds),
                routing_mode=routing_mode,
                sharding_mode=sharding_mode,
                max_slots=max_slots,
                idle_ttl_seconds=idle_ttl_seconds,
                progress_callback=report,
                cancellation_event=cancellation_event,
                confirmation_callback=confirm_rental,
            )
        except asyncio.CancelledError:
            cancellation_event.set()
            report(
                {
                    "type": "partition_cancelled",
                    "overall_progress": 100,
                    "error": "Cloud partition was cancelled",
                }
            )
            raise
        except Exception as exc:
            report(
                {
                    "type": "partition_failed",
                    "overall_progress": 100,
                    "error": str(exc),
                }
            )
            raise
        report(
            {
                "type": "partition_completed",
                "overall_progress": 100,
                "job_id": result.get("job_id"),
            }
        )
        if taint_info["tainted"]:
            result = dict(result)
            result.setdefault("residency", "on-prem")
            result.setdefault("tainted", True)
            result.setdefault(
                "taint",
                {
                    "residency": "on-prem",
                    "scope": "derived" if taint_info["derived"] else "weights",
                    "reasons": taint_info["reasons"],
                },
            )
        ui = restore_partition_files(result) if result.get("files") else {}
        return io.NodeOutput(result, ui=ui)


class CloudPartitionExtract(io.ComfyNode):
    """Restore one ordinary Comfy value from an opaque partition result."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CloudPartitionExtract",
            display_name="Cloud Offload Partition Output",
            category="Cloud Offload/Internal",
            inputs=[
                PartitionResult.Input("result"),
                io.String.Input("boundary_key"),
                io.String.Input("type_name"),
            ],
            outputs=[io.AnyType.Output(display_name="value", is_output_list=True)],
            is_dev_only=True,
        )

    @classmethod
    def execute(cls, result: dict[str, Any], boundary_key: str, type_name: str) -> io.NodeOutput:
        validate_boundary_type(type_name)
        values = result.get("values") or {}
        if boundary_key not in values:
            raise CloudOffloadError(f"Cloud partition returned no output for {boundary_key}")
        return io.NodeOutput([_restore_file_artifact(value, type_name)
                              for value in unpack_execution_values(values[boundary_key])])


class CloudPartitionInput(io.ComfyNode):
    """Runner-only bridge that restores an uploaded boundary value."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CloudPartitionInput",
            display_name="Cloud Partition Input",
            category="Cloud Offload/Internal",
            inputs=[
                io.String.Input("boundary_key"),
                io.String.Input("artifact_path"),
                io.String.Input("type_name"),
            ],
            outputs=[io.AnyType.Output(display_name="value", is_output_list=True)],
            is_dev_only=True,
        )

    @classmethod
    def execute(cls, boundary_key: str, artifact_path: str, type_name: str) -> io.NodeOutput:
        validate_boundary_type(type_name)
        return io.NodeOutput(unpack_execution_values(load_bundle(_partition_path(artifact_path, must_exist=True))))


class CloudPartitionOutput(io.ComfyNode):
    """Runner-only output node that writes a safe typed boundary bundle."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CloudPartitionOutput",
            display_name="Cloud Partition Output",
            category="Cloud Offload/Internal",
            inputs=[
                io.AnyType.Input("value"),
                io.String.Input("boundary_key"),
                io.String.Input("output_path"),
                io.String.Input("type_name"),
            ],
            outputs=[],
            is_input_list=True,
            is_output_node=True,
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls, value: Any, boundary_key: str, output_path: str, type_name: str
    ) -> io.NodeOutput:
        boundary_key = _single_control(boundary_key, "boundary_key")
        output_path = _single_control(output_path, "output_path")
        type_name = _single_control(type_name, "type_name")
        validate_boundary_type(type_name)
        path = _partition_path(output_path, must_exist=False)
        metadata = dump_bundle(pack_execution_values(value), path)
        return io.NodeOutput(
            ui={
                "comfy_partition_artifacts": [
                    {"boundary_key": boundary_key, "path": str(path), **metadata}
                ]
            }
        )


class CloudPartitionExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            CloudPartitionGateway,
            CloudPartitionExtract,
            CloudPartitionInput,
            CloudPartitionOutput,
        ]
