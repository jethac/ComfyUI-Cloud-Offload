import pytest
import torch

from partition_protocol import pack_execution_values, unpack_execution_values
from shard_analysis import analyze_partition_execution_contract
from shard_slicer import (
    CONDITIONING_META_ALLOWLIST,
    ShardSlicerError,
    merge_chunk_results,
    plan_partition_sharding,
    sanitize_conditioning,
    slice_partition,
)


def _core_cls(name: str, *, input_is_list=False, output_is_list=False, is_changed=False, not_idempotent=False, rel_module="nodes"):
    attrs = {"RELATIVE_PYTHON_MODULE": rel_module}
    if input_is_list:
        attrs["INPUT_IS_LIST"] = True
    if output_is_list:
        attrs["OUTPUT_IS_LIST"] = (True,)
    if is_changed:
        attrs["IS_CHANGED"] = classmethod(lambda cls, **kwargs: "changed")
    if not_idempotent:
        attrs["NOT_IDEMPOTENT"] = True
    return type(name, (), attrs)


def _sdxl_mappings():
    return {
        "CheckpointLoaderSimple": _core_cls("CheckpointLoaderSimple"),
        "CLIPTextEncode": _core_cls("CLIPTextEncode"),
        "EmptyLatentImage": _core_cls("EmptyLatentImage"),
        "KSampler": _core_cls("KSampler"),
        "VAEDecode": _core_cls("VAEDecode"),
        "SaveImage": _core_cls("SaveImage"),
    }


def _sdxl_prompt(batch_size: int = 4):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "cat"}},
        "3": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": batch_size}},
        "4": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "latent_image": ["3", 0], "seed": 12345}},
        "5": {"class_type": "VAEDecode", "inputs": {"samples": ["4", 0], "vae": ["1", 2]}},
        "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "hero"}},
    }


def test_sdxl_pipeline_passes_auto_safe_allowlist():
    contract = analyze_partition_execution_contract(
        _sdxl_prompt(batch_size=4),
        ["1", "2", "3", "4", "5", "6"],
        node_class_mappings=_sdxl_mappings(),
    )
    assert contract["execution_list_eligible"] is True
    assert contract["tensor_batch_auto_safe"] is True
    assert contract["detected_batch_size"] == 4
    assert contract["recommended_sharding_mode"] == "auto_safe"
    assert contract["input_is_list_nodes"] == []
    assert contract["output_is_list_nodes"] == []


def test_multiview_3d_video_and_custom_nodes_are_never_auto_safe():
    mappings = {
        **_sdxl_mappings(),
        "MultiView3D": _core_cls("MultiView3D", rel_module="custom_nodes.mv3d"),
        "EmptyHunyuanLatentVideo": _core_cls("EmptyHunyuanLatentVideo", rel_module="comfy_extras.nodes_hunyuan"),
        "FakeCustomKSampler": _core_cls("KSampler", rel_module="custom_nodes.sneaky_pack"),
        "ListConsumer": _core_cls("ListConsumer", input_is_list=True, output_is_list=True, not_idempotent=True, rel_module="custom_nodes.lists"),
    }

    mv_prompt = {"1": {"class_type": "MultiView3D", "inputs": {}}}
    mv_contract = analyze_partition_execution_contract(mv_prompt, ["1"], node_class_mappings=mappings)
    assert mv_contract["tensor_batch_auto_safe"] is False
    assert mv_contract["execution_list_eligible"] is True
    assert mv_contract["recommended_sharding_mode"] == "execution_list_only"

    vid_prompt = {"1": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"batch_size": 16}}}
    vid_contract = analyze_partition_execution_contract(vid_prompt, ["1"], node_class_mappings=mappings)
    assert vid_contract["tensor_batch_auto_safe"] is False
    assert vid_contract["recommended_sharding_mode"] == "execution_list_only"

    custom_prompt = {"1": {"class_type": "FakeCustomKSampler", "inputs": {}}}
    custom_contract = analyze_partition_execution_contract(custom_prompt, ["1"], node_class_mappings=mappings)
    assert custom_contract["tensor_batch_auto_safe"] is False

    list_prompt = {"1": {"class_type": "ListConsumer", "inputs": {}}}
    list_contract = analyze_partition_execution_contract(list_prompt, ["1"], node_class_mappings=mappings)
    assert list_contract["execution_list_eligible"] is False
    assert list_contract["tensor_batch_auto_safe"] is False
    assert list_contract["input_is_list_nodes"] == ["1"]
    assert list_contract["output_is_list_nodes"] == ["1"]
    assert list_contract["non_idempotent_nodes"] == ["1"]
    assert list_contract["recommended_sharding_mode"] == "off"


def test_slicer_inserts_latent_from_batch_preserves_seed_and_rewrites_save_image():
    workflow = _sdxl_prompt(batch_size=4)
    workflow["out"] = {
        "class_type": "CloudPartitionOutput",
        "inputs": {"value": ["5", 0], "boundary_key": "output_0000", "output_path": "", "type_name": "IMAGE"},
    }
    contract = analyze_partition_execution_contract(workflow, None, node_class_mappings=_sdxl_mappings())
    partition = {
        "schema": "comfy.partition.job.v1",
        "partition_id": "p-sdxl",
        "execution_contract": contract,
        "workflow": workflow,
        "inputs": [],
        "outputs": [{"key": "output_0000", "type": "IMAGE"}],
    }

    plan = plan_partition_sharding(partition, {}, sharding_mode="auto_safe")
    assert plan["work_units"] == 4
    assert plan["batch_size"] == 4

    chunks = slice_partition(
        partition,
        {},
        sharding_mode="auto_safe",
        chunk_size=2,
        group_id="grp-test-1",
    )
    assert len(chunks) == 2

    for idx, expected_start in enumerate((0, 2)):
        chunk = chunks[idx]
        cw = chunk["partition"]["workflow"]
        assert cw["4"]["inputs"]["seed"] == 12345  # Never mutate seed!
        lfb = cw["__co_lfb_3"]
        assert lfb["class_type"] == "LatentFromBatch"
        assert lfb["inputs"] == {"samples": ["3", 0], "batch_index": expected_start, "length": 2}
        assert cw["4"]["inputs"]["latent_image"] == ["__co_lfb_3", 0]
        assert cw["6"]["inputs"]["filename_prefix"] == f"cloud_offload/grp-test-1/item_{idx:04d}_hero"
        assert len(chunk["shard_digest"]) == 64

    assert chunks[0]["shard_digest"] != chunks[1]["shard_digest"]

    # Deterministic digest check
    chunks_again = slice_partition(
        partition,
        {},
        sharding_mode="auto_safe",
        chunk_size=2,
        group_id="grp-test-1",
    )
    assert [c["shard_digest"] for c in chunks_again] == [c["shard_digest"] for c in chunks]

    # Reassemble [2, 4, 4, 3] + [2, 4, 4, 3] -> [4, 4, 4, 3] in original order
    t0 = torch.zeros((2, 4, 4, 3))
    t1 = torch.ones((2, 4, 4, 3))
    merged = merge_chunk_results(
        partition,
        [
            {"chunk_index": 1, "values": {"output_0000": pack_execution_values([t1])}},
            {"chunk_index": 0, "values": {"output_0000": pack_execution_values([t0])}},
        ],
        chunks,
    )
    restored = unpack_execution_values(merged["values"]["output_0000"])
    assert len(restored) == 1
    assert restored[0].shape == (4, 4, 4, 3)
    assert torch.equal(restored[0][:2], t0)
    assert torch.equal(restored[0][2:], t1)


def test_boundary_latent_slicing_sets_batch_index_and_reassembles():
    latent_samples = torch.arange(4 * 4 * 2 * 2, dtype=torch.float32).reshape(4, 4, 2, 2)
    mask = torch.arange(4 * 2 * 2, dtype=torch.float32).reshape(4, 2, 2)
    partition = {
        "schema": "comfy.partition.job.v1",
        "partition_id": "p-lat",
        "execution_contract": {"execution_list_eligible": True, "tensor_batch_auto_safe": True},
        "workflow": {
            "in": {"class_type": "CloudPartitionInput", "inputs": {"boundary_key": "input_0000"}},
            "1": {"class_type": "KSampler", "inputs": {"latent_image": ["in", 0], "seed": 99}},
            "out": {"class_type": "CloudPartitionOutput", "inputs": {"value": ["1", 0], "boundary_key": "output_0000"}},
        },
        "inputs": [{"key": "input_0000", "type": "LATENT"}],
        "outputs": [{"key": "output_0000", "type": "LATENT"}],
    }
    boundary = {
        "input_0000": pack_execution_values([{"samples": latent_samples, "noise_mask": mask}])
    }
    chunks = slice_partition(partition, boundary, sharding_mode="auto_safe", chunk_size=1)
    assert len(chunks) == 4
    for idx, chunk in enumerate(chunks):
        val = unpack_execution_values(chunk["boundary_values"]["input_0000"])[0]
        assert val["batch_index"] == [idx]
        assert torch.equal(val["samples"], latent_samples[idx : idx + 1])
        assert torch.equal(val["noise_mask"], mask[idx : idx + 1])

    merged = merge_chunk_results(
        partition,
        [
            {"chunk_index": idx, "values": {"output_0000": chunk["boundary_values"]["input_0000"]}}
            for idx, chunk in enumerate(chunks)
        ],
        chunks,
    )
    out_lat = unpack_execution_values(merged["values"]["output_0000"])[0]
    assert torch.equal(out_lat["samples"], latent_samples)
    assert torch.equal(out_lat["noise_mask"], mask)


def test_execution_list_slicing_and_reassembly():
    partition = {
        "schema": "comfy.partition.job.v1",
        "partition_id": "p-list",
        "execution_contract": {"execution_list_eligible": True, "tensor_batch_auto_safe": False},
        "workflow": {"1": {"class_type": "SomeCustomNode", "inputs": {}}},
        "inputs": [
            {"key": "input_0000", "type": "IMAGE"},
            {"key": "input_0001", "type": "INT"},
        ],
        "outputs": [{"key": "output_0000", "type": "IMAGE"}],
    }
    img0 = torch.zeros((1, 2, 2, 3))
    img1 = torch.ones((1, 2, 2, 3))
    boundary = {
        "input_0000": pack_execution_values([img0, img1]),
        "input_0001": pack_execution_values([7]),  # broadcasts last element per slice_dict
    }
    chunks = slice_partition(partition, boundary, sharding_mode="auto_safe")
    assert len(chunks) == 2
    assert unpack_execution_values(chunks[0]["boundary_values"]["input_0001"]) == [7]
    assert unpack_execution_values(chunks[1]["boundary_values"]["input_0001"]) == [7]

    merged = merge_chunk_results(
        partition,
        [
            {"chunk_index": 0, "values": {"output_0000": pack_execution_values([img0])}},
            {"chunk_index": 1, "values": {"output_0000": pack_execution_values([img1])}},
        ],
        chunks,
    )
    out = unpack_execution_values(merged["values"]["output_0000"])
    assert len(out) == 2
    assert torch.equal(out[0], img0)
    assert torch.equal(out[1], img1)


def test_conditioning_sanitization_rejects_control_and_allowlists_meta():
    ControlBase = type("ControlBase", (), {})
    HookGroup = type("HookGroup", (), {})
    cond_tensor = torch.randn((4, 77, 768))
    pooled = torch.randn((4, 1280))
    broadcast_cond = torch.randn((1, 77, 768))

    with pytest.raises(ShardSlicerError, match="Move ControlNetApply inside the Cloud Offload box"):
        sanitize_conditioning([[cond_tensor, {"control": ControlBase()}]], residency="cloud")

    with pytest.raises(ShardSlicerError, match="Move ControlNetApply inside the Cloud Offload box"):
        sanitize_conditioning([[cond_tensor, {"hooks": HookGroup()}]], residency="cloud")

    sanitized = sanitize_conditioning(
        [
            [
                cond_tensor,
                {
                    "pooled_output": pooled,
                    "guidance": 3.5,
                    "area": (64, 64, 0, 0),
                    "strength": 0.8,
                    "set_area_to_bounds": False,
                    "conditioning_timestep_range": (0.0, 1.0),
                    "private_local_secret": "should-be-stripped",
                },
            ],
            [broadcast_cond, {"strength": 0.5, "extra_key": 123}],
        ],
        residency="cloud",
        b_start=1,
        b_count=2,
        batch_size=4,
    )
    assert len(sanitized) == 2  # Preserves outer additive term list
    assert sanitized[0][0].shape == (2, 77, 768)
    assert torch.equal(sanitized[0][0], cond_tensor[1:3])
    assert set(sanitized[0][1].keys()) <= CONDITIONING_META_ALLOWLIST
    assert "private_local_secret" not in sanitized[0][1]
    assert torch.equal(sanitized[0][1]["pooled_output"], pooled[1:3])
    assert sanitized[1][0].shape == (1, 77, 768)  # Broadcasts shape[0] == 1
    assert sanitized[1][1] == {"strength": 0.5}


def test_gateway_schema_and_execute_forward_phase2_controls(monkeypatch):
    import asyncio
    import json
    import sys
    from types import SimpleNamespace
    import partition_nodes

    schema = partition_nodes.CloudPartitionGateway.define_schema()
    input_names = [item.name for item in schema.inputs]
    for name in ("routing_mode", "sharding_mode", "max_slots", "idle_ttl_seconds"):
        assert name in input_names

    recorded = {}
    monkeypatch.setattr(partition_nodes.client, "get_config", lambda: {"on_prem_assets": []})

    def fake_run(partition, inputs, **kwargs):
        recorded["partition"] = partition
        recorded["kwargs"] = kwargs
        return {"job_id": "job-1", "values": {}}

    monkeypatch.setattr(partition_nodes.client, "run_comfyui_partition", fake_run)
    monkeypatch.setitem(sys.modules, "comfy.utils", SimpleNamespace(ProgressBar=lambda n: SimpleNamespace(update_absolute=lambda *a: None)))

    partition = {"schema": "comfy.partition.job.v1", "partition_id": "p1", "workflow": {}, "inputs": [], "outputs": []}
    asyncio.run(
        partition_nodes.CloudPartitionGateway.execute(
            [json.dumps(partition)],
            ["auto"],
            [3600],
            routing_mode=["cloud_cheapest"],
            sharding_mode=["execution_list_only"],
            max_slots=[4],
            idle_ttl_seconds=[900],
        )
    )
    assert recorded["kwargs"]["routing_mode"] == "cloud_cheapest"
    assert recorded["kwargs"]["sharding_mode"] == "execution_list_only"
    assert recorded["kwargs"]["max_slots"] == 4
    assert recorded["kwargs"]["idle_ttl_seconds"] == 900
