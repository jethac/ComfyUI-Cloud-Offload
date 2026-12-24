import importlib.util
import io
import json
import threading
from pathlib import Path

import pytest

import client as client_module
from client import CloudOffloadClient, CloudOffloadError


def test_partition_files_restore_to_local_output(tmp_path, monkeypatch):
    import sys
    import base64
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_output_directory=lambda: str(tmp_path)))
    result = {"job_id": "job-1", "files": [{"filename": "motion.glb", "subfolder": "remote", "data": base64.b64encode(b"glTF").decode(), "output_kind": "3d"}, {"filename": "motion.json", "data": "e30=", "output_kind": "files"}]}
    restored = client_module.restore_partition_files(result)
    assert (tmp_path / "cloud_offload" / "job-1" / "remote" / "motion.glb").read_bytes() == b"glTF"
    assert (tmp_path / "cloud_offload" / "job-1" / "motion.json").read_bytes() == b"{}"
    assert restored["3d"][0]["subfolder"] == "cloud_offload/job-1/remote"
    with pytest.raises(CloudOffloadError, match="filename"):
        client_module.restore_partition_files({"job_id": "job-1", "files": [{"filename": "../secret", "data": "e30="}]})


def test_partition_preview_images_restore_as_image_ui_outputs(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, 'folder_paths', SimpleNamespace(get_output_directory=lambda: str(tmp_path)))
    result = {'job_id': 'preview-job', 'files': [{'filename': 'skeleton.png',
        'subfolder': 'preview', 'data': 'UE5H', 'output_kind': 'images'}]}
    ui = client_module.restore_partition_files(result)
    assert ui['images'] == [{'filename': 'skeleton.png',
        'subfolder': 'cloud_offload/preview-job/preview', 'type': 'output'}]
    assert (tmp_path / ui['images'][0]['subfolder'] / 'skeleton.png').read_bytes() == b'PNG'


def test_two_exports_keep_distinct_glb_and_provenance_pairs(tmp_path, monkeypatch):
    import sys
    import base64
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_output_directory=lambda: str(tmp_path)))
    files = [{"filename": name, "subfolder": f"unimate/{run}",
              "data": base64.b64encode(f"{run}/{name}".encode()).decode(), "output_kind": kind}
             for run in ("run1", "run2") for name, kind in (("animation.glb", "3d"), ("animation.json", "files"))]
    ui = client_module.restore_partition_files({"job_id": "job-1", "files": files})
    assert len(ui["3d"]) == len(ui["files"]) == 2
    for item in files:
        path = tmp_path / "cloud_offload" / "job-1" / item["subfolder"] / item["filename"]
        assert path.read_bytes() == base64.b64decode(item["data"])


@pytest.mark.parametrize("subfolder", ["../escape", "/absolute", "C:/absolute", "..\\escape"])
def test_returned_file_rejects_unsafe_subfolder(tmp_path, monkeypatch, subfolder):
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_output_directory=lambda: str(tmp_path)))
    with pytest.raises(CloudOffloadError, match="subfolder"):
        client_module.restore_partition_files({"job_id": "job-1", "files": [{"filename": "motion.glb", "subfolder": subfolder, "data": "Z2xURg=="}]})


def test_declared_local_assets_upload_only_when_missing(tmp_path, monkeypatch):
    import hashlib
    import sys
    from types import SimpleNamespace
    path = tmp_path / "demo.unimate"
    path.write_bytes(b"model archive")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda category, filename: str(path)))
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    uploads = []
    monkeypatch.setattr(c, "partition_artifact_exists", lambda artifact_id: False)
    monkeypatch.setattr(c, "upload_partition_artifact", lambda p: uploads.append(p) or {"artifact_id": digest})
    c._upload_declared_assets([{"category": "unimate", "filename": "demo.unimate", "sha256": digest, "size": path.stat().st_size}])
    assert uploads == [path]
    monkeypatch.setattr(c, "partition_artifact_exists", lambda artifact_id: True)
    c._upload_declared_assets([{"category": "unimate", "filename": "demo.unimate", "sha256": digest}])
    assert uploads == [path]


@pytest.mark.parametrize("cached", [False, True])
def test_declared_upload_rejects_changed_local_bytes(tmp_path, monkeypatch, cached):
    import sys
    from types import SimpleNamespace
    path = tmp_path / "model.unimate"
    path.write_bytes(b"changed")
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda category, filename: str(path)))
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    monkeypatch.setattr(c, "partition_artifact_exists", lambda artifact_id: cached)
    with pytest.raises(CloudOffloadError, match="changed"):
        c._upload_declared_assets([{"category": "unimate", "filename": "model.unimate", "sha256": "a" * 64}])


@pytest.mark.parametrize("unresolved", [False, True])
def test_source_resolution_precedes_local_asset_bootstrap(tmp_path, monkeypatch, unresolved):
    import sys
    import hashlib
    from types import SimpleNamespace
    path = tmp_path / "model.unimate"
    path.write_bytes(b"valid model")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    asset = {"category": "unimate", "filename": path.name, "sha256": digest,
             "size": 10 if unresolved else 3 * 1024 ** 3, "format": "other"}
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda category, filename: str(path)))
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    uploads, preflights = [], []
    monkeypatch.setattr(c, "partition_artifact_exists", lambda digest: False)
    monkeypatch.setattr(c, "upload_partition_artifact", lambda path: uploads.append(path) or {"artifact_id": digest})
    def preflight(payload):
        preflights.append(payload)
        if unresolved and not uploads:
            return {"status": "blocked", "blockers": [{"code": "unresolved_assets", "details": {"assets": [asset]}}]}
        return preflight_report()
    monkeypatch.setattr(c, "preflight_partition", preflight)
    monkeypatch.setattr(c, "submit_partition", lambda payload: {"job_id": "job-1"})
    monkeypatch.setattr(c, "job_status", lambda job_id: {"status": "completed", "result": {"output_artifacts": {}}})
    monkeypatch.setattr(c, "job_events", lambda *args, **kwargs: {"events": []})
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)
    c.run_comfyui_partition({"schema": "comfy.partition.job.v1", "partition_id": "p", "assets": [asset]}, {})
    assert uploads == ([path] if unresolved else [])
    assert len(preflights) == (2 if unresolved else 1)


def load_nodes_module():
    path = Path(__file__).resolve().parents[1] / "nodes.py"
    spec = importlib.util.spec_from_file_location("cloud_offload_nodes", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    def __init__(self, status: int, body: bytes):
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


# -- Discovery ----------------------------------------------------------------


def test_discovery_prefers_cloud_offload_url_env(monkeypatch):
    monkeypatch.setenv("CLOUD_OFFLOAD_URL", "http://127.0.0.1:11599/")
    monkeypatch.delenv("CLOUD_OFFLOAD_TOKEN", raising=False)
    service = client_module.discover_service()
    assert service["url"] == "http://127.0.0.1:11599"


def test_discovery_reads_cloud_offload_token_env(monkeypatch):
    monkeypatch.setenv("CLOUD_OFFLOAD_URL", "http://127.0.0.1:11599")
    monkeypatch.setenv("CLOUD_OFFLOAD_TOKEN", "secret-token")
    service = client_module.discover_service()
    assert service["token"] == "secret-token"


def test_discovery_rejects_ollama_port(monkeypatch):
    monkeypatch.setenv("CLOUD_OFFLOAD_URL", "http://127.0.0.1:11434")
    with pytest.raises(RuntimeError, match="Ollama"):
        client_module.discover_service()


def test_discovery_falls_back_to_service_file(monkeypatch, tmp_path):
    monkeypatch.delenv("CLOUD_OFFLOAD_URL", raising=False)
    monkeypatch.delenv("CLOUD_OFFLOAD_TOKEN", raising=False)
    service_file = tmp_path / "service.json"
    service_file.write_text(json.dumps({"url": "http://127.0.0.1:11588"}), encoding="utf-8")
    monkeypatch.setenv("CLOUD_OFFLOAD_SERVICE_FILE", str(service_file))
    service = client_module.discover_service()
    assert service["url"] == "http://127.0.0.1:11588"


def test_discovery_service_file_rejects_ollama_port(monkeypatch, tmp_path):
    monkeypatch.delenv("CLOUD_OFFLOAD_URL", raising=False)
    service_file = tmp_path / "service.json"
    service_file.write_text(json.dumps({"port": 11434, "url": "http://127.0.0.1:11434"}), encoding="utf-8")
    monkeypatch.setenv("CLOUD_OFFLOAD_SERVICE_FILE", str(service_file))
    with pytest.raises(RuntimeError, match="Ollama"):
        client_module.discover_service()


def test_discovery_default_when_nothing_configured(monkeypatch, tmp_path):
    monkeypatch.delenv("CLOUD_OFFLOAD_URL", raising=False)
    monkeypatch.setenv("CLOUD_OFFLOAD_SERVICE_FILE", str(tmp_path / "missing.json"))
    service = client_module.discover_service()
    assert service["url"] == "http://127.0.0.1:11435"


def test_health_check_matches_cloud_offload_name(monkeypatch):
    monkeypatch.setattr(
        client_module.urllib.request,
        "urlopen",
        lambda request, timeout=None: _FakeResponse(
            200, json.dumps({"name": "cloud-offload", "status": "ok"}).encode("utf-8")
        ),
    )
    assert client_module._is_healthy("http://127.0.0.1:11599") is True


def test_health_check_rejects_foreign_service(monkeypatch):
    monkeypatch.setattr(
        client_module.urllib.request,
        "urlopen",
        lambda request, timeout=None: _FakeResponse(
            200, json.dumps({"name": "Kao", "status": "ok"}).encode("utf-8")
        ),
    )
    assert client_module._is_healthy("http://127.0.0.1:11599") is False


# -- Client -------------------------------------------------------------------


def test_client_refresh_does_not_health_gate_each_request(monkeypatch):
    calls = []
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    c._configured_base_url = None
    monkeypatch.setattr(
        client_module,
        "discover_service",
        lambda require_healthy=False: calls.append(require_healthy)
        or {"url": "http://127.0.0.1:11501", "token": None},
    )

    c._refresh_base_url()

    assert calls == [False]


def test_job_visibility_client_uses_the_safe_bounded_endpoint(monkeypatch):
    calls = []

    def fake_json(self, method, path, **kwargs):
        calls.append((method, path, kwargs))
        return {"schema": "cloud-offload.job-visibility.v1", "jobs": []}

    monkeypatch.setattr(client_module.CloudOffloadClient, "_json", fake_json)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    result = instance.job_visibility(limit=500, active_only=True)

    assert result["jobs"] == []
    assert calls == [
        (
            "GET",
            "/api/job-visibility",
            {
                "query": {"limit": 200, "active_only": "true"},
                "timeout": 10,
            },
        )
    ]


def test_run_workflow_polls_until_result(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    statuses = iter(
        [
            {"status": "queued", "result": None},
            {"status": "running", "result": None},
            {"status": "completed", "result": {"prompt_id": "prompt-1"}},
        ]
    )
    submitted = []
    monkeypatch.setattr(c, "preflight_workflow", lambda payload: preflight_report())
    monkeypatch.setattr(c, "submit_workflow", lambda payload: {"job_id": "job-1"})
    monkeypatch.setattr(c, "job_events", lambda job_id, after: {"events": []})
    monkeypatch.setattr(c, "job_status", lambda job_id: next(statuses))
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)

    monkeypatch.setattr(
        c,
        "submit_workflow",
        lambda payload: submitted.append(payload) or {"job_id": "job-1"},
    )
    assert c.run_comfyui_workflow(
        {"workflow": {"1": {"class_type": "Test", "inputs": {}}}}
    ) == {"prompt_id": "prompt-1", "job_id": "job-1"}
    assert submitted[0]["capsule"]["schema"] == "comfy.workflow.capsule.v1"
    assert submitted[0]["preflight_id"] == "preflight-1"


def test_run_workflow_raises_on_failed_job(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    monkeypatch.setattr(c, "preflight_workflow", lambda payload: preflight_report())
    monkeypatch.setattr(c, "submit_workflow", lambda payload: {"job_id": "job-1"})
    monkeypatch.setattr(c, "job_events", lambda job_id, after: {"events": []})
    monkeypatch.setattr(
        c, "job_status", lambda job_id: {"status": "failed", "error": "boom"}
    )

    with pytest.raises(CloudOffloadError, match="boom"):
        c.run_comfyui_workflow(
            {"workflow": {"1": {"class_type": "Test", "inputs": {}}}}
        )


def preflight_report(*, required=False, mandatory=False):
    candidate = {
        "candidate_id": "candidate-1",
        "provider": "runpod",
        "gpu_type": "L40",
        "hourly_rate": 0.75,
        "estimate": {"total_job_cost_usd": [0.05, 0.10]},
        "preparation": {"coverage_percent": 100, "missing_bytes": 0},
    }
    return {
        "schema": "cloud-offload.preflight.v1",
        "preflight_id": "preflight-1",
        "manifest_digest": "sha256:" + "d" * 64,
        "status": "ready",
        "recommendation": {
            "candidate_id": candidate["candidate_id"],
            "rationale": ["Best expected result."],
        },
        "candidates": [candidate],
        "confirmation": {
            "policy": "always" if required else "never",
            "required": required,
            "mandatory": mandatory,
            "countdown_seconds": 10,
        },
        "unknowns": [],
    }


def test_partition_is_submitted_as_the_real_comfy_subgraph(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    submitted = []
    monkeypatch.setattr(
        c, "upload_partition_artifact", lambda path: {"artifact_id": "a" * 64}
    )
    monkeypatch.setattr(
        c, "submit_partition", lambda payload: submitted.append(payload) or {"job_id": "job-1"}
    )
    monkeypatch.setattr(c, "preflight_partition", lambda payload: preflight_report(required=True))
    monkeypatch.setattr(
        c,
        "job_status",
        lambda job_id: {"status": "completed", "result": {"output_artifacts": {}}},
    )
    monkeypatch.setattr(c, "job_events", lambda job_id, after=0: {"events": []})
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)

    partition = {
        "schema": "comfy.partition.job.v1",
        "partition_id": "part-1",
        "runner": {"profile": "comfyui-partition-v1"},
        "workflow": {
            "1": {
                "class_type": "SomeNativeNode",
                "inputs": {"image": ["input", 0], "steps": 12},
            },
            "input": {
                "class_type": "CloudPartitionInput",
                "inputs": {"boundary_key": "input_0000"},
            },
            "output": {
                "class_type": "CloudPartitionOutput",
                "inputs": {"value": ["1", 0], "boundary_key": "output_0000"},
            },
        },
        "outputs": [
            {"key": "output_0000", "source_node": "1", "source_output": 0, "type": "IMAGE"}
        ],
    }

    result = c.run_comfyui_partition(
        partition,
        {"input_0000": 7},
        provider="runpod",
        confirmation_callback=lambda report: {
            "action": "start_now",
            "candidate_id": "candidate-1",
            "dont_show_again": False,
        },
    )

    assert result["job_id"] == "job-1"
    assert submitted[0]["provider"] == "runpod"
    assert submitted[0]["input_artifacts"]["input_0000"] == "a" * 64
    assert submitted[0]["partition"]["runner"]["profile"] == "comfyui-partition-v1"
    assert submitted[0]["partition"]["schema"] == "comfy.partition.job.v1"
    assert submitted[0]["preflight_id"] == "preflight-1"
    assert submitted[0]["candidate_id"] == "candidate-1"
    assert submitted[0]["confirmation_action"] == "start_now"


def test_partition_raises_on_failed_job(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    monkeypatch.setattr(c, "preflight_partition", lambda payload: preflight_report())
    monkeypatch.setattr(c, "submit_partition", lambda payload: {"job_id": "job-1"})
    monkeypatch.setattr(
        c, "job_status", lambda job_id: {"status": "failed", "error": "boom"}
    )
    monkeypatch.setattr(c, "job_events", lambda job_id, after=0: {"events": []})
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)

    partition = {
        "schema": "comfy.partition.job.v1",
        "partition_id": "p",
        "workflow": {},
        "outputs": [],
    }
    with pytest.raises(CloudOffloadError, match="boom"):
        c.run_comfyui_partition(partition, {}, provider="runpod")


def test_partition_cancels_when_comfyui_interrupts(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    cancelled = []
    checks = iter([None, None, None, RuntimeError("interrupted")])
    monkeypatch.setattr(c, "preflight_partition", lambda payload: preflight_report())
    monkeypatch.setattr(c, "submit_partition", lambda payload: {"job_id": "job-1"})

    def interrupt_check():
        value = next(checks)
        if isinstance(value, Exception):
            raise value

    monkeypatch.setattr(
        client_module,
        "_throw_if_processing_interrupted",
        interrupt_check,
    )
    monkeypatch.setattr(
        c, "cancel_job", lambda job_id: cancelled.append(job_id) or {"status": "cancelled"}
    )

    partition = {
        "schema": "comfy.partition.job.v1",
        "partition_id": "p",
        "workflow": {},
        "outputs": [],
    }
    with pytest.raises(RuntimeError, match="interrupted"):
        c.run_comfyui_partition(partition, {}, provider="runpod")
    assert cancelled == ["job-1"]


def test_partition_cancels_when_async_caller_signals_cancellation(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    cancelled = []
    cancellation_event = threading.Event()
    cancellation_event.set()
    monkeypatch.setattr(c, "submit_partition", lambda payload: {"job_id": "job-1"})
    monkeypatch.setattr(
        c, "cancel_job", lambda job_id: cancelled.append(job_id) or {"status": "cancelled"}
    )

    partition = {
        "schema": "comfy.partition.job.v1",
        "partition_id": "p",
        "workflow": {},
        "outputs": [],
    }
    with pytest.raises(CloudOffloadError, match="cancelled"):
        c.run_comfyui_partition(
            partition,
            {},
            provider="runpod",
            cancellation_event=cancellation_event,
        )
    assert cancelled == []


def test_material_change_opens_a_new_mandatory_confirmation(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    initial = preflight_report(required=True)
    revised = preflight_report(required=True, mandatory=True)
    revised["preflight_id"] = "preflight-2"
    reports = []
    submissions = []
    monkeypatch.setattr(c, "preflight_partition", lambda payload: initial)

    def submit(payload):
        submissions.append(payload)
        if len(submissions) == 1:
            raise CloudOffloadError(
                "changed",
                code="cloud_offload.preflight_changed",
                details={"changes": ["hourly_rate"], "revised_preflight": revised},
                status=409,
            )
        return {"job_id": "job-1"}

    monkeypatch.setattr(c, "submit_partition", submit)
    monkeypatch.setattr(
        c,
        "job_status",
        lambda job_id: {"status": "completed", "result": {"output_artifacts": {}}},
    )
    monkeypatch.setattr(c, "job_events", lambda *args, **kwargs: {"events": []})
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)

    result = c.run_comfyui_partition(
        {
            "schema": "comfy.partition.job.v1",
            "partition_id": "p",
            "workflow": {},
            "outputs": [],
        },
        {},
        confirmation_callback=lambda report: reports.append(report["preflight_id"])
        or {
            "action": "start_now",
            "candidate_id": "candidate-1",
            "dont_show_again": False,
        },
    )

    assert result["job_id"] == "job-1"
    assert reports == ["preflight-1", "preflight-2"]
    assert [item["preflight_id"] for item in submissions] == [
        "preflight-1",
        "preflight-2",
    ]


def test_dont_show_again_is_saved_after_the_paid_job_is_accepted(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    order = []
    monkeypatch.setattr(c, "preflight_partition", lambda payload: preflight_report(required=True))
    monkeypatch.setattr(
        c, "submit_partition", lambda payload: order.append("submit") or {"job_id": "job-1"}
    )
    monkeypatch.setattr(
        c,
        "update_config",
        lambda payload: order.append(("config", payload)) or {"status": "updated"},
    )
    monkeypatch.setattr(
        c,
        "job_status",
        lambda job_id: {"status": "completed", "result": {"output_artifacts": {}}},
    )
    monkeypatch.setattr(c, "job_events", lambda *args, **kwargs: {"events": []})

    c.run_comfyui_partition(
        {
            "schema": "comfy.partition.job.v1",
            "partition_id": "p",
            "workflow": {},
            "outputs": [],
        },
        {},
        confirmation_callback=lambda report: {
            "action": "start_now",
            "candidate_id": "candidate-1",
            "dont_show_again": True,
        },
    )

    assert order == ["submit", ("config", {"rental_confirmation": "never"})]


def test_countdown_wait_honors_cancellation_before_retry(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    attempts = []

    class CancelsDuringWait:
        cancelled = False

        def is_set(self):
            return self.cancelled

        def wait(self, timeout):
            self.cancelled = True
            return True

    monkeypatch.setattr(c, "preflight_partition", lambda payload: preflight_report())
    monkeypatch.setattr(client_module, "_throw_if_processing_interrupted", lambda: None)

    def submit(payload):
        attempts.append(payload)
        raise CloudOffloadError(
            "countdown active",
            code="cloud_offload.confirmation_countdown_active",
            details={"remaining_seconds": 10},
            status=409,
        )

    monkeypatch.setattr(c, "submit_partition", submit)

    with pytest.raises(CloudOffloadError, match="cancelled before GPU rental"):
        c.run_comfyui_partition(
            {
                "schema": "comfy.partition.job.v1",
                "partition_id": "p",
                "workflow": {},
                "outputs": [],
            },
            {},
            cancellation_event=CancelsDuringWait(),
        )

    assert len(attempts) == 1


def test_required_confirmation_without_a_browser_creates_no_job(monkeypatch):
    c = CloudOffloadClient(base_url="http://127.0.0.1:11501")
    submitted = []
    monkeypatch.setattr(c, "preflight_partition", lambda payload: preflight_report(required=True))
    monkeypatch.setattr(c, "submit_partition", lambda payload: submitted.append(payload))

    with pytest.raises(CloudOffloadError, match="requires an active browser"):
        c.run_comfyui_partition(
            {
                "schema": "comfy.partition.job.v1",
                "partition_id": "p",
                "workflow": {},
                "outputs": [],
            },
            {},
        )

    assert submitted == []


# -- Nodes --------------------------------------------------------------------


def test_cloud_workflow_node_forwards_api_prompt_and_image(monkeypatch):
    nodes = load_nodes_module()
    submitted = []
    monkeypatch.setattr(nodes, "_image_to_b64", lambda image: "encoded-image")
    monkeypatch.setattr(
        nodes.client,
        "run_comfyui_workflow",
        lambda payload, **kwargs: submitted.append(payload)
        or {"outputs": {}, "artifacts": []},
    )

    first_image, result_json = nodes.CloudWorkflow().execute(
        '{"1":{"class_type":"LoadImage","inputs":{"image":"input.png"}}}',
        provider="runpod",
        input_filename="input.png",
        timeout_seconds=900,
        image=object(),
    )

    assert tuple(first_image.shape) == (1, 1, 1, 3)
    assert json.loads(result_json)["outputs"] == {}
    assert submitted[0]["inputs"] == {"input.png": "encoded-image"}
    assert submitted[0]["provider"] == "runpod"


def test_cloud_status_node_returns_provider_balances(monkeypatch):
    nodes = load_nodes_module()
    monkeypatch.setattr(
        nodes.client,
        "status",
        lambda: {
            "providers": [
                {"provider": "vast.ai", "balance": {"balance": 0.0, "credit": 10.0}}
            ]
        },
    )

    payload = json.loads(nodes.CloudStatus().status()[0])

    assert payload["providers"][0]["balance"]["credit"] == 10.0


def test_node_mappings_expose_only_neutral_surface():
    nodes = load_nodes_module()

    assert set(nodes.NODE_CLASS_MAPPINGS) == {"CloudStatus", "CloudWorkflow"}
    for legacy in (
        "KaoImageTo3D",
        "KaoMultiViewTo3D",
        "KaoImageToScene",
        "KaoSaveMesh",
        "KaoMeshPreview",
        "KaoCloudStatus",
        "KaoCloudComfyUIWorkflow",
        "KaoSelectModel",
        "KaoLoadModel",
        "KaoWorkspaceProjectState",
        "KaoWorkspaceObjectIntent",
        "KaoGenerateObjectToWorkspace",
        "KaoWorkspaceSaveMesh",
        "KaoWorkspaceMaterialIntent",
    ):
        assert legacy not in nodes.NODE_CLASS_MAPPINGS
        assert not hasattr(nodes, legacy)


def test_partition_nodes_use_neutral_class_and_wire_ids():
    pytest.importorskip("comfy_api.latest")
    import partition_nodes

    assert partition_nodes.CloudPartitionGateway.define_schema().node_id == "CloudPartitionGateway"
    assert partition_nodes.CloudPartitionExtract.define_schema().node_id == "CloudPartitionExtract"
    assert partition_nodes.CloudPartitionInput.define_schema().node_id == "CloudPartitionInput"
    assert partition_nodes.CloudPartitionOutput.define_schema().node_id == "CloudPartitionOutput"
    for node in (
        partition_nodes.CloudPartitionGateway,
        partition_nodes.CloudPartitionInput,
        partition_nodes.CloudPartitionOutput,
    ):
        assert node.define_schema().category.startswith("Cloud Offload")


def test_schema_fixture_preserves_an_existing_comfy_api_parent(monkeypatch):
    import importlib.machinery
    import types

    import conftest

    parent = types.ModuleType("comfy_api")
    parent.__path__ = []
    parent.__spec__ = importlib.machinery.ModuleSpec("comfy_api", loader=None, is_package=True)
    monkeypatch.setitem(__import__("sys").modules, "comfy_api", parent)
    monkeypatch.delitem(__import__("sys").modules, "comfy_api.latest", raising=False)

    conftest._install_schema_fixture()

    assert __import__("sys").modules["comfy_api"] is parent


def test_partition_path_requires_comfy_partition_root(monkeypatch):
    pytest.importorskip("comfy_api.latest")
    import partition_nodes

    monkeypatch.delenv("COMFY_PARTITION_ROOT", raising=False)
    with pytest.raises(CloudOffloadError, match="COMFY_PARTITION_ROOT"):
        partition_nodes._partition_path("whatever.part", must_exist=False)


# === Dynamic provider discovery ===

def test_provider_names_come_from_coordinator(monkeypatch):
    calls = []

    def fake_json(self, method, path, **kwargs):
        calls.append(path)
        return {
            "default_provider": "runpod",
            "providers": [
                {"provider": "runpod", "configured": True},
                {"provider": "vast.ai", "configured": False},
                {"provider": "lambda", "configured": True},
            ],
        }

    monkeypatch.setattr(client_module.CloudOffloadClient, "_json", fake_json)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    assert instance.provider_names() == ["auto", "runpod", "vast.ai", "lambda"]
    assert calls == ["/api/providers"]
    # Cached: a second call must not re-query the coordinator.
    assert instance.provider_names() == ["auto", "runpod", "vast.ai", "lambda"]
    assert calls == ["/api/providers"]


def test_provider_names_fall_back_when_coordinator_unreachable(monkeypatch):
    def boom(self, method, path, **kwargs):
        raise client_module.CloudOffloadError("coordinator down")

    monkeypatch.setattr(client_module.CloudOffloadClient, "_json", boom)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    # Node definitions are built at import time; discovery failure must not break them.
    assert instance.provider_names() == client_module.FALLBACK_PROVIDERS


# === Declarative provider specs ===

def test_provider_spec_methods_map_to_coordinator_routes(monkeypatch):
    calls = []

    def fake_json(self, method, path, payload=None, **kwargs):
        calls.append((method, path, payload))
        return {"ok": True}

    monkeypatch.setattr(client_module.CloudOffloadClient, "_json", fake_json)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")
    spec = {"name": "acme", "base_url": "https://api.acme.dev/v1"}

    instance.provider_specs()
    instance.provider_spec("acme")
    instance.save_provider_spec("acme", spec)
    instance.delete_provider_spec("acme")
    instance.validate_provider_spec(spec)
    instance.dry_run_provider_spec(spec, api_key="probe-only")
    instance.dry_run_provider_spec(spec)

    assert calls == [
        ("GET", "/api/providers/specs", None),
        ("GET", "/api/providers/specs/acme", None),
        ("PUT", "/api/providers/specs/acme", spec),
        ("DELETE", "/api/providers/specs/acme", None),
        ("POST", "/api/providers/specs/validate", spec),
        ("POST", "/api/providers/specs/dry-run", {"spec": spec, "api_key": "probe-only"}),
        # No key supplied means "use whatever the coordinator already has".
        ("POST", "/api/providers/specs/dry-run", {"spec": spec}),
    ]


def test_provider_spec_names_are_url_encoded(monkeypatch):
    calls = []
    monkeypatch.setattr(
        client_module.CloudOffloadClient,
        "_json",
        lambda self, method, path, **kwargs: calls.append(path) or {},
    )
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    instance.provider_spec("../../etc/passwd")

    # The coordinator sanitizes too, but a client must not send a path it did
    # not mean to address.
    assert calls == ["/api/providers/specs/..%2F..%2Fetc%2Fpasswd"]


def test_http_error_surfaces_structured_problem_lists(monkeypatch):
    import urllib.error

    body = json.dumps(
        {
            "error": {
                "code": "cloud_offload.invalid_provider_spec",
                "message": "Provider spec 'acme' is invalid",
                "details": {"problems": ["'base_url' is required", "missing 'offers'"]},
            }
        }
    ).encode("utf-8")

    def boom(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url, 400, "Bad Request", {}, io.BytesIO(body)
        )

    monkeypatch.setattr(client_module.urllib.request, "urlopen", boom)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    with pytest.raises(client_module.CloudOffloadError) as excinfo:
        instance.validate_provider_spec({"name": "acme"})

    message = str(excinfo.value)
    assert "Provider spec 'acme' is invalid" in message
    assert "'base_url' is required; missing 'offers'" in message


# === Hugging Face token (write-only, proxied like provider credentials) ===

def test_provider_action_posts_the_huggingface_token(monkeypatch):
    calls = []

    def fake_json(self, method, path, payload=None, **kwargs):
        calls.append((method, path, payload))
        return {"provider": "huggingface", "configured": True}

    monkeypatch.setattr(client_module.CloudOffloadClient, "_json", fake_json)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    payload = instance.provider_action(
        "huggingface", "credentials", {"api_key": "hf-token"}
    )

    # The coordinator answers with a boolean only; the token never echoes back.
    assert payload == {"provider": "huggingface", "configured": True}
    assert calls == [
        ("POST", "/api/providers/huggingface/credentials", {"api_key": "hf-token"})
    ]


def test_provider_action_rejects_unknown_actions(monkeypatch):
    monkeypatch.setattr(
        client_module.CloudOffloadClient,
        "_json",
        lambda self, method, path, **kwargs: pytest.fail("must not reach the wire"),
    )
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    with pytest.raises(CloudOffloadError, match="Unsupported provider action"):
        instance.provider_action("huggingface", "delete-everything")


# === Coordinator config (UI-editable policy) ===

def test_config_client_reads_and_patches(monkeypatch):
    calls = []

    def fake_json(self, method, path, payload=None, **kwargs):
        calls.append((method, path, payload))
        if method == "GET":
            return {"cloud": {"max_hourly_rate": 1.0, "enabled": True}}
        return {"cloud": {"max_hourly_rate": payload["max_hourly_rate"]}}

    monkeypatch.setattr(client_module.CloudOffloadClient, "_json", fake_json)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    assert instance.get_config()["cloud"]["max_hourly_rate"] == 1.0
    result = instance.update_config({"max_hourly_rate": 1.5})

    assert result["cloud"]["max_hourly_rate"] == 1.5
    assert calls == [
        ("GET", "/api/config", None),
        ("POST", "/api/config", {"max_hourly_rate": 1.5}),
    ]


def test_config_client_round_trips_on_prem_asset_patterns(monkeypatch):
    """The residency policy rides the existing config proxy path unchanged.

    The queue-time compiler reads ``on_prem_assets`` from GET /api/config and
    the provider dialog writes it back through POST, exactly like the other
    non-secret policy fields.
    """
    calls = []

    def fake_json(self, method, path, payload=None, **kwargs):
        calls.append((method, path, payload))
        if method == "GET":
            return {"cloud": {"on_prem_assets": ["studiox_*.safetensors"]}}
        return {"config": {"on_prem_assets": payload["on_prem_assets"]}}

    monkeypatch.setattr(client_module.CloudOffloadClient, "_json", fake_json)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    assert instance.get_config()["cloud"]["on_prem_assets"] == [
        "studiox_*.safetensors"
    ]
    result = instance.update_config(
        {"on_prem_assets": ["studiox_*.safetensors", "nda_*"]}
    )

    assert result["config"]["on_prem_assets"] == ["studiox_*.safetensors", "nda_*"]
    assert calls == [
        ("GET", "/api/config", None),
        ("POST", "/api/config", {"on_prem_assets": ["studiox_*.safetensors", "nda_*"]}),
    ]


def test_prepared_storage_client_maps_status_lifecycle_and_safe_deletion(monkeypatch):
    calls = []

    def fake_json(self, method, path, payload=None, **kwargs):
        calls.append((method, path, payload, kwargs.get("timeout")))
        return {"ok": True}

    monkeypatch.setattr(client_module.CloudOffloadClient, "_json", fake_json)
    instance = client_module.CloudOffloadClient("http://coordinator.invalid")

    instance.cache_status()
    instance.create_or_adopt_cache_volume(
        {
            "operation": "adopt",
            "provider_volume_id": "vol-existing",
            "confirmed": True,
        }
    )
    instance.verify_cache_volume("volume/one")
    instance.delete_cache_volume("volume/one")
    instance.delete_cache_volume(
        "volume/one",
        delete_provider=True,
        confirm_provider_volume_id="vol id/one",
    )

    assert calls == [
        ("GET", "/api/cache/status", None, 15),
        (
            "POST",
            "/api/cache/volumes",
            {
                "operation": "adopt",
                "provider_volume_id": "vol-existing",
                "confirmed": True,
            },
            60,
        ),
        ("POST", "/api/cache/volumes/volume%2Fone/verify", {}, 60),
        (
            "DELETE",
            "/api/cache/volumes/volume%2Fone?delete_provider=false",
            None,
            60,
        ),
        (
            "DELETE",
            "/api/cache/volumes/volume%2Fone?delete_provider=true&confirm_provider_volume_id=vol+id%2Fone",
            None,
            60,
        ),
    ]

def test_partition_capture_preserves_execution_list_once(tmp_path, monkeypatch):
    import partition_nodes as nodes
    import partition_protocol as protocol
    monkeypatch.setenv('COMFY_PARTITION_ROOT', str(tmp_path))
    schema = nodes.CloudPartitionOutput.define_schema()
    assert schema.is_input_list
    values = [{'rig_id': 'rig-a', 'case': 0}, {'rig_id': 'rig-b', 'case': 1}, [1, 2]]
    path = tmp_path / 'batch.part'
    nodes.CloudPartitionOutput.execute(values, ['motion'], [str(path)], ['UNIMATE_MOTION'])
    assert protocol.unpack_execution_values(protocol.load_bundle(path)) == values
    assert nodes.CloudPartitionInput.define_schema().outputs[0].options['is_output_list']
    assert nodes.CloudPartitionInput.execute('motion', str(path), 'UNIMATE_MOTION')[0] == values
    assert nodes.CloudPartitionExtract.define_schema().outputs[0].options['is_output_list']
    assert nodes.CloudPartitionExtract.execute({'values': {'motion': protocol.load_bundle(path)}}, 'motion', 'UNIMATE_MOTION')[0] == values


def test_partition_capture_rejects_mapped_controls(tmp_path, monkeypatch):
    import partition_nodes as nodes
    monkeypatch.setenv('COMFY_PARTITION_ROOT', str(tmp_path))
    with pytest.raises(ValueError, match='one'):
        nodes.CloudPartitionOutput.execute([1, 2], ['a', 'b'], [str(tmp_path / 'value.part')], ['INT'])
    assert not (tmp_path / 'value.part').exists()

def test_partition_gateway_captures_all_dynamic_execution_values(monkeypatch):
    import asyncio
    import partition_nodes as nodes
    import partition_protocol as protocol
    captured = {}
    def run(partition, inputs, **kwargs):
        captured.update(inputs=inputs, partition=partition, provider=kwargs['provider'])
        return {'values': {}}
    monkeypatch.setattr(nodes.client, 'get_config', lambda: {'cloud': {'on_prem_assets': []}})
    monkeypatch.setattr(nodes.client, 'run_comfyui_partition', run)
    cases = [{'rig_id': 'a'}, {'rig_id': 'b'}, [1, 2]]
    asyncio.run(nodes.CloudPartitionGateway.execute(
        ['{"schema":"comfy.partition.job.v1"}'], ['auto'], [60], input_0=cases))
    assert captured['provider'] == 'auto'
    assert protocol.unpack_execution_values(captured['inputs']['input_0']) == cases
    assert nodes.CloudPartitionGateway.define_schema().is_input_list


# === Phase 1: Python taint_guard, X-Cloud-Offload-Residency, local CAS, fleet ===

def test_taint_guard_blocks_raw_prompt_bypass_with_zero_uploads(monkeypatch):
    import asyncio
    import partition_nodes as nodes

    uploads = []
    preflights = []
    submits = []
    monkeypatch.setattr(nodes.client, 'upload_partition_artifact', lambda *a, **kw: uploads.append(a))
    monkeypatch.setattr(nodes.client, 'preflight_partition', lambda *a, **kw: preflights.append(a))
    monkeypatch.setattr(nodes.client, 'submit_partition', lambda *a, **kw: submits.append(a))
    monkeypatch.setattr(
        nodes.client,
        'get_config',
        lambda: {'cloud': {'on_prem_assets': ['nda_*.safetensors']}},
    )

    raw_partition = {
        'schema': 'comfy.partition.job.v1',
        'partition_id': 'raw-bypass',
        'residency': 'cloud',
        'workflow': {
            '1': {
                'class_type': 'CheckpointLoaderSimple',
                'inputs': {'ckpt_name': 'nda_client_model.safetensors'},
            }
        },
        'outputs': [],
    }
    for cloud_provider in ('runpod', 'vast', 'vast.ai'):
        with pytest.raises(CloudOffloadError, match='Refusing to send on-prem partition'):
            asyncio.run(
                nodes.CloudPartitionGateway.execute(
                    [json.dumps(raw_partition)],
                    [cloud_provider],
                    [60],
                )
            )

    # Incoming PartitionResult taint metadata also blocks cloud providers.
    clean_partition = {
        'schema': 'comfy.partition.job.v1',
        'partition_id': 'box-2',
        'workflow': {},
        'outputs': [],
    }
    tainted_upstream = [{'residency': 'on-prem', 'tainted': True, 'values': {}}]
    with pytest.raises(CloudOffloadError, match='incoming PartitionResult'):
        asyncio.run(
            nodes.CloudPartitionGateway.execute(
                [json.dumps(clean_partition)],
                ['runpod'],
                [60],
                input_0=tainted_upstream,
            )
        )

    assert uploads == []
    assert preflights == []
    assert submits == []


def test_taint_guard_fails_closed_when_config_unavailable(monkeypatch):
    import asyncio
    import partition_nodes as nodes

    monkeypatch.setattr(
        nodes.client,
        'get_config',
        lambda: (_ for _ in ()).throw(CloudOffloadError('coordinator down')),
    )
    monkeypatch.setattr(
        nodes.client,
        'run_comfyui_partition',
        lambda *a, **kw: pytest.fail('must not run without verified config'),
    )
    with pytest.raises(CloudOffloadError, match='cannot verify on-prem residency policy'):
        asyncio.run(
            nodes.CloudPartitionGateway.execute(
                ['{"schema":"comfy.partition.job.v1","workflow":{},"outputs":[]}'],
                ['runpod'],
                [60],
            )
        )


def test_taint_guard_routes_auto_to_fleet_and_stamps_partition_result(monkeypatch):
    import asyncio
    import partition_nodes as nodes

    captured = {}

    def run(partition, inputs, **kwargs):
        captured.update(partition=partition, provider=kwargs['provider'])
        return {'values': {}}

    monkeypatch.setattr(
        nodes.client,
        'get_config',
        lambda: {'cloud': {'on_prem_assets': ['nda_*']}},
    )
    monkeypatch.setattr(nodes.client, 'run_comfyui_partition', run)

    raw_partition = {
        'schema': 'comfy.partition.job.v1',
        'partition_id': 'box-1',
        'workflow': {'1': {'class_type': 'LoraLoader', 'inputs': {'lora_name': 'nda_lora.safetensors'}}},
        'outputs': [],
    }
    output = asyncio.run(
        nodes.CloudPartitionGateway.execute([json.dumps(raw_partition)], ['auto'], [60])
    )
    result = output[0]
    assert captured['provider'] == 'fleet'
    assert captured['partition']['residency'] == 'on-prem'
    assert result['residency'] == 'on-prem'
    assert result['tainted'] is True
    assert result['taint']['scope'] == 'derived'
    assert 'fleet' in nodes.CloudPartitionGateway.define_schema().inputs[1].options['options']


def test_upload_partition_artifact_sends_residency_header(tmp_path, monkeypatch):
    import requests as requests_mod

    bundle = tmp_path / 'input.part'
    bundle.write_bytes(b'payload')
    seen_headers = []

    class _FakeUploadResp:
        ok = True

        def json(self):
            return {'artifact_id': 'a' * 64}

    def fake_post(url, headers=None, data=None, files=None, timeout=None):
        seen_headers.append(dict(headers or {}))
        return _FakeUploadResp()

    monkeypatch.setattr(requests_mod, 'post', fake_post)
    c = CloudOffloadClient(base_url='http://127.0.0.1:11501')

    c.upload_partition_artifact(bundle, residency='on-prem')
    c.upload_partition_artifact(bundle, residency='cloud')
    c.upload_partition_artifact(bundle)

    assert [h['X-Cloud-Offload-Residency'] for h in seen_headers] == [
        'on-prem',
        'cloud',
        'cloud',
    ]


def test_on_prem_partition_registers_local_cas_instead_of_uploading_weights(tmp_path, monkeypatch):
    import hashlib
    import sys
    from types import SimpleNamespace

    ckpt = tmp_path / 'checkpoints' / 'huge.safetensors'
    ckpt.parent.mkdir()
    ckpt.write_bytes(b'6-20GiB-checkpoint-placeholder')
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    asset = {
        'category': 'checkpoints',
        'filename': 'huge.safetensors',
        'sha256': digest,
        'size': ckpt.stat().st_size,
        'format': 'safetensors',
    }
    monkeypatch.setitem(
        sys.modules,
        'folder_paths',
        SimpleNamespace(get_full_path=lambda cat, name: str(ckpt)),
    )

    c = CloudOffloadClient(base_url='http://127.0.0.1:11501')
    cas_calls = []
    uploaded_paths = []
    uploaded_residencies = []

    def fake_json(method, path, payload=None, **kwargs):
        if path == '/api/fleet/cas/register-local':
            cas_calls.append(payload)
            return {'registered': True, 'sha256': payload['sha256']}
        raise AssertionError(f'Unexpected _json call: {method} {path}')

    monkeypatch.setattr(c, '_json', fake_json)
    monkeypatch.setattr(
        c,
        'upload_partition_artifact',
        lambda path, residency='cloud': (
            uploaded_paths.append(Path(path).name)
            or uploaded_residencies.append(residency)
            or {'artifact_id': 'b' * 64}
        ),
    )
    monkeypatch.setattr(c, 'preflight_partition', lambda payload: preflight_report())
    monkeypatch.setattr(c, 'submit_partition', lambda payload: {'job_id': 'job-fleet-1'})
    monkeypatch.setattr(c, 'job_status', lambda job_id: {'status': 'completed', 'result': {'output_artifacts': {}}})
    monkeypatch.setattr(c, 'job_events', lambda *a, **kw: {'events': []})

    c.run_comfyui_partition(
        {
            'schema': 'comfy.partition.job.v1',
            'partition_id': 'p-fleet',
            'residency': 'on-prem',
            'assets': [asset],
            'workflow': {},
            'outputs': [],
        },
        {'input_0000': 42},
        provider='fleet',
    )

    assert len(cas_calls) == 1
    assert cas_calls[0]['sha256'] == digest
    assert cas_calls[0]['local_path'] == str(ckpt.resolve())
    assert cas_calls[0]['size'] == ckpt.stat().st_size
    assert isinstance(cas_calls[0]['mtime_ns'], int)
    # Boundary input bundle is uploaded with on-prem residency, NOT the checkpoint file.
    assert uploaded_paths == ['input_0000.part']
    assert uploaded_residencies == ['on-prem']


def test_register_local_cas_falls_back_cleanly_on_404(tmp_path, monkeypatch):
    import hashlib
    import sys
    from types import SimpleNamespace

    ckpt = tmp_path / 'checkpoints' / 'model.safetensors'
    ckpt.parent.mkdir()
    ckpt.write_bytes(b'model-data')
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    asset = {'category': 'checkpoints', 'filename': 'model.safetensors', 'sha256': digest}
    monkeypatch.setitem(
        sys.modules,
        'folder_paths',
        SimpleNamespace(get_full_path=lambda cat, name: str(ckpt)),
    )

    c = CloudOffloadClient(base_url='http://127.0.0.1:11501')

    def fake_json(method, path, payload=None, **kwargs):
        raise CloudOffloadError('Not Found', status=404)

    monkeypatch.setattr(c, '_json', fake_json)
    assert (
        c.register_local_cas_asset(
            sha256=digest,
            local_path=str(ckpt),
            size=ckpt.stat().st_size,
            mtime_ns=ckpt.stat().st_mtime_ns,
        )
        is None
    )

    uploads = []
    monkeypatch.setattr(c, 'partition_artifact_exists', lambda artifact_id: False)
    monkeypatch.setattr(
        c,
        'upload_partition_artifact',
        lambda path, residency='cloud': uploads.append((Path(path), residency)) or {'artifact_id': digest},
    )
    preflight_calls = []

    def preflight(payload):
        preflight_calls.append(payload)
        if len(preflight_calls) == 1:
            return {'status': 'blocked', 'blockers': [{'code': 'unresolved_assets', 'details': {'assets': [asset]}}]}
        return preflight_report()

    monkeypatch.setattr(c, 'preflight_partition', preflight)
    monkeypatch.setattr(c, 'submit_partition', lambda payload: {'job_id': 'job-1'})
    monkeypatch.setattr(c, 'job_status', lambda job_id: {'status': 'completed', 'result': {'output_artifacts': {}}})
    monkeypatch.setattr(c, 'job_events', lambda *a, **kw: {'events': []})

    c.run_comfyui_partition(
        {'schema': 'comfy.partition.job.v1', 'partition_id': 'p', 'residency': 'on-prem', 'assets': [asset]},
        {},
        provider='fleet',
    )
    assert uploads == [(ckpt, 'on-prem')]


def test_fleet_nodes_client_calls_coordinator_route(monkeypatch):
    calls = []
    monkeypatch.setattr(
        client_module.CloudOffloadClient,
        '_json',
        lambda self, method, path, **kwargs: calls.append((method, path)) or {'nodes': [{'node_id': 'nucbox-strixhalo'}]},
    )
    instance = CloudOffloadClient('http://coordinator.invalid')
    assert instance.fleet_nodes() == {'nodes': [{'node_id': 'nucbox-strixhalo'}]}
    assert calls == [('GET', '/api/fleet/nodes')]


def test_reservation_and_partition_group_client_methods(monkeypatch):
    calls = []

    def fake_json(self, method, path, payload=None, **kwargs):
        calls.append((method, path, payload))
        return {'ok': True}

    monkeypatch.setattr(client_module.CloudOffloadClient, '_json', fake_json)
    c = CloudOffloadClient('http://coordinator.invalid')
    c.list_reservations()
    c.stop_reservation('res-1')
    c.submit_partition_group({'group_id': 'grp-1'})
    c.partition_group_status('grp-1')
    c.cancel_partition_group('grp-1')
    c.cancel_partition_group('grp-1', chunk_index=2)

    assert calls == [
        ('GET', '/api/reservations', None),
        ('POST', '/api/reservations/res-1/stop', {}),
        ('POST', '/api/partition-groups', {'group_id': 'grp-1'}),
        ('GET', '/api/partition-groups/grp-1', None),
        ('POST', '/api/partition-groups/grp-1/cancel', {}),
        ('POST', '/api/partition-groups/grp-1/cancel', {'chunk_index': 2}),
    ]


def test_run_comfyui_partition_multi_slot_group_slices_and_reassembles(monkeypatch, tmp_path):
    import torch
    from partition_protocol import dump_bundle, pack_execution_values, unpack_execution_values

    c = CloudOffloadClient(base_url='http://127.0.0.1:11501')
    stored = {}

    def fake_upload(path, residency='cloud'):
        content = Path(path).read_bytes()
        aid = f'art-{len(stored)}-{residency}'
        stored[aid] = (content, residency)
        return {'artifact_id': aid}

    def fake_download(artifact_id, path, residency='cloud'):
        content, expected_residency = stored[artifact_id]
        assert residency == expected_residency
        Path(path).write_bytes(content)
        return Path(path)

    preflight_calls = []
    group_submissions = []

    def fake_preflight(payload):
        preflight_calls.append(payload)
        return {
            'schema': 'cloud-offload.preflight.v1',
            'preflight_id': 'pf-1',
            'manifest_digest': 'sha256:' + 'd' * 64,
            'status': 'ready',
            'recommendation': {'candidate_id': 'cand-1', 'plan_id': 'plan-k2', 'total_slots': 2},
            'candidates': [{'candidate_id': 'cand-1', 'provider': 'runpod', 'gpu_type': 'RTX 4090'}],
            'scaling_curve': [
                {'plan_id': 'plan-k2', 'candidate_id': 'cand-1', 'total_slots': 2, 'chunk_size': 2, 'chunks': 2}
            ],
            'confirmation': {'required': True, 'countdown_seconds': 0},
        }

    def fake_submit_group(payload):
        group_submissions.append(payload)
        # Prepare deterministic chunk outputs for chunks 0 and 1
        for chunk in payload['chunks']:
            idx = chunk['chunk_index']
            t = torch.full((2, 4, 4, 3), float(idx + 1))
            out_path = tmp_path / f'out-{idx}.part'
            dump_bundle(pack_execution_values([t]), out_path)
            stored[f'out-art-{idx}'] = (out_path.read_bytes(), 'cloud')
        return {'group_id': payload['group_id'], 'status': 'queued'}

    monkeypatch.setattr(c, 'upload_partition_artifact', fake_upload)
    monkeypatch.setattr(c, 'download_partition_artifact', fake_download)
    monkeypatch.setattr(c, 'preflight_partition', fake_preflight)
    monkeypatch.setattr(c, 'submit_partition_group', fake_submit_group)
    monkeypatch.setattr(
        c,
        'partition_group_status',
        lambda gid: {
            'group_id': gid,
            'status': 'completed',
            'chunks': [
                {'chunk_index': 0, 'status': 'completed', 'result': {'output_artifacts': {'output_0000': 'out-art-0'}}},
                {'chunk_index': 1, 'status': 'completed', 'result': {'output_artifacts': {'output_0000': 'out-art-1'}}},
            ],
        },
    )
    monkeypatch.setattr(client_module.time, 'sleep', lambda s: None)

    partition = {
        'schema': 'comfy.partition.job.v1',
        'partition_id': 'part-sdxl',
        'execution_contract': {'execution_list_eligible': True, 'tensor_batch_auto_safe': True, 'detected_batch_size': 4},
        'workflow': {
            '1': {'class_type': 'EmptyLatentImage', 'inputs': {'batch_size': 4, 'width': 64, 'height': 64}},
            '2': {'class_type': 'KSampler', 'inputs': {'latent_image': ['1', 0], 'seed': 77}},
            'out': {'class_type': 'CloudPartitionOutput', 'inputs': {'value': ['2', 0], 'boundary_key': 'output_0000'}},
        },
        'inputs': [],
        'outputs': [{'key': 'output_0000', 'type': 'IMAGE'}],
    }

    res = c.run_comfyui_partition(
        partition,
        {},
        provider='runpod',
        routing_mode='cloud_fastest',
        sharding_mode='auto_safe',
        max_slots=4,
        idle_ttl_seconds=300,
        confirmation_callback=lambda r: {
            'action': 'start_now',
            'candidate_id': 'cand-1',
            'plan_id': 'plan-k2',
            'selected_slots': 2,
            'idle_ttl_seconds': 300,
        },
    )

    assert preflight_calls[0]['work_units'] == 4
    assert preflight_calls[0]['batch_size'] == 4
    assert preflight_calls[0]['max_slots'] == 4
    assert preflight_calls[0]['routing_mode'] == 'cloud_fastest'
    assert preflight_calls[0]['idle_ttl_seconds'] == 300
    assert len(group_submissions) == 1
    assert len(group_submissions[0]['chunks']) == 2
    assert group_submissions[0]['selected_slots'] == 2
    assert group_submissions[0]['idle_ttl_seconds'] == 300

    out_imgs = unpack_execution_values(res['values']['output_0000'])
    assert len(out_imgs) == 1
    assert out_imgs[0].shape == (4, 4, 4, 3)
    assert torch.all(out_imgs[0][:2] == 1.0)
    assert torch.all(out_imgs[0][2:] == 2.0)
