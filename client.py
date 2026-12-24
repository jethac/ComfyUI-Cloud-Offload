"""HTTP client for the standalone Cloud Offload coordinator service.

This module owns everything the partition system needs to talk to the
coordinator (repo ``cloud-offload``, Python package ``cloud_offload``): service
discovery, the thin HTTP client, artifact upload/download, job polling, and the
file-artifact restore helpers used when a cloud partition returns a mesh or a
3D file.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import os
import shutil
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Optional


OLLAMA_PORT = 11434
DEFAULT_COORDINATOR_PORT = 11435
SERVICE_NAME = "cloud-offload"
URL_ENV = "CLOUD_OFFLOAD_URL"
TOKEN_ENV = "CLOUD_OFFLOAD_TOKEN"
SERVICE_FILE_ENV = "CLOUD_OFFLOAD_SERVICE_FILE"
HEALTH_TIMEOUT = 0.1
PARTITION_MEDIA_TYPE = "application/vnd.comfy.partition+zip"
# Fallback only. The selectable list is discovered from the coordinator's
# /api/providers route so that plugin-registered connectors appear without a
# node-pack release; this is used when the coordinator is unreachable.
FALLBACK_PROVIDERS = ["auto", "fleet", "runpod", "vast.ai"]
PROVIDER_CACHE_SECONDS = 30


class CloudOffloadError(RuntimeError):
    """Raised when the Cloud Offload coordinator is unavailable or rejects a request."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}
        self.status = status


def _url_port(url: str) -> int | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.port is not None:
        return parsed.port
    if parsed.scheme == "http":
        return 80
    if parsed.scheme == "https":
        return 443
    return None


def _normalize_url(url: str, source: str) -> str:
    normalized = url.rstrip("/")
    if _url_port(normalized) == OLLAMA_PORT:
        raise RuntimeError(
            f"{source} resolves to port {OLLAMA_PORT}, which is reserved for Ollama"
        )
    return normalized


def _read_token(path: str | None = None) -> str | None:
    configured = os.environ.get(TOKEN_ENV)
    if configured:
        return configured.strip()
    if not path:
        return None
    try:
        token = Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


def _is_healthy(url: str, token: str | None = None) -> bool:
    request = urllib.request.Request(
        f"{_normalize_url(url, 'Cloud Offload coordinator')}/api/health"
    )
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=HEALTH_TIMEOUT) as response:
            if response.status != 200:
                return False
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return False
    return payload.get("name") == SERVICE_NAME and payload.get("status") == "ok"


def discover_service(require_healthy: bool = False) -> Dict[str, Any]:
    """Resolve the coordinator URL and token.

    Discovery order: ``CLOUD_OFFLOAD_URL`` env var, then
    ``~/.cloud-offload/service.json``, then the localhost default. Port
    ``11434`` (Ollama) is never used.
    """
    configured = os.environ.get(URL_ENV)
    if configured:
        url = _normalize_url(configured, URL_ENV)
        token = _read_token()
        if require_healthy and not _is_healthy(url, token):
            raise RuntimeError(f"Cloud Offload coordinator is not healthy at {url}")
        return {"url": url, "token": token}

    service_file = Path(
        os.environ.get(
            SERVICE_FILE_ENV, Path.home() / ".cloud-offload" / "service.json"
        )
    )
    try:
        service_info = json.loads(service_file.read_text(encoding="utf-8"))
        service_port = service_info.get("port")
        if isinstance(service_port, str) and service_port.isdigit():
            service_port = int(service_port)
        if isinstance(service_port, int) and service_port == OLLAMA_PORT:
            raise RuntimeError(
                f"{service_file} resolves to port {OLLAMA_PORT}, which is reserved for Ollama"
            )
        if isinstance(service_info.get("url"), str):
            url = _normalize_url(service_info["url"], str(service_file))
            token = _read_token(service_info.get("token_path"))
            if not require_healthy or _is_healthy(url, token):
                return {"url": url, "token": token}
    except FileNotFoundError:
        pass
    except json.JSONDecodeError:
        pass

    if require_healthy:
        raise RuntimeError("No healthy Cloud Offload coordinator found")

    return {"url": f"http://127.0.0.1:{DEFAULT_COORDINATOR_PORT}", "token": None}


def discover_url() -> str:
    return discover_service()["url"]


def _throw_if_processing_interrupted() -> None:
    """Forward ComfyUI cancellation to the coordinator without requiring ComfyUI in tests."""
    try:
        import comfy.model_management
    except ImportError:
        return
    comfy.model_management.throw_exception_if_processing_interrupted()


def _file_3d_glb(path: Path):
    try:
        from comfy_api.latest import Types
    except ImportError:
        return str(path)
    return Types.File3D(str(path), "glb")


class CloudMeshArtifact:
    """File-backed mesh object restored from a cloud partition result."""

    def __init__(self, path: Path, stats: Optional[Dict[str, Any]] = None):
        self.path = Path(path)
        self.stats = stats or {}
        self.vertices = range(int(self.stats.get("vertices") or 0))
        self.faces = range(int(self.stats.get("faces") or 0))
        visual_kind = self.stats.get("visual_kind")
        self.visual = (
            type("Visual", (), {"kind": visual_kind})() if visual_kind else None
        )

    def export(self, path: str, *args, **kwargs) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.path, destination)


def restore_partition_files(result: dict) -> dict:
    """Materialize runner output files under the permitted local output root."""
    import base64
    import binascii
    import re
    from pathlib import PureWindowsPath
    import folder_paths
    root = Path(folder_paths.get_output_directory()).resolve()
    job_id = str(result.get("job_id") or "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
        raise CloudOffloadError("Invalid partition job identity")
    job_relative = f"cloud_offload/{job_id}"
    job_directory = (root / job_relative).resolve()
    if not job_directory.is_relative_to(root):
        raise CloudOffloadError("Partition output escapes output directory")
    ui = {}
    for item in result.get("files") or []:
        filename = str(item.get("filename") or "")
        if not filename or filename in (".", "..") or any(c in filename for c in ("/", "\\", ":")):
            raise CloudOffloadError("Invalid partition output filename")
        subfolder = str(item.get("subfolder") or "").replace("\\", "/")
        pure = PureWindowsPath(subfolder)
        if pure.drive or pure.root or ".." in pure.parts:
            raise CloudOffloadError("Invalid partition output subfolder")
        relative = f"{job_relative}/{subfolder}".rstrip("/")
        directory = (root / relative).resolve()
        if not directory.is_relative_to(job_directory):
            raise CloudOffloadError("Partition output subfolder escapes job directory")
        try:
            data = base64.b64decode(item.get("data") or "", validate=True)
        except (ValueError, binascii.Error) as exc:
            raise CloudOffloadError("Invalid partition file data") from exc
        path = (directory / filename).resolve()
        if not path.is_relative_to(job_directory):
            raise CloudOffloadError("Partition output escapes output directory")
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        key = item.get("output_kind") if item.get("output_kind") in ("3d", "files", "images") else "files"
        ui.setdefault(key, []).append({"filename": filename, "subfolder": relative, "type": "output"})
    return ui


class CloudOffloadClient:
    """Small HTTP client for the Cloud Offload coordinator service.

    Only the client-facing coordinator routes are used: ``/api/health``,
    ``/api/status``, ``/api/partitions``, ``/api/workflows``,
    ``/api/artifacts[/{id}]``, and ``/api/jobs/{id}[/events|/cancel]``.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: int = 600):
        self._configured_base_url = base_url
        self.token: Optional[str] = _read_token() if base_url else None
        self.base_url = (
            _normalize_url(base_url, "CloudOffloadClient")
            if base_url
            else discover_url()
        )
        self.timeout = timeout
        self._provider_cache: tuple[float, list[str]] | None = None

    def _refresh_base_url(self) -> None:
        if self._configured_base_url is None:
            # Do not health-gate every request. The request itself remains the
            # authoritative availability check.
            service = discover_service(require_healthy=False)
            self.base_url = service["url"]
            self.token = service.get("token")

    def _headers(self, headers: Dict[str, str]) -> Dict[str, str]:
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _url(self, path: str, query: Optional[Dict[str, Any]] = None) -> str:
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        return url

    def _json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        query: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None,
    ) -> Any:
        try:
            self._refresh_base_url()
        except RuntimeError as exc:
            raise CloudOffloadError(str(exc)) from exc
        data = None
        headers = self._headers({"Accept": "application/json"})
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self._url(path, query=query),
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(
                request, timeout=timeout or self.timeout
            ) as response:
                body = response.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            detail = exc.reason
            error_code = None
            error_details: Dict[str, Any] = {}
            try:
                payload = json.loads(exc.read().decode("utf-8"))
                error = payload.get("error", {})
                detail = error.get("message") or payload.get("detail", detail)
                error_code = error.get("code")
                if isinstance(error.get("details"), dict):
                    error_details = error["details"]
                # The coordinator puts actionable lists (provider spec problems,
                # for one) in details rather than the message; carry them across
                # so the caller can show what actually went wrong.
                problems = (error.get("details") or {}).get("problems")
                if isinstance(problems, list) and problems:
                    detail = f"{detail}: " + "; ".join(str(item) for item in problems)
            except Exception:
                pass
            raise CloudOffloadError(
                f"Cloud Offload coordinator error: {detail}",
                code=error_code,
                details=error_details,
                status=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            reason = getattr(exc, "reason", exc)
            raise CloudOffloadError(
                f"Cloud Offload coordinator unavailable at {self.base_url}: {reason}"
            ) from exc

    # -- Health / status -------------------------------------------------

    def health(self) -> Dict[str, Any]:
        return self._json("GET", "/api/health", timeout=10)

    def status(self) -> Dict[str, Any]:
        return self._json("GET", "/api/status", timeout=15)

    def providers(self) -> Dict[str, Any]:
        return self._json("GET", "/api/providers", timeout=15)

    def fleet_nodes(self) -> Dict[str, Any]:
        """List enrolled on-prem fleet nodes from the coordinator."""
        return self._json("GET", "/api/fleet/nodes", timeout=10)

    def get_config(self) -> Dict[str, Any]:
        """Read non-secret coordinator configuration (never includes keys)."""
        return self._json("GET", "/api/config", timeout=15)

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Patch non-secret coordinator policy (e.g. the hourly-rate ceiling).

        The coordinator refuses secret fields; credentials go through
        ``provider_action``.
        """
        return self._json("POST", "/api/config", payload=updates, timeout=15)

    # -- Durable prepared-state storage ---------------------------------

    def cache_status(self) -> Dict[str, Any]:
        """Read secret-free prepared-storage policy, volume health and benefit."""
        return self._json("GET", "/api/cache/status", timeout=15)

    def set_cache_s3_credentials(
        self, credentials: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Write the dedicated RunPod S3 pair to the coordinator keychain."""
        return self._json(
            "POST", "/api/cache/s3-credentials", payload=credentials, timeout=30
        )

    def create_or_adopt_cache_volume(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Perform one explicitly confirmed managed create or volume adoption."""
        return self._json(
            "POST", "/api/cache/volumes", payload=request, timeout=60
        )

    def verify_cache_volume(self, volume_id: str) -> Dict[str, Any]:
        encoded = urllib.parse.quote(str(volume_id), safe="")
        return self._json(
            "POST", f"/api/cache/volumes/{encoded}/verify", payload={}, timeout=60
        )

    def delete_cache_volume(
        self,
        volume_id: str,
        *,
        delete_provider: bool = False,
        confirm_provider_volume_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        encoded = urllib.parse.quote(str(volume_id), safe="")
        query = urllib.parse.urlencode(
            {
                "delete_provider": str(bool(delete_provider)).lower(),
                **(
                    {"confirm_provider_volume_id": confirm_provider_volume_id}
                    if confirm_provider_volume_id is not None
                    else {}
                ),
            }
        )
        return self._json(
            "DELETE", f"/api/cache/volumes/{encoded}?{query}", timeout=60
        )

    def provider_action(
        self, provider: str, action: str, payload: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        """Administer one connector: credentials, settings, or a test probe."""
        if action not in {"credentials", "settings", "test"}:
            raise CloudOffloadError(f"Unsupported provider action: {action}")
        return self._json(
            "POST",
            f"/api/providers/{urllib.parse.quote(provider)}/{action}",
            payload=payload or {},
            timeout=30,
        )

    # -- Declarative provider specs --------------------------------------

    def provider_specs(self) -> Dict[str, Any]:
        """List the declarative provider specs the coordinator has on disk."""
        return self._json("GET", "/api/providers/specs", timeout=15)

    def provider_spec(self, name: str) -> Dict[str, Any]:
        """Fetch one provider spec by name."""
        return self._json(
            "GET", f"/api/providers/specs/{urllib.parse.quote(name, safe='')}", timeout=15
        )

    def save_provider_spec(self, name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Create or replace a provider spec. The coordinator validates first."""
        return self._json(
            "PUT",
            f"/api/providers/specs/{urllib.parse.quote(name, safe='')}",
            payload=spec,
            timeout=30,
        )

    def delete_provider_spec(self, name: str) -> Dict[str, Any]:
        """Delete a user provider spec."""
        return self._json(
            "DELETE", f"/api/providers/specs/{urllib.parse.quote(name, safe='')}", timeout=15
        )

    def validate_provider_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Check a spec without writing it or contacting the provider."""
        return self._json(
            "POST", "/api/providers/specs/validate", payload=spec, timeout=15
        )

    def dry_run_provider_spec(
        self, spec: Dict[str, Any], api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """Probe a spec's offers endpoint before saving it.

        Read-only on the provider's side. ``api_key`` is passed through for that
        one probe; the coordinator neither stores nor echoes it, and ComfyUI
        never writes it anywhere.
        """
        payload: Dict[str, Any] = {"spec": spec}
        if api_key:
            payload["api_key"] = api_key
        return self._json(
            "POST", "/api/providers/specs/dry-run", payload=payload, timeout=60
        )

    def provider_names(self) -> list[str]:
        """Selectable provider names, newest registry state first.

        Node definitions are built at import time, so a failure here must not
        break node registration: fall back to the built-in names.
        """
        now = time.monotonic()
        cached = self._provider_cache
        if cached and now - cached[0] < PROVIDER_CACHE_SECONDS:
            return list(cached[1])
        try:
            payload = self.providers()
            names = [
                str(entry["provider"])
                for entry in payload.get("providers") or []
                if entry.get("provider")
            ]
        except Exception:
            names = []
        resolved = ["auto", *dict.fromkeys(names)] if names else list(FALLBACK_PROVIDERS)
        self._provider_cache = (now, resolved)
        return list(resolved)

    # -- Job submission --------------------------------------------------

    def submit_workflow(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._json("POST", "/api/workflows", payload=payload, timeout=30)

    def submit_partition(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._json("POST", "/api/partitions", payload=payload, timeout=30)

    def submit_partition_group(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._json("POST", "/api/partition-groups", payload=payload, timeout=30)

    def partition_group_status(self, group_id: str) -> Dict[str, Any]:
        return self._json(
            "GET",
            f"/api/partition-groups/{urllib.parse.quote(str(group_id), safe='')}",
            timeout=15,
        )

    def cancel_partition_group(
        self, group_id: str, chunk_index: int | None = None
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = (
            {"chunk_index": int(chunk_index)} if chunk_index is not None else {}
        )
        return self._json(
            "POST",
            f"/api/partition-groups/{urllib.parse.quote(str(group_id), safe='')}/cancel",
            payload=payload,
            timeout=15,
        )

    def list_reservations(self) -> Dict[str, Any]:
        return self._json("GET", "/api/reservations", timeout=15)

    def stop_reservation(self, reservation_id: str) -> Dict[str, Any]:
        return self._json(
            "POST",
            f"/api/reservations/{urllib.parse.quote(str(reservation_id), safe='')}/stop",
            payload={},
            timeout=30,
        )

    def preflight_partition(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._json("POST", "/api/preflight", payload=payload, timeout=120)

    def preflight_workflow(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._json("POST", "/api/preflight", payload=payload, timeout=120)

    # -- Artifacts -------------------------------------------------------

    def partition_artifact_exists(
        self, artifact_id: str, *, residency: str = "cloud"
    ) -> bool:
        import requests
        self._refresh_base_url()
        normalized_residency = "on-prem" if str(residency or "").strip().lower() == "on-prem" else "cloud"
        response = requests.head(
            self._url(f"/api/artifacts/{urllib.parse.quote(artifact_id)}"),
            headers=self._headers({"X-Cloud-Offload-Residency": normalized_residency}),
            timeout=30,
        )
        if response.status_code in (404, 405):
            return False
        if not response.ok:
            raise CloudOffloadError(f"Cloud Offload artifact lookup failed: {response.status_code}")
        return True

    def _verify_declared_assets(self, assets) -> None:
        try:
            from .asset_manifest import resolve_local_asset
            from .partition_protocol import bundle_sha256
        except ImportError:
            from asset_manifest import resolve_local_asset
            from partition_protocol import bundle_sha256
        for asset in assets:
            path = resolve_local_asset(asset["category"], asset["filename"])
            if path is not None and bundle_sha256(path) != asset["sha256"]:
                raise CloudOffloadError(f"Declared asset changed since compilation: {asset['filename']}")

    def _upload_artifact_with_residency(
        self, path: str | Path, residency: str = "cloud"
    ) -> Dict[str, Any]:
        fn = self.upload_partition_artifact
        sig = inspect.signature(fn)
        if "residency" in sig.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        ):
            return fn(path, residency=residency)
        return fn(path)

    def register_local_cas_asset(
        self,
        *,
        sha256: str,
        local_path: str,
        size: int,
        mtime_ns: int,
    ) -> Dict[str, Any] | None:
        """Register a local model file on Private-Plane CAS instead of uploading.

        Returns ``None`` if the coordinator is older and returns HTTP 404.
        """
        try:
            return self._json(
                "POST",
                "/api/fleet/cas/register-local",
                payload={
                    "sha256": str(sha256),
                    "local_path": str(local_path),
                    "size": int(size),
                    "mtime_ns": int(mtime_ns),
                },
                timeout=30,
            )
        except CloudOffloadError as exc:
            if exc.status == 404:
                return None
            raise

    def _register_local_cas_assets(
        self, assets: list[dict[str, Any]]
    ) -> tuple[set[str], list[dict[str, Any]]]:
        if not assets:
            return set(), []
        try:
            from .asset_manifest import local_cas_entry
        except ImportError:
            from asset_manifest import local_cas_entry
        self._verify_declared_assets(assets)
        registered: set[str] = set()
        fallback: list[dict[str, Any]] = []
        for asset in assets:
            entry = local_cas_entry(
                asset["category"],
                asset["filename"],
                sha256=asset.get("sha256"),
            )
            if entry is None:
                fallback.append(asset)
                continue
            response = self.register_local_cas_asset(
                sha256=entry["sha256"],
                local_path=entry["local_path"],
                size=entry["size"],
                mtime_ns=entry["mtime_ns"],
            )
            if response is None:
                fallback.append(asset)
            else:
                registered.add(entry["sha256"])
        return registered, fallback

    def _upload_declared_assets(self, assets, *, residency: str = "cloud") -> None:
        try:
            from .asset_manifest import resolve_local_asset
        except ImportError:
            from asset_manifest import resolve_local_asset
        self._verify_declared_assets(assets)
        for asset in assets:
            digest = asset["sha256"]
            path = resolve_local_asset(asset["category"], asset["filename"])
            if path is None or self.partition_artifact_exists(digest):
                continue
            uploaded = self._upload_artifact_with_residency(path, residency)
            if uploaded.get("artifact_id") != digest:
                raise CloudOffloadError("Declared asset upload digest mismatch")

    def upload_partition_artifact(
        self, path: str | Path, *, residency: str = "cloud"
    ) -> Dict[str, Any]:
        """Stream a bundle to the coordinator without base64 or loading it all into memory."""
        import requests

        normalized_residency = str(residency or "cloud").strip().lower()
        if normalized_residency not in {"cloud", "on-prem"}:
            raise CloudOffloadError(f"Invalid artifact residency: {residency!r}")
        self._refresh_base_url()
        path = Path(path)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        with path.open("rb") as handle:
            response = requests.post(
                self._url("/api/artifacts"),
                headers=self._headers(
                    {
                        "Accept": "application/json",
                        "X-Cloud-Offload-Residency": normalized_residency,
                    }
                ),
                data={"sha256": digest.hexdigest()},
                files={"file": (path.name, handle, PARTITION_MEDIA_TYPE)},
                timeout=max(120, self.timeout),
            )
        if not response.ok:
            raise CloudOffloadError(f"Cloud Offload artifact upload failed: {response.text}")
        return response.json()

    def download_partition_artifact(
        self, artifact_id: str, path: str | Path, *, residency: str = "cloud"
    ) -> Path:
        """Stream and verify a content-addressed bundle from the coordinator."""
        import requests

        self._refresh_base_url()
        normalized_residency = "on-prem" if str(residency or "").strip().lower() == "on-prem" else "cloud"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(
            self._url(f"/api/artifacts/{urllib.parse.quote(artifact_id)}"),
            headers=self._headers(
                {
                    "Accept": PARTITION_MEDIA_TYPE,
                    "X-Cloud-Offload-Residency": normalized_residency,
                }
            ),
            stream=True,
            timeout=max(120, self.timeout),
        )
        if not response.ok:
            raise CloudOffloadError(f"Cloud Offload artifact download failed: {response.text}")
        digest = hashlib.sha256()
        with path.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    digest.update(chunk)
                    handle.write(chunk)
        if digest.hexdigest() != artifact_id:
            path.unlink(missing_ok=True)
            raise CloudOffloadError(f"Cloud Offload artifact digest mismatch: {artifact_id}")
        return path

    # -- Jobs ------------------------------------------------------------

    def job_visibility(
        self, limit: int = 50, active_only: bool = False
    ) -> Dict[str, Any]:
        """Read the coordinator's allow-listed, reloadable Cloud Jobs view."""
        return self._json(
            "GET",
            "/api/job-visibility",
            query={
                "limit": max(1, min(200, int(limit))),
                "active_only": str(bool(active_only)).lower(),
            },
            timeout=10,
        )

    def job_status(self, job_id: str) -> Dict[str, Any]:
        return self._json(
            "GET", f"/api/jobs/{urllib.parse.quote(job_id)}", timeout=10
        )

    def job_events(self, job_id: str, after: int = 0, limit: int = 200) -> Dict[str, Any]:
        return self._json(
            "GET",
            f"/api/jobs/{urllib.parse.quote(job_id)}/events",
            query={"after": max(0, int(after)), "limit": int(limit)},
            timeout=10,
        )

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        return self._json(
            "POST", f"/api/jobs/{urllib.parse.quote(job_id)}/cancel", timeout=10
        )

    # -- High-level flows ------------------------------------------------

    def run_comfyui_workflow(
        self,
        payload: Dict[str, Any],
        *,
        progress_callback: Any | None = None,
        cancellation_event: threading.Event | None = None,
        confirmation_callback: Any | None = None,
    ) -> Dict[str, Any]:
        """Preflight, confirm, run, and observe one whole-workflow capsule."""

        workflow = payload.get("workflow") or {}
        inputs = payload.get("inputs") or {}
        capsule = payload.get("capsule") or {
            "schema": "comfy.workflow.capsule.v1",
            "workflow": workflow,
            "runner": payload.get("runner")
            or {"profile": "comfyui", "gpu_type": "any", "min_gpu_ram_gb": 16},
            "residency": payload.get("residency") or "cloud",
            "assets": payload.get("assets") or [],
            "node_packs": payload.get("node_packs") or [],
            "inputs": [
                {"name": str(filename), "kind": "image", "required": True}
                for filename in sorted(inputs)
            ],
            "outputs": payload.get("outputs") or [],
            "environment": payload.get("environment") or {},
            "dynamic_behavior": payload.get("dynamic_behavior")
            or {"declared": False, "requirements": []},
        }
        provider = str(payload.get("provider") or "auto")
        residency = (
            "on-prem"
            if str(capsule.get("residency") or "cloud").strip().lower() == "on-prem"
            or provider.strip().lower() == "fleet"
            else "cloud"
        )
        timeout_seconds = int(payload.get("timeout_seconds") or self.timeout)
        if cancellation_event is not None and cancellation_event.is_set():
            raise CloudOffloadError("Cloud workflow was cancelled before rental")
        _throw_if_processing_interrupted()

        with tempfile.TemporaryDirectory(prefix="cloud-offload-workflow-") as temporary:
            root = Path(temporary).resolve()
            input_artifacts: Dict[str, str] = {}
            for filename, encoded in inputs.items():
                name = str(filename)
                if Path(name).name != name or "/" in name or "\\" in name:
                    raise CloudOffloadError(f"Invalid workflow input name: {name!r}")
                try:
                    content = base64.b64decode(str(encoded), validate=True)
                except ValueError as exc:
                    raise CloudOffloadError(
                        f"Invalid base64 workflow input: {name}"
                    ) from exc
                path = root / name
                path.write_bytes(content)
                uploaded = self._upload_artifact_with_residency(path, residency)
                input_artifacts[name] = uploaded["artifact_id"]
            if progress_callback is not None:
                progress_callback({"type": "preflight_started", "overall_progress": 0})
            report = self.preflight_workflow(
                {
                    "capsule": capsule,
                    "input_artifacts": input_artifacts,
                    "provider": provider,
                }
            )
            while True:
                state = str(report.get("status") or "")
                if state not in {"ready", "ready_with_preparation"}:
                    issues = report.get("blockers") or report.get("unknowns") or []
                    messages = [
                        str(item.get("message") or item.get("code") or "")
                        for item in issues
                        if isinstance(item, dict)
                    ]
                    detail = "; ".join(item for item in messages if item)
                    raise CloudOffloadError(
                        "Cloud Offload workflow preflight is not ready"
                        + (f": {detail}" if detail else "")
                    )
                recommendation = report.get("recommendation") or {}
                candidate_id = str(recommendation.get("candidate_id") or "")
                confirmation = report.get("confirmation") or {}
                needs_decision = bool(confirmation.get("required")) or not candidate_id
                if progress_callback is not None:
                    progress_callback(
                        {
                            "type": "preflight_ready",
                            "overall_progress": 0,
                            "candidate_count": len(report.get("candidates") or []),
                            "confirmation_required": needs_decision,
                        }
                    )
                if needs_decision:
                    if confirmation_callback is None:
                        raise CloudOffloadError(
                            "Cloud Offload rental confirmation requires an active browser"
                        )
                    decision = confirmation_callback(report)
                else:
                    decision = {
                        "action": "policy_skip",
                        "candidate_id": candidate_id,
                        "dont_show_again": False,
                    }
                if str(decision.get("action") or "") == "cancel":
                    raise CloudOffloadError(
                        "Cloud workflow was cancelled before GPU rental"
                    )
                candidate_id = str(decision.get("candidate_id") or candidate_id)
                valid_candidates = {
                    str(item.get("candidate_id") or "")
                    for item in report.get("candidates") or []
                }
                if not candidate_id or candidate_id not in valid_candidates:
                    raise CloudOffloadError(
                        "The selected GPU is not in the current preflight report"
                    )
                submit_payload = {
                    "capsule": capsule,
                    "input_artifacts": input_artifacts,
                    "provider": provider,
                    "timeout_seconds": timeout_seconds,
                    "preflight_id": report["preflight_id"],
                    "manifest_digest": report["manifest_digest"],
                    "candidate_id": candidate_id,
                    "confirmation_action": str(
                        decision.get("action") or "policy_skip"
                    ),
                }
                revised_report = None
                while True:
                    if cancellation_event is not None and cancellation_event.is_set():
                        raise CloudOffloadError(
                            "Cloud workflow was cancelled before GPU rental"
                        )
                    _throw_if_processing_interrupted()
                    try:
                        job = self.submit_workflow(submit_payload)
                        break
                    except CloudOffloadError as exc:
                        revised = exc.details.get("revised_preflight")
                        if (
                            exc.code == "cloud_offload.preflight_changed"
                            and isinstance(revised, dict)
                        ):
                            revised_report = revised
                            if progress_callback is not None:
                                progress_callback(
                                    {
                                        "type": "preflight_changed",
                                        "overall_progress": 0,
                                        "changes": exc.details.get("changes") or [],
                                    }
                                )
                            break
                        if exc.code == "cloud_offload.confirmation_countdown_active":
                            remaining = max(
                                1, int(exc.details.get("remaining_seconds") or 1)
                            )
                            wait_seconds = min(remaining, 5)
                            if cancellation_event is not None:
                                if cancellation_event.wait(wait_seconds):
                                    raise CloudOffloadError(
                                        "Cloud workflow was cancelled before GPU rental"
                                    ) from exc
                            else:
                                time.sleep(wait_seconds)
                            continue
                        raise
                if revised_report is not None:
                    report = revised_report
                    continue
                if decision.get("dont_show_again"):
                    try:
                        self.update_config({"rental_confirmation": "never"})
                    except CloudOffloadError as exc:
                        if progress_callback is not None:
                            progress_callback(
                                {
                                    "type": "confirmation_setting_failed",
                                    "overall_progress": 0,
                                    "error": str(exc),
                                }
                            )
                break

            job_id = job["job_id"]
            deadline = time.monotonic() + timeout_seconds
            event_cursor = 0
            while True:
                if cancellation_event is not None and cancellation_event.is_set():
                    try:
                        self.cancel_job(job_id)
                    finally:
                        raise CloudOffloadError("Cloud workflow was cancelled")
                try:
                    _throw_if_processing_interrupted()
                except Exception:
                    try:
                        self.cancel_job(job_id)
                    finally:
                        raise
                status = self.job_status(job_id)
                try:
                    event_page = self.job_events(job_id, event_cursor)
                    for item in event_page.get("events") or []:
                        event_cursor = max(
                            event_cursor, int(item.get("sequence") or 0)
                        )
                        if progress_callback is not None:
                            progress_callback(
                                {
                                    **(item.get("event") or {}),
                                    "sequence": item.get("sequence"),
                                    "created_at": item.get("created_at"),
                                    "job_id": job_id,
                                }
                            )
                    next_after = event_page.get("next_after")
                    if isinstance(next_after, int):
                        event_cursor = max(event_cursor, next_after)
                except CloudOffloadError:
                    pass
                state = status.get("status")
                if state == "completed":
                    return {**(status.get("result") or {}), "job_id": job_id}
                if state in {"failed", "dead_letter"}:
                    raise CloudOffloadError(
                        status.get("error") or "Cloud workflow failed"
                    )
                if state in {"cancelled", "cancel_requested"}:
                    raise CloudOffloadError("Cloud workflow was cancelled")
                if time.monotonic() >= deadline:
                    raise CloudOffloadError(
                        f"Cloud workflow {job_id} exceeded {timeout_seconds}s"
                    )
                time.sleep(1)

    def _download_bundle(
        self,
        artifact_id: str,
        path: Path,
        residency: str,
        load_bundle: Any,
    ) -> Any:
        try:
            self.download_partition_artifact(artifact_id, path, residency=residency)
        except TypeError:
            self.download_partition_artifact(artifact_id, path)
        return load_bundle(path)

    @staticmethod
    def _selected_plan_for_decision(
        report: Dict[str, Any], decision: Dict[str, Any], candidate_id: str
    ) -> Dict[str, Any] | None:
        curve = report.get("scaling_curve") or []
        plan_id = decision.get("plan_id") or (report.get("recommendation") or {}).get("plan_id")
        if plan_id:
            for item in curve:
                if isinstance(item, dict) and str(item.get("plan_id") or "") == str(plan_id):
                    return item
        for item in curve:
            if (
                isinstance(item, dict)
                and item.get("candidate_id") == candidate_id
                and item.get("recommended")
            ):
                return item
        for cand in report.get("candidates") or []:
            if isinstance(cand, dict) and str(cand.get("candidate_id") or "") == candidate_id:
                return cand
        return None

    def run_comfyui_partition(
        self,
        partition: Dict[str, Any],
        boundary_values: Dict[str, Any],
        *,
        provider: str = "auto",
        timeout_seconds: int = 3600,
        routing_mode: str | None = None,
        sharding_mode: str | None = None,
        max_slots: int | None = None,
        idle_ttl_seconds: int | None = None,
        progress_callback: Any | None = None,
        cancellation_event: threading.Event | None = None,
        confirmation_callback: Any | None = None,
    ) -> Dict[str, Any]:
        """Serialize inputs, execute a compiled partition, and restore outputs."""
        try:
            from .partition_protocol import dump_bundle, load_bundle, pack_execution_values, unpack_execution_values
            from .shard_slicer import (
                merge_chunk_results,
                plan_partition_sharding,
                sanitize_conditioning,
                slice_partition,
            )
        except ImportError:
            from partition_protocol import dump_bundle, load_bundle, pack_execution_values, unpack_execution_values
            from shard_slicer import (
                merge_chunk_results,
                plan_partition_sharding,
                sanitize_conditioning,
                slice_partition,
            )

        if cancellation_event is not None and cancellation_event.is_set():
            raise CloudOffloadError("Cloud partition was cancelled before rental")
        _throw_if_processing_interrupted()
        eff_routing_mode = (
            str(routing_mode or partition.get("routing_mode") or "auto").strip() or "auto"
        )
        eff_sharding_mode = (
            str(sharding_mode or partition.get("sharding_mode") or "auto_safe").strip()
            or "auto_safe"
        )
        eff_max_slots = max(
            1,
            min(
                16,
                int(
                    max_slots
                    if max_slots is not None
                    else (partition.get("max_slots") or 1)
                ),
            ),
        )
        eff_idle_ttl = int(
            idle_ttl_seconds
            if idle_ttl_seconds is not None
            else (partition.get("idle_ttl_seconds") or 0)
        )
        is_on_prem = (
            str(partition.get("residency") or "").strip().lower() == "on-prem"
            or str(provider or "").strip().lower() == "fleet"
            or eff_routing_mode.lower() == "on_prem_only"
        )
        residency = "on-prem" if is_on_prem else "cloud"
        shard_plan = plan_partition_sharding(
            partition,
            boundary_values,
            sharding_mode=eff_sharding_mode,
        )
        work_units = int(shard_plan["work_units"])
        batch_size = int(shard_plan["batch_size"])

        with tempfile.TemporaryDirectory(prefix="cloud-offload-partition-") as temporary:
            root = Path(temporary)
            declared_assets = partition.get("assets") or []
            self._verify_declared_assets(declared_assets)
            registered_cas: set[str] = set()
            if is_on_prem and declared_assets:
                registered_cas, _ = self._register_local_cas_assets(declared_assets)
            input_types = {
                str(item["key"]): str(item.get("type") or "").strip().upper()
                for item in partition.get("inputs") or ()
                if isinstance(item, dict) and item.get("key")
            }
            sanitized_boundary = dict(boundary_values)
            for boundary_key, value in boundary_values.items():
                if input_types.get(boundary_key) == "CONDITIONING":
                    if isinstance(value, dict) and value.get("schema") == "comfy.partition.execution.v1":
                        sanitized_boundary[boundary_key] = pack_execution_values(
                            [
                                sanitize_conditioning(item, residency=residency)
                                for item in unpack_execution_values(value)
                            ]
                        )
                    else:
                        sanitized_boundary[boundary_key] = sanitize_conditioning(
                            value, residency=residency
                        )
            input_artifacts: Dict[str, str] = {}
            for boundary_key, value in sanitized_boundary.items():
                path = root / f"{boundary_key}.part"
                dump_bundle(value, path)
                uploaded = self._upload_artifact_with_residency(path, residency)
                input_artifacts[boundary_key] = uploaded["artifact_id"]
            if cancellation_event is not None and cancellation_event.is_set():
                raise CloudOffloadError("Cloud partition was cancelled before rental")
            _throw_if_processing_interrupted()
            if progress_callback is not None:
                progress_callback(
                    {"type": "preflight_started", "overall_progress": 0}
                )
            preflight_request = {
                "partition": partition,
                "input_artifacts": input_artifacts,
                "provider": provider,
                "work_units": work_units,
                "routing_mode": eff_routing_mode,
                "max_slots": eff_max_slots,
                "idle_ttl_seconds": eff_idle_ttl,
                "batch_size": batch_size,
            }
            report = self.preflight_partition(preflight_request)
            unresolved = []
            for issue in report.get("blockers") or []:
                if issue.get("code") == "unresolved_assets":
                    unresolved.extend((issue.get("details") or {}).get("assets") or [])
            if unresolved:
                declared = {(a["category"], a["filename"], a["sha256"]): a for a in declared_assets}
                bootstrap = []
                for asset in unresolved:
                    identity = (asset.get("category"), asset.get("filename"), asset.get("sha256"))
                    if identity not in declared:
                        raise CloudOffloadError("Preflight returned an undeclared unresolved asset")
                    bootstrap.append(declared[identity])
                if is_on_prem:
                    remaining = [
                        item for item in bootstrap if item.get("sha256") not in registered_cas
                    ]
                    if remaining:
                        newly_registered, fallback = self._register_local_cas_assets(remaining)
                        registered_cas.update(newly_registered)
                        if fallback:
                            self._upload_declared_assets(fallback, residency=residency)
                else:
                    self._upload_declared_assets(bootstrap, residency=residency)
                report = self.preflight_partition(preflight_request)

            submitted_group_id: str | None = None
            submitted_chunks: list[dict[str, Any]] = []
            job: Dict[str, Any] | None = None

            while True:
                state = str(report.get("status") or "")
                if state not in {"ready", "ready_with_preparation"}:
                    issues = report.get("blockers") or report.get("unknowns") or []
                    messages = [
                        str(item.get("message") or item.get("code") or "")
                        for item in issues
                        if isinstance(item, dict)
                    ]
                    detail = "; ".join(item for item in messages if item)
                    raise CloudOffloadError(
                        "Cloud Offload preflight is not ready"
                        + (f": {detail}" if detail else "")
                    )
                recommendation = report.get("recommendation") or {}
                candidate_id = str(recommendation.get("candidate_id") or "")
                confirmation = report.get("confirmation") or {}
                needs_decision = bool(confirmation.get("required")) or not candidate_id
                if progress_callback is not None:
                    progress_callback(
                        {
                            "type": "preflight_ready",
                            "overall_progress": 0,
                            "candidate_count": len(report.get("candidates") or []),
                            "confirmation_required": needs_decision,
                        }
                    )
                if needs_decision:
                    if confirmation_callback is None:
                        raise CloudOffloadError(
                            "Cloud Offload rental confirmation requires an active browser"
                        )
                    decision = confirmation_callback(report)
                else:
                    decision = {
                        "action": "policy_skip",
                        "candidate_id": candidate_id,
                        "dont_show_again": False,
                    }
                if str(decision.get("action") or "") == "cancel":
                    raise CloudOffloadError(
                        "Cloud partition was cancelled before GPU rental"
                    )
                candidate_id = str(decision.get("candidate_id") or candidate_id)
                valid_candidates = {
                    str(item.get("candidate_id") or "")
                    for item in report.get("candidates") or []
                }
                if not candidate_id or candidate_id not in valid_candidates:
                    raise CloudOffloadError(
                        "The selected GPU is not in the current preflight report"
                    )

                selected_plan = self._selected_plan_for_decision(
                    report, decision, candidate_id
                )
                selected_slots = int(
                    decision.get("selected_slots")
                    or (selected_plan or {}).get("total_slots")
                    or (selected_plan or {}).get("slots")
                    or recommendation.get("total_slots")
                    or 1
                )
                chunk_size = max(
                    1,
                    int(
                        (selected_plan or {}).get("chunk_size")
                        or (selected_plan or {}).get("micro_batch_size")
                        or 1
                    ),
                )
                planned_chunks = int(
                    (selected_plan or {}).get("chunks")
                    or (selected_plan or {}).get("num_chunks")
                    or (
                        ((work_units + chunk_size - 1) // chunk_size)
                        if selected_slots > 1
                        else 1
                    )
                )
                use_partition_group = (
                    eff_sharding_mode != "off"
                    and work_units > 1
                    and (selected_slots > 1 or planned_chunks > 1)
                )

                if use_partition_group:
                    group_id = f"grp-{uuid.uuid4().hex[:12]}"
                    chunks = slice_partition(
                        partition,
                        boundary_values,
                        sharding_mode=eff_sharding_mode,
                        chunk_size=chunk_size,
                        group_id=group_id,
                        residency=residency,
                    )
                    uploaded_by_sha: dict[str, str] = {}
                    chunk_payloads: list[dict[str, Any]] = []
                    for chunk in chunks:
                        c_idx = int(chunk["chunk_index"])
                        chunk_artifacts: Dict[str, str] = {}
                        for b_key, b_val in chunk["boundary_values"].items():
                            c_path = root / f"chunk-{c_idx}-{b_key}.part"
                            meta = dump_bundle(b_val, c_path)
                            bundle_digest = meta["sha256"]
                            if bundle_digest in uploaded_by_sha:
                                chunk_artifacts[b_key] = uploaded_by_sha[bundle_digest]
                            else:
                                uploaded = self._upload_artifact_with_residency(
                                    c_path, residency
                                )
                                uploaded_by_sha[bundle_digest] = uploaded["artifact_id"]
                                chunk_artifacts[b_key] = uploaded["artifact_id"]
                        chunk_payloads.append(
                            {
                                "chunk_index": c_idx,
                                "l_index": int(chunk["l_index"]),
                                "b_start": int(chunk["b_start"]),
                                "b_count": int(chunk["b_count"]),
                                "shard_digest": chunk["shard_digest"],
                                "partition": chunk["partition"],
                                "input_artifacts": chunk_artifacts,
                            }
                        )

                    effective_idle_ttl = (
                        int(decision["idle_ttl_seconds"])
                        if decision.get("idle_ttl_seconds") is not None
                        else eff_idle_ttl
                    )
                    submit_payload: Dict[str, Any] = {
                        "group_id": group_id,
                        "partition_id": partition.get("partition_id"),
                        "provider": provider,
                        "routing_mode": eff_routing_mode,
                        "sharding_mode": eff_sharding_mode,
                        "max_slots": eff_max_slots,
                        "idle_ttl_seconds": effective_idle_ttl,
                        "residency": residency,
                        "timeout_seconds": int(timeout_seconds),
                        "preflight_id": report["preflight_id"],
                        "manifest_digest": report["manifest_digest"],
                        "candidate_id": candidate_id,
                        "selected_slots": selected_slots,
                        "confirmation_action": str(
                            decision.get("action") or "policy_skip"
                        ),
                        "chunks": chunk_payloads,
                    }
                    if decision.get("plan_id") or (selected_plan or {}).get("plan_id"):
                        submit_payload["plan_id"] = decision.get("plan_id") or (
                            selected_plan or {}
                        ).get("plan_id")
                    alloc_digest = decision.get("allocation_plan_digest") or (
                        selected_plan or {}
                    ).get("allocation_plan_digest")
                    if alloc_digest:
                        submit_payload["allocation_plan_digest"] = alloc_digest
                    if decision.get("max_cost_usd") is not None:
                        submit_payload["max_cost_usd"] = decision["max_cost_usd"]
                else:
                    submit_payload = {
                        "partition": partition,
                        "input_artifacts": input_artifacts,
                        "provider": provider,
                        "timeout_seconds": int(timeout_seconds),
                        "preflight_id": report["preflight_id"],
                        "manifest_digest": report["manifest_digest"],
                        "candidate_id": candidate_id,
                        "confirmation_action": str(
                            decision.get("action") or "policy_skip"
                        ),
                    }

                revised_report = None
                while True:
                    if cancellation_event is not None and cancellation_event.is_set():
                        raise CloudOffloadError(
                            "Cloud partition was cancelled before GPU rental"
                        )
                    _throw_if_processing_interrupted()
                    try:
                        if use_partition_group:
                            group_resp = self.submit_partition_group(submit_payload)
                            submitted_group_id = str(
                                group_resp.get("group_id") or submit_payload["group_id"]
                            )
                            submitted_chunks = chunks
                        else:
                            job = self.submit_partition(submit_payload)
                        break
                    except CloudOffloadError as exc:
                        revised = exc.details.get("revised_preflight")
                        if (
                            exc.code == "cloud_offload.preflight_changed"
                            and isinstance(revised, dict)
                        ):
                            revised_report = revised
                            if progress_callback is not None:
                                progress_callback(
                                    {
                                        "type": "preflight_changed",
                                        "overall_progress": 0,
                                        "changes": exc.details.get("changes") or [],
                                    }
                                )
                            break
                        if exc.code == "cloud_offload.confirmation_countdown_active":
                            remaining = max(
                                1,
                                int(exc.details.get("remaining_seconds") or 1),
                            )
                            wait_seconds = min(remaining, 5)
                            if cancellation_event is not None:
                                if cancellation_event.wait(wait_seconds):
                                    raise CloudOffloadError(
                                        "Cloud partition was cancelled before GPU rental"
                                    ) from exc
                            else:
                                time.sleep(wait_seconds)
                            continue
                        raise
                if revised_report is not None:
                    report = revised_report
                    continue
                if decision.get("dont_show_again"):
                    try:
                        self.update_config({"rental_confirmation": "never"})
                    except CloudOffloadError as exc:
                        if progress_callback is not None:
                            progress_callback(
                                {
                                    "type": "confirmation_setting_failed",
                                    "overall_progress": 0,
                                    "error": str(exc),
                                }
                            )
                break

            if submitted_group_id is not None:
                deadline = time.monotonic() + int(timeout_seconds)
                while True:
                    if cancellation_event is not None and cancellation_event.is_set():
                        try:
                            self.cancel_partition_group(submitted_group_id)
                        finally:
                            raise CloudOffloadError("Cloud partition group was cancelled")
                    try:
                        _throw_if_processing_interrupted()
                    except Exception:
                        try:
                            self.cancel_partition_group(submitted_group_id)
                        finally:
                            raise
                    group_status = self.partition_group_status(submitted_group_id)
                    chunk_statuses = group_status.get("chunks") or []
                    if progress_callback is not None:
                        total_c = max(1, len(chunk_statuses) or len(submitted_chunks))
                        done_c = sum(
                            1 for c in chunk_statuses if c.get("status") == "completed"
                        )
                        overall = group_status.get("progress")
                        if overall is None:
                            overall = int(round((done_c / total_c) * 100))
                        progress_callback(
                            {
                                "type": "partition_group_progress",
                                "group_id": submitted_group_id,
                                "overall_progress": max(0, min(100, int(overall))),
                                "completed_chunks": done_c,
                                "total_chunks": total_c,
                            }
                        )
                    g_state = str(group_status.get("status") or "")
                    if g_state == "completed" or (
                        chunk_statuses
                        and all(c.get("status") == "completed" for c in chunk_statuses)
                    ):
                        chunk_results: list[dict[str, Any]] = []
                        for idx, c_status in enumerate(chunk_statuses):
                            c_idx = int(c_status.get("chunk_index", idx))
                            c_res = c_status.get("result") or {}
                            c_values: Dict[str, Any] = {}
                            out_arts = (
                                c_res.get("output_artifacts")
                                or c_status.get("output_artifacts")
                                or {}
                            )
                            for b_key, artifact_id in out_arts.items():
                                c_out_path = root / f"result-chunk-{c_idx}-{b_key}.part"
                                c_values[b_key] = self._download_bundle(
                                    artifact_id, c_out_path, residency, load_bundle
                                )
                            chunk_results.append(
                                {
                                    "chunk_index": c_idx,
                                    "values": c_values,
                                    "files": c_res.get("files") or c_status.get("files") or [],
                                }
                            )
                        merged = merge_chunk_results(
                            partition, chunk_results, submitted_chunks
                        )
                        return {
                            **group_status,
                            **merged,
                            "group_id": submitted_group_id,
                            "job_id": group_status.get("job_id") or submitted_group_id,
                        }
                    if g_state in {"failed", "dead_letter"}:
                        raise CloudOffloadError(
                            group_status.get("error") or "Cloud partition group failed"
                        )
                    if g_state in {"cancelled", "cancel_requested"}:
                        raise CloudOffloadError("Cloud partition group was cancelled")
                    if time.monotonic() >= deadline:
                        raise CloudOffloadError(
                            f"Cloud partition group {submitted_group_id} exceeded {timeout_seconds}s"
                        )
                    time.sleep(1)

            assert job is not None
            job_id = job["job_id"]
            deadline = time.monotonic() + int(timeout_seconds)
            event_cursor = 0
            while True:
                if cancellation_event is not None and cancellation_event.is_set():
                    try:
                        self.cancel_job(job_id)
                    finally:
                        raise CloudOffloadError("Cloud partition was cancelled")
                try:
                    _throw_if_processing_interrupted()
                except Exception:
                    try:
                        self.cancel_job(job_id)
                    finally:
                        raise
                status = self.job_status(job_id)
                try:
                    event_page = self.job_events(job_id, event_cursor)
                    for item in event_page.get("events") or []:
                        event_cursor = max(event_cursor, int(item.get("sequence") or 0))
                        if progress_callback is not None:
                            progress_callback(
                                {
                                    **(item.get("event") or {}),
                                    "sequence": item.get("sequence"),
                                    "created_at": item.get("created_at"),
                                    "job_id": job_id,
                                }
                            )
                    next_after = event_page.get("next_after")
                    if isinstance(next_after, int):
                        event_cursor = max(event_cursor, next_after)
                except CloudOffloadError:
                    # Status completion remains authoritative; a transient event-page
                    # read is retried on the next poll from the last durable cursor.
                    pass
                state = status.get("status")
                if state == "completed":
                    result = status.get("result") or {}
                    values = {}
                    for boundary_key, artifact_id in (result.get("output_artifacts") or {}).items():
                        path = root / f"result-{boundary_key}.part"
                        values[boundary_key] = self._download_bundle(
                            artifact_id, path, residency, load_bundle
                        )
                    return {**result, "values": values, "job_id": job_id}
                if state in {"failed", "dead_letter"}:
                    raise CloudOffloadError(status.get("error") or "Cloud partition failed")
                if time.monotonic() >= deadline:
                    raise CloudOffloadError(f"Cloud partition {job_id} exceeded {timeout_seconds}s")
                time.sleep(1)


client = CloudOffloadClient()
