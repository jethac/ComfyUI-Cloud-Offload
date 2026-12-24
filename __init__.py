"""ComfyUI-Cloud-Offload: run selected ComfyUI nodes on rented cloud GPUs."""

if __package__:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
else:  # pytest may collect this repository as a top-level module
    from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

try:
    if __package__:
        from .partition_nodes import (
            CloudPartitionExtract,
            CloudPartitionGateway,
            CloudPartitionInput,
            CloudPartitionOutput,
        )
    else:
        from partition_nodes import (
            CloudPartitionExtract,
            CloudPartitionGateway,
            CloudPartitionInput,
            CloudPartitionOutput,
        )
except ModuleNotFoundError as exc:
    if exc.name != "comfy_api":
        raise
else:
    NODE_CLASS_MAPPINGS.update(
        {
            "CloudPartitionGateway": CloudPartitionGateway,
            "CloudPartitionExtract": CloudPartitionExtract,
            "CloudPartitionInput": CloudPartitionInput,
            "CloudPartitionOutput": CloudPartitionOutput,
        }
    )

def _register_routes() -> None:
    """Expose the coordinator's provider surface same-origin to the browser.

    The browser cannot call the coordinator directly (different origin, and the
    bearer token stays server-side), so ComfyUI proxies provider discovery,
    per-connector administration, and declarative provider spec authoring.
    Nothing passing through here is persisted in ComfyUI: credentials and dry-run
    probe keys are forwarded to the coordinator and dropped.
    """
    try:
        from server import PromptServer
        from aiohttp import web
    except ImportError:  # pragma: no cover - outside ComfyUI
        return

    if __package__:
        from .client import client
    else:
        from client import client

    @PromptServer.instance.routes.get("/cloud_offload/providers")
    async def cloud_offload_providers(request):
        import asyncio

        try:
            payload = await asyncio.to_thread(client.providers)
        except Exception as exc:
            return web.json_response(
                {"providers": [], "error": str(exc)}, status=502
            )
        return web.json_response(payload)

    async def _read_body(request):
        try:
            return await request.json() if request.can_read_body else {}
        except Exception:
            return {}

    async def _proxy(call, *args):
        """Run one coordinator call off the event loop, as a JSON response."""
        import asyncio

        try:
            payload = await asyncio.to_thread(call, *args)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=502)
        return web.json_response(payload)

    @PromptServer.instance.routes.get("/cloud_offload/config")
    async def cloud_offload_get_config(request):
        return await _proxy(client.get_config)

    @PromptServer.instance.routes.post("/cloud_offload/config")
    async def cloud_offload_update_config(request):
        # Coordinator policy (e.g. the hourly-rate ceiling), not per-browser
        # settings. The coordinator rejects secret fields itself.
        return await _proxy(client.update_config, await _read_body(request))

    @PromptServer.instance.routes.get("/cloud_offload/confirmations/pending")
    async def cloud_offload_pending_confirmations(request):
        if __package__:
            from .confirmation import confirmation_broker
        else:
            from confirmation import confirmation_broker

        return web.json_response(
            {"confirmations": confirmation_broker.pending_requests()}
        )

    @PromptServer.instance.routes.post(
        "/cloud_offload/confirmations/{confirmation_id}"
    )
    async def cloud_offload_resolve_confirmation(request):
        if __package__:
            from .confirmation import ConfirmationError, confirmation_broker
        else:
            from confirmation import ConfirmationError, confirmation_broker

        try:
            accepted = confirmation_broker.resolve(
                request.match_info["confirmation_id"], await _read_body(request)
            )
        except ConfirmationError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        if not accepted:
            return web.json_response(
                {"error": "Rental confirmation is no longer active"}, status=404
            )
        return web.json_response({"accepted": True})

    @PromptServer.instance.routes.get("/cloud_offload/jobs")
    async def cloud_offload_jobs(request):
        """Proxy only the coordinator's safe job projection to the browser."""
        import asyncio

        try:
            limit = max(1, min(200, int(request.query.get("limit", 50))))
            active_only = str(request.query.get("active_only") or "").lower() in {
                "1",
                "true",
                "yes",
            }
            payload = await asyncio.to_thread(
                client.job_visibility, limit, active_only
            )
        except (TypeError, ValueError):
            return web.json_response({"error": "Invalid Cloud Jobs request"}, status=400)
        except Exception:
            return web.json_response(
                {"error": "Cloud Offload coordinator is not available"}, status=502
            )
        return web.json_response(payload)

    @PromptServer.instance.routes.get("/cloud_offload/fleet/nodes")
    async def cloud_offload_fleet_nodes(request):
        """Proxy GET /api/fleet/nodes, degrading gracefully on older coordinators."""
        import asyncio

        try:
            payload = await asyncio.to_thread(client.fleet_nodes)
        except Exception as exc:
            if getattr(exc, "status", None) == 404:
                return web.json_response({"nodes": [], "available": False})
            return web.json_response(
                {"nodes": [], "available": False, "error": str(exc)},
                status=502,
            )
        return web.json_response(payload)

    @PromptServer.instance.routes.get("/cloud_offload/reservations")
    async def cloud_offload_reservations(request):
        """Proxy GET /api/reservations, degrading gracefully on older coordinators."""
        import asyncio

        try:
            payload = await asyncio.to_thread(client.list_reservations)
        except Exception as exc:
            if getattr(exc, "status", None) == 404:
                return web.json_response({"reservations": []})
            return web.json_response(
                {"reservations": [], "error": str(exc)},
                status=502,
            )
        return web.json_response(payload)

    @PromptServer.instance.routes.post(
        "/cloud_offload/reservations/{reservation_id}/stop"
    )
    async def cloud_offload_stop_reservation(request):
        reservation_id = request.match_info["reservation_id"]
        return await _proxy(client.stop_reservation, reservation_id)

    @PromptServer.instance.routes.post(
        "/cloud_offload/partition-groups/{group_id}/cancel"
    )
    async def cloud_offload_cancel_partition_group(request):
        import asyncio

        group_id = request.match_info["group_id"]
        body = await _read_body(request)
        chunk_index = body.get("chunk_index") if isinstance(body, dict) else None
        if chunk_index is None and "chunk_index" in request.query:
            try:
                chunk_index = int(request.query["chunk_index"])
            except (TypeError, ValueError):
                return web.json_response({"error": "Invalid chunk_index"}, status=400)
        try:
            payload = await asyncio.to_thread(
                client.cancel_partition_group, group_id, chunk_index=chunk_index
            )
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=502)
        return web.json_response(payload)

    @PromptServer.instance.routes.post("/cloud_offload/jobs/{job_id}/cancel")
    async def cloud_offload_cancel_job(request):
        """Cancel one job without returning its private coordinator job row."""
        import asyncio

        job_id = request.match_info["job_id"]
        try:
            await asyncio.to_thread(client.cancel_job, job_id)
        except Exception:
            return web.json_response(
                {"error": "Cloud Offload could not cancel this job"}, status=502
            )
        return web.json_response(
            {"job_id": job_id, "cancellation_requested": True}
        )

    @PromptServer.instance.routes.get("/cloud_offload/cache/status")
    async def cloud_offload_cache_status(request):
        return await _proxy(client.cache_status)

    @PromptServer.instance.routes.post("/cloud_offload/cache/s3-credentials")
    async def cloud_offload_cache_s3_credentials(request):
        # Both values are forwarded once to the coordinator's OS keychain and
        # are never persisted by ComfyUI or returned to the browser.
        return await _proxy(
            client.set_cache_s3_credentials, await _read_body(request)
        )

    @PromptServer.instance.routes.post("/cloud_offload/cache/volumes")
    async def cloud_offload_cache_volume(request):
        return await _proxy(
            client.create_or_adopt_cache_volume, await _read_body(request)
        )

    @PromptServer.instance.routes.post(
        "/cloud_offload/cache/volumes/{volume_id}/verify"
    )
    async def cloud_offload_verify_cache_volume(request):
        return await _proxy(
            client.verify_cache_volume, request.match_info["volume_id"]
        )

    @PromptServer.instance.routes.delete(
        "/cloud_offload/cache/volumes/{volume_id}"
    )
    async def cloud_offload_delete_cache_volume(request):
        delete_provider = str(request.query.get("delete_provider") or "").lower() in {
            "1", "true", "yes",
        }
        confirmation = request.query.get("confirm_provider_volume_id")
        import asyncio

        try:
            payload = await asyncio.to_thread(
                client.delete_cache_volume,
                request.match_info["volume_id"],
                delete_provider=delete_provider,
                confirm_provider_volume_id=confirmation,
            )
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=502)
        return web.json_response(payload)

    # Declarative provider specs. Registered before the generic
    # ``{provider}/{action}`` route below, which would otherwise swallow
    # ``POST /cloud_offload/providers/specs/validate`` as provider="specs".
    #
    # A spec holds no credentials by construction, so these bodies are ordinary
    # configuration. The one exception is the dry-run probe key, which is passed
    # through for that single request and never persisted on either side.

    @PromptServer.instance.routes.get("/cloud_offload/providers/specs")
    async def cloud_offload_list_specs(request):
        return await _proxy(client.provider_specs)

    @PromptServer.instance.routes.post("/cloud_offload/providers/specs/validate")
    async def cloud_offload_validate_spec(request):
        body = await _read_body(request)
        return await _proxy(client.validate_provider_spec, body.get("spec", body))

    @PromptServer.instance.routes.post("/cloud_offload/providers/specs/dry-run")
    async def cloud_offload_dry_run_spec(request):
        body = await _read_body(request)
        return await _proxy(
            client.dry_run_provider_spec, body.get("spec", body), body.get("api_key")
        )

    @PromptServer.instance.routes.get("/cloud_offload/providers/specs/{name}")
    async def cloud_offload_get_spec(request):
        return await _proxy(client.provider_spec, request.match_info["name"])

    @PromptServer.instance.routes.put("/cloud_offload/providers/specs/{name}")
    async def cloud_offload_put_spec(request):
        body = await _read_body(request)
        return await _proxy(
            client.save_provider_spec,
            request.match_info["name"],
            body.get("spec", body),
        )

    @PromptServer.instance.routes.delete("/cloud_offload/providers/specs/{name}")
    async def cloud_offload_delete_spec(request):
        return await _proxy(client.delete_provider_spec, request.match_info["name"])

    @PromptServer.instance.routes.post("/cloud_offload/assets")
    async def cloud_offload_assets(request):
        """Report everything a boxed subgraph needs from the runner.

        Purely local: unlike the routes above this one never reaches the
        coordinator. The browser cannot read ``folder_paths``, hash weights, or
        ask which pack defines a node type, so the compiler asks the ComfyUI
        process it is already talking to.

        Both requirement kinds ride this one route rather than a sibling,
        because they are asked at the same moment about the same box: two routes
        would double the queue-time round trips for no gain. The model files
        stay under ``assets``/``unknown`` exactly as before, and the packs
        arrive as a self-contained ``node_packs`` object, so the two failure
        messages stay distinct and an older compiler ignores the new field.
        """
        import asyncio
        import logging

        if __package__:
            from .asset_manifest import build_manifest
            from .node_requirements import build_node_requirements
            from .shard_analysis import analyze_partition_execution_contract
        else:
            from asset_manifest import build_manifest
            from node_requirements import build_node_requirements
            from shard_analysis import analyze_partition_execution_contract

        body = await _read_body(request)
        workflow = body.get("workflow")
        prompt = body.get("prompt")
        if prompt is None and isinstance(workflow, dict) and "nodes" not in workflow:
            prompt = workflow
        member_ids = body.get("member_ids")
        model_sources = body.get("model_sources") or []
        if not isinstance(prompt, dict) or not isinstance(member_ids, list):
            return web.json_response(
                {"error": "A prompt object and a member_ids list are required"},
                status=400,
            )
        try:
            payload = await asyncio.to_thread(
                build_manifest, prompt, member_ids, model_sources
            )
        except Exception as exc:
            # 500, not the 502 the proxy routes use: the failure is this
            # process's, and the compiler treats any error as "no manifest".
            return web.json_response({"error": str(exc)}, status=500)
        try:
            payload["node_packs"] = await asyncio.to_thread(
                build_node_requirements, prompt, member_ids
            )
        except Exception as exc:
            # Node pack detection is additive, so its failure must not cost the
            # asset manifest. Omitting the field lands on the compiler's
            # no-manifest seam: nothing is stamped, and the coordinator behaves
            # exactly as it did before node pack requirements existed.
            logging.getLogger(__name__).warning(
                "Cloud Offload could not determine required node packs: %s", exc
            )
        contract_graph = (
            workflow
            if isinstance(workflow, dict) and "nodes" not in workflow
            else prompt
        )
        if isinstance(contract_graph, dict) and isinstance(member_ids, list):
            try:
                payload["execution_contract"] = await asyncio.to_thread(
                    analyze_partition_execution_contract, contract_graph, member_ids
                )
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "Cloud Offload could not determine shard execution contract: %s",
                    exc,
                )
        return web.json_response(payload)

    @PromptServer.instance.routes.post(
        "/cloud_offload/providers/{provider}/{action}"
    )
    async def cloud_offload_provider_action(request):
        """Proxy provider administration to the coordinator.

        Credentials pass straight through to the coordinator, which stores them
        outside ComfyUI. They are never written to comfy.settings.json.
        """
        provider = request.match_info["provider"]
        action = request.match_info["action"]
        if action not in {"credentials", "settings", "test"}:
            return web.json_response({"error": "Unsupported action"}, status=404)
        body = await _read_body(request)
        return await _proxy(client.provider_action, provider, action, body)


_register_routes()

WEB_DIRECTORY = "./web"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
