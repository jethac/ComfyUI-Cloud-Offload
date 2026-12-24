import { collectModelSources } from "./partitionCompiler.js"

// On-prem policy entries, as stored by the coordinator and edited in the
// provider dialog. An entry is either a bare glob (restricting the asset and
// everything computed from it) or {pattern, scope}; scope "weights" restricts
// only the file, which is what most licences actually say.
//
// These are pure so the round trip can be tested: an editor that renders a
// scoped entry as "[object Object]" and saves that back silently unrestricts
// the asset, which is the worst direction for a policy control to fail in.

export const ON_PREM_SCOPES = [
  { value: "derived", label: "Weights and outputs" },
  { value: "weights", label: "Weights only" },
]

const DEFAULT_SCOPE = "derived"

function scopeOf(value) {
  return value === "weights" ? "weights" : DEFAULT_SCOPE
}

// Config shape -> editor rows. Unparseable entries are dropped rather than
// rendered as text, so nothing that cannot round trip reaches an input.
export function parseOnPremEntries(entries) {
  const rows = []
  for (const entry of entries || []) {
    if (typeof entry === "string") {
      if (entry.trim()) rows.push({ pattern: entry.trim(), scope: DEFAULT_SCOPE })
      continue
    }
    if (!entry || typeof entry !== "object") continue
    const pattern = String(entry.pattern || "").trim()
    if (pattern) rows.push({ pattern, scope: scopeOf(entry.scope) })
  }
  return rows
}

// Editor rows -> config shape. A derived row serializes back to a bare string
// so existing configs keep their shape and diffs stay small.
export function serializeOnPremEntries(rows) {
  const entries = []
  for (const row of rows || []) {
    const pattern = String(row?.pattern || "").trim()
    if (!pattern) continue
    const scope = scopeOf(row?.scope)
    entries.push(scope === "weights" ? { pattern, scope } : pattern)
  }
  return entries
}

const REQUIREMENTS_CACHE_MS = 30 * 1000

export function parseOnPremConfigPayload(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error("Cloud Offload: invalid /cloud_offload/config response. Queueing blocked.")
  }
  const cloud = payload.cloud && typeof payload.cloud === "object" ? payload.cloud : payload
  if (cloud.on_prem_assets !== undefined && !Array.isArray(cloud.on_prem_assets)) {
    throw new Error("Cloud Offload: invalid on_prem_assets policy in /cloud_offload/config. Queueing blocked.")
  }
  return serializeOnPremEntries(parseOnPremEntries(cloud.on_prem_assets || []))
}

// Fail closed if /cloud_offload/config is unreachable or returns non-2xx:
// silently falling back to [] would allow on-prem assets onto cloud runners.
export async function fetchOnPremPatternsWith(fetchApi) {
  let response
  try {
    response = await fetchApi("/cloud_offload/config")
  } catch (error) {
    throw new Error(
      `Cloud Offload: cannot verify on-prem residency policy (/cloud_offload/config unreachable: ${error?.message || error}). Queueing blocked.`
    )
  }
  if (!response?.ok) {
    throw new Error(
      `Cloud Offload: cannot verify on-prem residency policy (/cloud_offload/config returned ${response?.status ?? "no response"}). Queueing blocked.`
    )
  }
  let payload
  try {
    payload = await response.json()
  } catch (error) {
    throw new Error(
      `Cloud Offload: invalid /cloud_offload/config JSON (${error?.message || error}). Queueing blocked.`
    )
  }
  return parseOnPremConfigPayload(payload)
}

function requirementsKey(prompt, partition, modelSources = []) {
  return JSON.stringify([
    partition.partition_id,
    partition.members.map((nodeId) => {
      const node = prompt[String(nodeId)]
      return node ? [node.class_type ?? null, node.inputs ?? null] : null
    }),
    modelSources,
  ])
}

function readNodePacks(payload) {
  const reported = payload.node_packs
  if (!reported || typeof reported !== "object") return null
  return {
    packs: Array.isArray(reported.packs) ? reported.packs : [],
    unknown: Array.isArray(reported.unknown) ? reported.unknown : [],
  }
}

function readExecutionContract(payload) {
  const contract = payload.execution_contract
  if (!contract || typeof contract !== "object" || Array.isArray(contract)) return null
  return contract
}

// Fail closed if /cloud_offload/assets is unreachable or returns non-2xx, and
// scope model_sources strictly to each partition's members.
export async function fetchPartitionRequirementsWith(
  fetchApi,
  prompt,
  partitions,
  workflow,
  cache = null,
  now = Date.now(),
) {
  const assetManifest = {}
  const nodePacks = {}
  const executionContracts = {}
  if (cache) {
    for (const [key, entry] of cache) {
      if (now - entry.at >= REQUIREMENTS_CACHE_MS) cache.delete(key)
    }
  }
  for (const partition of partitions) {
    const modelSources = collectModelSources(workflow, partition)
    const key = requirementsKey(prompt, partition, modelSources)
    let entry = cache?.get(key)
    if (!entry) {
      let response
      try {
        response = await fetchApi("/cloud_offload/assets", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt,
            member_ids: partition.members.map(String),
            model_sources: modelSources,
          }),
        })
      } catch (error) {
        throw new Error(
          `Cloud Offload: cannot verify partition assets (/cloud_offload/assets unreachable: ${error?.message || error}). Queueing blocked.`
        )
      }
      if (!response?.ok) {
        throw new Error(
          `Cloud Offload: cannot verify partition assets (/cloud_offload/assets returned ${response?.status ?? "no response"}). Queueing blocked.`
        )
      }
      let payload
      try {
        payload = await response.json()
      } catch (error) {
        throw new Error(
          `Cloud Offload: invalid /cloud_offload/assets JSON (${error?.message || error}). Queueing blocked.`
        )
      }
      if (!payload || typeof payload !== "object" || !Array.isArray(payload.assets) || !Array.isArray(payload.unknown)) {
        throw new Error("Cloud Offload: invalid /cloud_offload/assets response. Queueing blocked.")
      }
      entry = {
        at: now,
        manifest: {
          assets: payload.assets,
          unknown: payload.unknown,
        },
        packs: readNodePacks(payload),
        executionContract: readExecutionContract(payload),
      }
      cache?.set(key, entry)
    }
    assetManifest[partition.partition_id] = entry.manifest
    if (entry.packs) nodePacks[partition.partition_id] = entry.packs
    if (entry.executionContract) executionContracts[partition.partition_id] = entry.executionContract
  }
  return { assetManifest, nodePacks, executionContracts }
}
