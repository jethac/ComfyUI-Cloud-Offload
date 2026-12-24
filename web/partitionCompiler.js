const LIVE_OBJECT_TYPES = new Set([
  "MODEL",
  "CLIP",
  "VAE",
  "CONTROL_NET",
  "SAMPLER",
  "SIGMAS",
  "GUIDER",
  "NOISE",
  "HOOKS",
  "MODEL_PATCH",
])

function clone(value) {
  return structuredClone(value)
}

function isLink(value) {
  return Array.isArray(value) && value.length === 2 &&
    (typeof value[0] === "string" || typeof value[0] === "number") &&
    Number.isInteger(value[1])
}

function safeId(value) {
  return String(value).replace(/[^A-Za-z0-9_-]/g, "_")
}

function requirePortable(typeName, description) {
  const normalized = String(typeName || "").toUpperCase()
  if (!normalized || normalized === "*") {
    throw new Error(`${description} has no concrete portable type`)
  }
  if (LIVE_OBJECT_TYPES.has(normalized)) {
    throw new Error(
      `${description} is ${normalized}, which cannot cross a cloud boundary. ` +
      `Move its loader or producer into the Cloud Offload box.`
    )
  }
  return normalized
}

function nodeInputType(typeMap, nodeId, inputName) {
  return typeMap[String(nodeId)]?.inputs?.[inputName] || "*"
}

function nodeOutputType(typeMap, nodeId, outputIndex) {
  return typeMap[String(nodeId)]?.outputs?.[outputIndex] || "*"
}

function nodeTypeMap(node) {
  const source = node.node || node
  return {
    inputs: Object.fromEntries((node.inputs || source.inputs || []).map((slot) => [slot.name, slot.type])),
    outputs: (source.outputs || []).map((slot) => slot.type),
  }
}

// ComfyUI flattens a boxed subgraph before producing the API prompt. The
// visible wrapper node 70, for example, becomes executable nodes 70:13,
// 70:25, and so on. Expand only wrappers that are absent from the prompt;
// ordinary nodes keep their existing missing-node error behavior.
export function expandPartitionMembers(prompt, nodes) {
  const members = []
  const type_map = {}
  for (const node of nodes) {
    const nodeId = String(node.id)
    let executable = [node]
    if (!prompt[nodeId] && typeof node.getInnerNodes === "function") {
      executable = node.getInnerNodes(new Map())
    }
    let matched = false
    for (const innerNode of executable) {
      const innerId = String(innerNode.id)
      if (!prompt[innerId]) continue
      matched = true
      members.push(innerId)
      type_map[innerId] = nodeTypeMap(innerNode)
    }
    if (!matched) {
      members.push(nodeId)
      type_map[nodeId] = nodeTypeMap(node)
    }
  }
  return { members, type_map }
}

// Case-insensitive fnmatch-style glob: `*` matches any run of characters
// (including none), `?` matches exactly one. Anchored to the whole string, so
// a pattern without wildcards is an exact (case-folded) match.
export function globMatch(pattern, value) {
  const escaped = String(pattern).replace(/[.+^${}()|[\]\\]/g, "\\$&")
  const source = escaped.replace(/\*/g, ".*").replace(/\?/g, ".")
  return new RegExp(`^${source}$`, "is").test(String(value))
}

// An on-prem entry is either a bare glob (strict: outputs are restricted too)
// or {pattern, scope}. Scope "weights" restricts only the file itself, which is
// what most licences actually say — you may not redistribute the weights, but
// the images they produce are yours. Scope "derived" additionally restricts
// everything computed from it, for material whose appearance is the secret.
export function normalizeOnPremPatterns(patterns) {
  const normalized = []
  for (const entry of patterns || []) {
    if (typeof entry === "string") {
      if (entry.trim()) normalized.push({ pattern: entry.trim(), scope: "derived" })
      continue
    }
    const pattern = String(entry?.pattern || "").trim()
    if (!pattern) continue
    const scope = entry?.scope === "weights" ? "weights" : "derived"
    normalized.push({ pattern, scope })
  }
  return normalized
}

// Taint roots: every node with a plain string widget value matching an on-prem
// asset pattern. Link arrays are references to other nodes, not asset names,
// so only string values are considered. Each root carries the scope of the
// pattern that matched, which decides whether its outputs travel, and the
// source of the restriction, which decides how the error reads.
export function findTaintedNodes(prompt, patterns) {
  const tainted = new Map()
  const active = normalizeOnPremPatterns(patterns)
  if (!active.length) return tainted
  for (const [nodeId, node] of Object.entries(prompt)) {
    for (const [inputName, value] of Object.entries(node.inputs || {})) {
      if (typeof value !== "string") continue
      const hit = active.find((entry) => globMatch(entry.pattern, value))
      if (!hit) continue
      tainted.set(String(nodeId), { asset: value, inputName, scope: hit.scope, source: "policy" })
      break
    }
  }
  return tainted
}

// A marked node names itself in the error the way a pattern match would: its
// first plain string input is almost always the file (ckpt_name, lora_name),
// and where there is none the title or class at least identifies it on screen.
function markedAsset(node) {
  for (const [inputName, value] of Object.entries(node.inputs || {})) {
    if (typeof value === "string") return { asset: value, inputName }
  }
  return { asset: node._meta?.title || node.class_type, inputName: null }
}

// Nodes carry their own mark in a `cloud_offload.on_prem` property, set from the
// canvas and serialized into the workflow, so a restriction can travel with the
// graph instead of living only in coordinator policy. `onPremNodes` maps node id
// to scope; an id the prompt does not contain (muted, bypassed) restricts nothing.
//
// Marks only ever tighten. Where policy already restricts a node the stricter
// scope wins — "derived" beats "weights" whichever side asked for it — so no
// amount of right-clicking loosens a restriction the coordinator imposed.
export function mergeNodeMarks(prompt, roots, onPremNodes) {
  const merged = new Map(roots)
  const marks = onPremNodes instanceof Map ? [...onPremNodes] : Object.entries(onPremNodes || {})
  for (const [markedId, markedScope] of marks) {
    if (!markedScope) continue
    const nodeId = String(markedId)
    const node = prompt[nodeId]
    if (!node) continue
    const scope = markedScope === "weights" ? "weights" : "derived"
    const policy = merged.get(nodeId)
    if (!policy) {
      merged.set(nodeId, { ...markedAsset(node), scope, source: "node" })
      continue
    }
    // Policy keeps its record — it names the asset it matched — and only the
    // scope moves, never below what the pattern already asked for.
    const tightest = policy.scope === "derived" || scope === "derived" ? "derived" : "weights"
    merged.set(nodeId, { ...policy, scope: tightest })
  }
  return merged
}

// A "derived"-scope asset taints every value computed from it: BFS downstream
// over the prompt's links, where an input of the form [nodeId, slot] is an edge
// from that upstream node. "weights"-scope roots are included as roots but seed
// nothing, so the file stays home while its outputs are free to travel.
export function propagateTaint(prompt, taintedRoots) {
  const consumers = new Map()
  for (const [nodeId, node] of Object.entries(prompt)) {
    for (const value of Object.values(node.inputs || {})) {
      if (!isLink(value)) continue
      const sourceId = String(value[0])
      if (!consumers.has(sourceId)) consumers.set(sourceId, [])
      consumers.get(sourceId).push(String(nodeId))
    }
  }
  const tainted = new Set([...taintedRoots.keys()].map(String))
  const queue = [...taintedRoots]
    .filter(([, root]) => root.scope !== "weights")
    .map(([nodeId]) => String(nodeId))
  while (queue.length) {
    for (const consumerId of consumers.get(queue.shift()) || []) {
      if (tainted.has(consumerId)) continue
      tainted.add(consumerId)
      queue.push(consumerId)
    }
  }
  return tainted
}

// Walk a tainted node's links upstream to the root that introduced the taint,
// so the error can name the asset rather than an innocent downstream node.
function taintRootFor(prompt, taintedRoots, nodeId) {
  const visited = new Set()
  const queue = [String(nodeId)]
  while (queue.length) {
    const currentId = queue.shift()
    if (visited.has(currentId)) continue
    visited.add(currentId)
    if (taintedRoots.has(currentId)) return currentId
    for (const value of Object.values(prompt[currentId]?.inputs || {})) {
      if (isLink(value)) queue.push(String(value[0]))
    }
  }
  return null
}

// Compute whole-DAG taint once across the unmutated prompt before any box is
// compiled into gateway/extract proxies, so `derived` taint propagates
// downstream across multiple boxes (e.g. Box 1 -> local node -> Box 2).
export function analyzeDagTaint(prompt, onPremPatterns = [], onPremNodes = null) {
  const taintedRoots = mergeNodeMarks(
    prompt,
    findTaintedNodes(prompt, onPremPatterns),
    onPremNodes,
  )
  const taintedNodes = taintedRoots.size ? propagateTaint(prompt, taintedRoots) : new Set()
  return { prompt, taintedRoots, taintedNodes }
}

// Scope workflow.nodes / subgraph model source metadata strictly to a single
// partition's members so unrelated nodes outside the box never leak into its
// asset manifest request.
export function collectModelSources(workflow, partition = null) {
  const memberSet = partition?.members ? new Set(partition.members.map(String)) : null
  if (memberSet && memberSet.size === 0) return []
  const sources = []
  const seen = new Set()
  const addNodeSources = (node) => {
    for (const source of node?.properties?.models || []) {
      if (!source?.name || !source?.url || !source?.directory) continue
      const key = `${source.directory}\n${source.name}\n${source.url}`
      if (seen.has(key)) continue
      seen.add(key)
      sources.push({ name: source.name, url: source.url, directory: source.directory })
    }
  }
  const subgraphsById = new Map(
    (workflow?.definitions?.subgraphs || [])
      .filter((def) => def && def.id !== undefined)
      .map((def) => [String(def.id), def]),
  )
  for (const node of workflow?.nodes || []) {
    const nodeId = String(node?.id ?? "")
    if (!memberSet || memberSet.has(nodeId)) {
      addNodeSources(node)
    }
    if (memberSet && nodeId) {
      const prefix = `${nodeId}:`
      if ([...memberSet].some((id) => id.startsWith(prefix))) {
        const def = subgraphsById.get(String(node?.type ?? ""))
        for (const inner of def?.nodes || []) {
          const innerId = `${nodeId}:${inner.id}`
          if (memberSet.has(innerId) || memberSet.has(String(inner.id))) {
            addNodeSources(inner)
          }
        }
      }
    }
  }
  for (const def of workflow?.definitions?.subgraphs || []) {
    for (const inner of def?.nodes || []) {
      if (!memberSet || memberSet.has(String(inner?.id ?? ""))) {
        addNodeSources(inner)
      }
    }
  }
  return sources
}

function resolvePartitionRouting(partition, taintedInfo, residencyClass) {
  const rawProvider = String(partition.provider || "auto").trim() || "auto"
  const normalizedProvider = rawProvider.toLowerCase()
  const routingMode = String(partition.routing_mode || "").trim().toLowerCase()
  const isFleet = normalizedProvider === "fleet"
  const isAuto = normalizedProvider === "auto"
  const isExplicitCloud = !isAuto && !isFleet
  const onPremOnlyMode = routingMode === "on_prem_only"
  const requiresOnPrem = taintedInfo.tainted || onPremOnlyMode

  if (!requiresOnPrem) {
    return {
      residency: null,
      provider: rawProvider,
    }
  }

  if (isExplicitCloud && residencyClass !== "on-prem") {
    if (taintedInfo.tainted) {
      const { rootId, asset, source } = taintedInfo
      const title = taintSourceTitle(taintedInfo.prompt, rootId)
      const where = `node ${rootId}${title ? ` "${title}"` : ""}`
      if (source === "node") {
        throw new Error(
          `Partition uses "${asset}", which is marked on-prem only on ${where}. ` +
          `Choose an on-prem backend for this partition, or clear the mark. ` +
          `On-prem data cannot be sent to cloud provider "${rawProvider}" — switch to On-Prem Fleet or auto.`
        )
      }
      throw new Error(
        `Partition uses "${asset}", which is tagged on-prem only ` +
        `(introduced by ${where}). ` +
        `Choose an on-prem backend for this partition, or remove the asset. ` +
        `On-prem data cannot be sent to cloud provider "${rawProvider}" — switch to On-Prem Fleet or auto.`
      )
    }
    throw new Error(
      `Partition has routing_mode "on_prem_only" and cannot be sent to cloud provider "${rawProvider}". ` +
      `Switch to On-Prem Fleet or auto.`
    )
  }

  return {
    residency: "on-prem",
    provider: isAuto || isFleet ? "fleet" : rawProvider,
  }
}

function taintSourceTitle(prompt, rootId) {
  return prompt?.[rootId]?._meta?.title
}

// A partition is cloud-eligible only if no tainted asset is referenced inside
// it and no tainted value crosses into it; propagation covers both, because a
// member fed by a tainted upstream is itself downstream-tainted. Returns
// taint metadata so the compiler can either route on-prem ("fleet") or block
// explicit cloud targets before anything is uploaded or provisioned.
function checkResidency(prompt, members, onPremPatterns, onPremNodes, dagTaint = null) {
  const analysis = dagTaint || analyzeDagTaint(prompt, onPremPatterns, onPremNodes)
  if (!analysis.taintedRoots.size) return { tainted: false }
  const taintedMember = [...members].find((memberId) => analysis.taintedNodes.has(memberId))
  if (taintedMember === undefined) return { tainted: false }
  const rootId = taintRootFor(analysis.prompt, analysis.taintedRoots, taintedMember)
  const root = analysis.taintedRoots.get(rootId) || {}
  return {
    tainted: true,
    rootId,
    asset: root.asset,
    source: root.source,
    prompt: analysis.prompt,
  }
}

// The declared asset manifest is server-side truth: this file runs in the
// browser, where folder_paths is unreachable and a 7GB checkpoint cannot be
// hashed. POST /cloud_offload/assets does that work and returns, per box, the
// model files it references plus anything this ComfyUI could not identify.
// Keyed by partition_id because one compile pass carries every box in the graph.
//
// An unknown asset blocks: shipping a partial manifest would turn an honest
// post-provision failure into a green light followed by a paid one. A missing
// manifest does not block — see cloudOffloadPartitions.js for that seam.
function partitionAssets(partition, assetManifest) {
  const manifest = assetManifest?.[partition.partition_id]
  if (!manifest) return null
  const unknown = manifest.unknown || []
  if (unknown.length) {
    const { value, node_id } = unknown[0]
    throw new Error(
      `Partition references "${value}" (node ${node_id}), which is not a known ` +
      `model file on this ComfyUI. Cloud Offload cannot guarantee the runner has it — ` +
      `install it locally or remove the node from the box.`
    )
  }
  const assets = manifest.assets || []
  return assets.length ? clone(assets) : null
}

// The required node packs are the other half of the same question the asset
// manifest answers, and arrive by the same route: only the ComfyUI process can
// say which pack defines a node type, so it reports them per box, keyed by
// partition_id. A pack record carries its content digest, because a declared
// version cannot distinguish a patched pack from the unpatched release that
// shares its version number.
//
// An unattributable node type blocks for the same reason an unknown asset does:
// a requirement list missing a pack is worse than no list at all. A missing
// report does not block — see cloudOffloadPartitions.js for that seam.
function partitionNodePacks(partition, nodePacks) {
  const required = nodePacks?.[partition.partition_id]
  if (!required) return null
  const unknown = required.unknown || []
  if (unknown.length) {
    const { class_type, node_id } = unknown[0]
    throw new Error(
      `Partition uses node type "${class_type}" (node ${node_id}), which this ` +
      `ComfyUI cannot attribute to a node pack. Cloud Offload cannot guarantee ` +
      `the runner has it — remove the node from the box.`
    )
  }
  const packs = required.packs || []
  return packs.length ? clone(packs) : null
}

const ROUTING_MODES = new Set(["auto", "on_prem_only", "cloud_cheapest", "cloud_fastest"])
const SHARDING_MODES = new Set(["auto_safe", "execution_list_only", "force_batch_dim", "off"])
const ALLOWED_IDLE_TTLS = new Set([0, 300, 900, 1800])

function normalizeRoutingMode(value) {
  const normalized = String(value || "auto").trim().toLowerCase()
  return ROUTING_MODES.has(normalized) ? normalized : "auto"
}

function normalizeShardingMode(value) {
  const normalized = String(value || "auto_safe").trim().toLowerCase()
  return SHARDING_MODES.has(normalized) ? normalized : "auto_safe"
}

function normalizeMaxSlots(value) {
  const parsed = Math.trunc(Number(value ?? 1))
  if (!Number.isFinite(parsed) || parsed < 1) return 1
  return Math.min(16, parsed)
}

function normalizeIdleTtl(value) {
  const parsed = Math.trunc(Number(value ?? 0))
  return ALLOWED_IDLE_TTLS.has(parsed) ? parsed : 0
}

export function compilePartition(prompt, partition, options = {}) {
  const {
    onPremPatterns = [],
    onPremNodes = null,
    residencyClass = "cloud",
    assetManifest = null,
    nodePacks = null,
    executionContracts = null,
    dagTaint = null,
  } = options
  const local = clone(prompt)
  const members = new Set(partition.members.map(String))
  const prefix = `__comfy_${safeId(partition.partition_id)}`
  const remote = {}
  const routingMode = normalizeRoutingMode(partition.routing_mode)
  const shardingMode = normalizeShardingMode(partition.sharding_mode)
  const maxSlots = normalizeMaxSlots(partition.max_slots)
  const idleTtlSeconds = normalizeIdleTtl(partition.idle_ttl_seconds)
  const gatewayInputs = {
    partition_json: "",
    provider: partition.provider || "auto",
    timeout_seconds: Number(partition.timeout_seconds || 3600),
    routing_mode: routingMode,
    sharding_mode: shardingMode,
    max_slots: maxSlots,
    idle_ttl_seconds: idleTtlSeconds,
  }
  const inputs = []
  const outputs = []
  const outputBySource = new Map()

  for (const memberId of members) {
    if (!local[memberId]) {
      throw new Error(`Cloud Offload partition references missing node ${memberId}`)
    }
    remote[memberId] = clone(local[memberId])
  }

  // Residency, assets and node packs are checked before boundary bridging: a
  // partition blocked for on-prem-only assets, or for a model or node type this
  // ComfyUI cannot identify, must fail on that, not on an incidental type error.
  const taintedInfo = checkResidency(local, members, onPremPatterns, onPremNodes, dagTaint)
  const routing = resolvePartitionRouting(partition, taintedInfo, residencyClass)
  gatewayInputs.provider = routing.provider
  const assets = partitionAssets(partition, assetManifest)
  const requiredPacks = partitionNodePacks(partition, nodePacks)
  const executionContract =
    executionContracts?.[partition.partition_id] ||
    assetManifest?.[partition.partition_id]?.execution_contract ||
    null

  for (const memberId of members) {
    const node = remote[memberId]
    for (const [inputName, value] of Object.entries(node.inputs || {})) {
      if (!isLink(value) || members.has(String(value[0]))) continue
      const key = `input_${String(inputs.length).padStart(4, "0")}`
      const typeName = requirePortable(
        nodeInputType(partition.type_map, memberId, inputName),
        `Input ${memberId}.${inputName}`
      )
      const bridgeId = `${prefix}_remote_${key}`
      remote[bridgeId] = {
        class_type: "CloudPartitionInput",
        inputs: { boundary_key: key, artifact_path: "", type_name: typeName },
        _meta: { title: `Cloud Offload Input: ${inputName}` },
      }
      node.inputs[inputName] = [bridgeId, 0]
      gatewayInputs[key] = clone(value)
      inputs.push({ key, type: typeName, target_node: memberId, target_input: inputName })
    }
  }

  for (const [outsideId, outsideNode] of Object.entries(local)) {
    if (members.has(outsideId)) continue
    for (const [inputName, value] of Object.entries(outsideNode.inputs || {})) {
      if (!isLink(value) || !members.has(String(value[0]))) continue
      const sourceKey = `${value[0]}:${value[1]}`
      let boundary = outputBySource.get(sourceKey)
      if (!boundary) {
        const key = `output_${String(outputs.length).padStart(4, "0")}`
        const typeName = requirePortable(
          nodeOutputType(partition.type_map, value[0], value[1]),
          `Output ${value[0]}[${value[1]}]`
        )
        const captureId = `${prefix}_remote_${key}`
        remote[captureId] = {
          class_type: "CloudPartitionOutput",
          inputs: {
            value: clone(value),
            boundary_key: key,
            output_path: "",
            type_name: typeName,
          },
          _meta: { title: `Cloud Offload Output: ${typeName}` },
        }
        const extractId = `${prefix}_extract_${String(outputs.length).padStart(4, "0")}`
        boundary = { key, type: typeName, source_node: String(value[0]), source_output: value[1], extract_id: extractId }
        outputBySource.set(sourceKey, boundary)
        outputs.push(boundary)
      }
      outsideNode.inputs[inputName] = [boundary.extract_id, 0]
    }
  }

  for (const memberId of members) delete local[memberId]

  const gatewayId = `${prefix}_gateway`
  const remoteSpec = {
    schema: "comfy.partition.job.v1",
    partition_id: partition.partition_id,
    // Stamped when tainted or explicitly on_prem_only: the coordinator refuses
    // "on-prem" jobs at cloud backends, so the field is the compiled form of
    // the residency analysis.
    ...(routing.residency ? { residency: routing.residency } : {}),
    // Omitted when the box references no model files, and when no manifest was
    // available: the coordinator's behaviour for a manifest-less job is exactly
    // what it was before declared assets existed.
    ...(assets ? { assets } : {}),
    // Omitted when the box needs only core node types, and when no report was
    // available: the coordinator's behaviour for a job without node_packs is
    // exactly what it was before node pack requirements existed.
    ...(requiredPacks ? { node_packs: requiredPacks } : {}),
    ...(executionContract ? { execution_contract: clone(executionContract) } : {}),
    workflow: remote,
    inputs,
    outputs: outputs.map(({ extract_id, ...item }) => item),
    runner: {
      profile: partition.profile || "comfyui-partition-v1",
      gpu_type: partition.gpu_type || "any",
      min_gpu_ram_gb: Number(partition.min_gpu_ram_gb || 16),
      keep_warm: partition.keep_warm !== false,
    },
  }
  gatewayInputs.partition_json = JSON.stringify(remoteSpec)
  local[gatewayId] = {
    class_type: "CloudPartitionGateway",
    inputs: gatewayInputs,
    _meta: { title: partition.title || "Cloud Offload Partition" },
  }
  outputs.forEach((output) => {
    local[output.extract_id] = {
      class_type: "CloudPartitionExtract",
      inputs: {
        result: [gatewayId, 0],
        boundary_key: output.key,
        type_name: output.type,
      },
      _meta: { title: `Cloud Offload Result: ${output.type}` },
    }
  })
  return { prompt: local, remoteSpec, gatewayId }
}

export function compilePartitions(prompt, partitions, options = {}) {
  const dagTaint =
    options.dagTaint ||
    analyzeDagTaint(prompt, options.onPremPatterns, options.onPremNodes)
  let compiled = clone(prompt)
  const specs = []
  const claimed = new Set()
  for (const partition of partitions) {
    for (const nodeId of partition.members.map(String)) {
      if (claimed.has(nodeId)) throw new Error(`Node ${nodeId} belongs to overlapping Cloud Offload boxes`)
      claimed.add(nodeId)
    }
    const result = compilePartition(compiled, partition, { ...options, dagTaint })
    compiled = result.prompt
    specs.push(result.remoteSpec)
  }
  return { prompt: compiled, specs }
}
