import { app } from "/scripts/app.js"
import { api } from "/scripts/api.js"
import { compilePartitions, expandPartitionMembers } from "./partitionCompiler.js"
import { fetchOnPremPatternsWith, fetchPartitionRequirementsWith } from "./onPremPolicy.js"
import { formatBalance } from "./providerBalance.js"
import { partitionProgressStatus } from "./progressFeedback.js"
import {
  handleRentalConfirmation,
  rehydratePendingConfirmations,
} from "./rentalConfirmation.js"
import {
  SETTING_GPU_TYPE,
  SETTING_KEEP_WARM,
  SETTING_MIN_VRAM,
  SETTING_PROVIDER,
  SETTING_TIMEOUT,
  settingValue,
} from "./cloudOffloadSettings.js"

const COMMAND_MARK = "CloudOffload.MarkSelection"
const COMMAND_UNMARK = "CloudOffload.UnmarkSelection"
const COMMAND_CONFIGURE = "CloudOffload.ConfigureSelection"
const COMMAND_FLEET = "CloudOffload.RouteToFleet"
const FLAG = "cloud_offload_partition"
const PROP_ON_PREM = "cloud_offload.on_prem"
const PROFILE = "comfyui-partition-v1"
const COLOR = "#4b63d3"
const RUNNING_COLOR = "#c58a17"
const COMPLETE_COLOR = "#2f8f55"
const FAILED_COLOR = "#b13c4a"
const ON_PREM_BADGE_BG = "#3b2f14"
const ON_PREM_BADGE_FG = "#e0ae4b"

// The two scopes the compiler understands, plus the absence of a mark. Ordered
// loosest first, which is also the order they read in the menu.
const ON_PREM_SCOPES = [
  [null, "Off"],
  ["weights", "Weights only"],
  ["derived", "Weights and outputs"],
]

function uuid() {
  return globalThis.crypto?.randomUUID?.() || `cloud-${Date.now()}-${Math.random().toString(16).slice(2)}`
}

function selectedItems() {
  return app.canvas?.selectedItems || new Set()
}

function selectedNodes() {
  return [...selectedItems()].filter((item) => Array.isArray(item.inputs) && Array.isArray(item.outputs))
}

function selectedCloudGroups() {
  return [...selectedItems()].filter((item) => item?.flags?.[FLAG])
}

function partitionSettings() {
  // New boxes inherit the user's ComfyUI settings; each box can still override.
  return {
    version: 1,
    enabled: true,
    partition_id: uuid(),
    provider: settingValue(SETTING_PROVIDER, "auto"),
    routing_mode: "auto",
    sharding_mode: "auto_safe",
    max_slots: 1,
    idle_ttl_seconds: 0,
    profile: PROFILE,
    gpu_type: settingValue(SETTING_GPU_TYPE, "any"),
    min_gpu_ram_gb: Number(settingValue(SETTING_MIN_VRAM, 16)),
    timeout_seconds: Math.max(60, Number(settingValue(SETTING_TIMEOUT, 60)) * 60),
    keep_warm: settingValue(SETTING_KEEP_WARM, true) !== false,
  }
}

function providerLabel(provider, routingMode = "auto") {
  const normalized = String(provider || "auto").trim().toLowerCase()
  if (normalized === "fleet") return "On-Prem Fleet"
  if (normalized === "auto") {
    if (routingMode === "on_prem_only") return "Auto (On-Prem Only)"
    if (routingMode === "cloud_cheapest") return "Auto (Cheapest)"
    if (routingMode === "cloud_fastest") return "Auto (Fastest)"
    return "Auto"
  }
  return provider
}

const requirementsCache = new Map()

async function fetchOnPremPatterns() {
  return await fetchOnPremPatternsWith(api.fetchApi.bind(api))
}

async function fetchPartitionRequirements(prompt, partitions, workflow) {
  return await fetchPartitionRequirementsWith(
    api.fetchApi.bind(api),
    prompt,
    partitions,
    workflow,
    requirementsCache,
  )
}

// Providers are discovered from the coordinator so plugin-registered connectors
// appear without shipping a new node pack. "Auto" and "On-Prem Fleet" remain
// selectable even if the coordinator is older or unreachable.
async function fetchProviders() {
  const response = await api.fetchApi("/cloud_offload/providers")
  if (!response.ok) throw new Error(`providers ${response.status}`)
  return await response.json()
}

function populateProviders(select, hint, selected) {
  fetchProviders().then((payload) => {
    const providers = payload?.providers || []
    const previous = selected || select.value || "auto"
    select.innerHTML = '<option value="auto">Auto</option>'
    let hasFleet = false
    for (const entry of providers) {
      const option = document.createElement("option")
      option.value = entry.provider
      if (entry.provider === "fleet") {
        hasFleet = true
        option.textContent = entry.display_name || "On-Prem Fleet"
        option.disabled = entry.configured === false
      } else {
        const balance = formatBalance(entry.balance)
        option.textContent = `${entry.display_name || entry.provider}${entry.configured ? balance : " (needs credentials)"}`
        option.disabled = !entry.configured
      }
      select.appendChild(option)
    }
    if (!hasFleet) {
      const fleetOption = document.createElement("option")
      fleetOption.value = "fleet"
      fleetOption.textContent = "On-Prem Fleet"
      select.insertBefore(fleetOption, select.children[1] || null)
    }
    select.value = [...select.options].some((option) => option.value === previous) ? previous : "auto"
    if (hint) {
      const policy = payload.routing_policy === "cheapest" ? "cheapest offer" : "preferred order"
      hint.textContent = `Auto uses the coordinator's ${policy}; default is ${payload.default_provider || "runpod"}`
    }
  }).catch(() => {
    if (hint) hint.textContent = "Coordinator unreachable — Auto and On-Prem Fleet are available"
  })
}

function configureGroup(group = selectedCloudGroups()[0]) {
  if (!group) throw new Error("Select a Cloud Offload box to configure it")
  const settings = group.flags[FLAG]
  const overlay = document.createElement("div")
  overlay.style.cssText = "position:fixed;inset:0;z-index:10000;background:#0008;display:grid;place-items:center"
  const form = document.createElement("form")
  form.style.cssText = "width:min(440px,calc(100vw - 32px));padding:20px;border:1px solid #5368d8;border-radius:10px;background:#1b1d27;color:#eee;font:14px sans-serif;box-shadow:0 18px 60px #000a"
  form.innerHTML = `
    <h2 style="margin:0 0 16px;font-size:18px">Cloud Offload box</h2>
    <label style="display:grid;gap:6px;margin:10px 0">Provider
      <select name="provider"><option value="auto">Auto</option><option value="fleet">On-Prem Fleet</option></select>
      <span name="provider_hint" style="opacity:.65"></span>
    </label>
    <label style="display:grid;gap:6px;margin:10px 0">Routing mode
      <select name="routing_mode">
        <option value="auto">Auto (policy decides)</option>
        <option value="on_prem_only">On-Prem Only (never send to cloud)</option>
        <option value="cloud_cheapest">Cloud Cheapest (minimize total cost)</option>
        <option value="cloud_fastest">Cloud Fastest (minimize wall-clock time)</option>
      </select>
    </label>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0">
      <label style="display:grid;gap:6px">Sharding mode
        <select name="sharding_mode">
          <option value="auto_safe">Auto Safe (verified batch-independent)</option>
          <option value="execution_list_only">Execution List Only</option>
          <option value="force_batch_dim">Force Batch Dim</option>
          <option value="off">Off (single slot)</option>
        </select>
      </label>
      <label style="display:grid;gap:6px">Max parallel slots (1–16)
        <input name="max_slots" type="number" min="1" max="16" step="1" />
      </label>
    </div>
    <label style="display:grid;gap:6px;margin:10px 0">Warm pool idle TTL
      <select name="idle_ttl_seconds">
        <option value="0">0s (terminate right after job)</option>
        <option value="300">5 min (300s warm pool)</option>
        <option value="900">15 min (900s warm pool)</option>
        <option value="1800">30 min (1800s warm pool)</option>
      </select>
    </label>
    <label style="display:grid;gap:6px;margin:10px 0">GPU type <span style="opacity:.65">“any” chooses the cheapest compatible GPU</span>
      <input name="gpu_type" type="text" placeholder="any or RTX 4090" />
    </label>
    <label style="display:grid;gap:6px;margin:10px 0">Minimum GPU VRAM (GiB)
      <input name="min_gpu_ram_gb" type="number" min="1" max="256" step="1" />
    </label>
    <label style="display:grid;gap:6px;margin:10px 0">Execution timeout (minutes)
      <input name="timeout_minutes" type="number" min="1" max="1440" step="1" />
    </label>
    <label style="display:flex;gap:8px;align-items:center;margin:14px 0">
      <input name="keep_warm" type="checkbox" /> Keep a compatible runner warm after this job
    </label>
    <div style="opacity:.65;line-height:1.4">The box stays expanded. Its original nodes report live execution, progress, previews, and errors while running remotely.</div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:18px"><button type="button" name="cancel">Cancel</button><button type="submit">Save</button></div>`
  const controls = form.elements
  populateProviders(controls.provider, form.querySelector('[name="provider_hint"]'), settings.provider)
  controls.provider.value = settings.provider || "auto"
  controls.routing_mode.value = settings.routing_mode || "auto"
  controls.sharding_mode.value = settings.sharding_mode || "auto_safe"
  controls.max_slots.value = Math.max(1, Math.min(16, Number(settings.max_slots || 1)))
  controls.idle_ttl_seconds.value = String(
    [0, 300, 900, 1800].includes(Number(settings.idle_ttl_seconds))
      ? Number(settings.idle_ttl_seconds)
      : 0
  )
  controls.gpu_type.value = settings.gpu_type || "any"
  controls.min_gpu_ram_gb.value = Number(settings.min_gpu_ram_gb || 16)
  controls.timeout_minutes.value = Math.max(1, Math.round(Number(settings.timeout_seconds || 3600) / 60))
  controls.keep_warm.checked = settings.keep_warm !== false
  overlay.appendChild(form)
  document.body.appendChild(overlay)
  const close = () => overlay.remove()
  controls.cancel.addEventListener("click", close)
  overlay.addEventListener("pointerdown", (event) => { if (event.target === overlay) close() })
  form.addEventListener("submit", (event) => {
    event.preventDefault()
    settings.provider = controls.provider.value
    settings.routing_mode = controls.routing_mode.value || "auto"
    settings.sharding_mode = controls.sharding_mode.value || "auto_safe"
    settings.max_slots = Math.max(1, Math.min(16, Math.trunc(Number(controls.max_slots.value || 1)) || 1))
    const ttl = Math.trunc(Number(controls.idle_ttl_seconds.value || 0))
    settings.idle_ttl_seconds = [0, 300, 900, 1800].includes(ttl) ? ttl : 0
    settings.gpu_type = controls.gpu_type.value.trim() || "any"
    settings.min_gpu_ram_gb = Math.max(1, Math.min(256, Number(controls.min_gpu_ram_gb.value || 16)))
    settings.timeout_seconds = Math.max(60, Math.min(86400, Number(controls.timeout_minutes.value || 60) * 60))
    settings.keep_warm = controls.keep_warm.checked
    settings.base_title = `☁ Cloud Offload · ${providerLabel(settings.provider, settings.routing_mode)}`
    group.title = settings.base_title
    group.color = COLOR
    app.canvas?.setDirty?.(true, true)
    close()
  })
  controls.provider.focus()
}

function cloudGroups() {
  return [...(app.graph?._groups || app.graph?.groups || [])].filter((group) => group?.flags?.[FLAG])
}

function groupForPartition(partitionId) {
  return cloudGroups().find((group) => group.flags[FLAG].partition_id === partitionId)
}

function restoreRunningNodes(group) {
  for (const node of group?.children || group?._children || group?.nodes || []) {
    if (node.__cloudOffloadPreviousColor !== undefined) {
      node.color = node.__cloudOffloadPreviousColor
      delete node.__cloudOffloadPreviousColor
    }
  }
}

function markRemoteNode(group, nodeId, color) {
  const node = app.graph?.getNodeById?.(Number.isNaN(Number(nodeId)) ? nodeId : Number(nodeId))
  const members = [...(group?.children || group?._children || group?.nodes || [])]
  if (!node || !members.includes(node)) return
  if (node.__cloudOffloadPreviousColor === undefined) node.__cloudOffloadPreviousColor = node.color
  node.color = color
}

function previewPanel() {
  let panel = document.getElementById("cloud-offload-preview")
  if (panel) return panel
  panel = document.createElement("div")
  panel.id = "cloud-offload-preview"
  panel.style.cssText = "position:fixed;right:18px;bottom:18px;z-index:9999;padding:8px;background:#171923dd;border:1px solid #4b63d3;border-radius:8px;color:white;font:12px sans-serif;display:none;max-width:280px"
  panel.innerHTML = '<div style="margin-bottom:5px">Cloud Offload preview</div><img style="display:block;max-width:264px;max-height:264px;border-radius:4px" />'
  document.body.appendChild(panel)
  return panel
}

function handlePartitionEvent(message) {
  const detail = message?.detail || message
  const partitionId = detail?.partition_id
  const event = detail?.event || {}
  const group = groupForPartition(partitionId)
  if (!group) return
  const settings = group.flags[FLAG]
  group.__cloudOffloadRuntime ||= {}
  const runtime = group.__cloudOffloadRuntime
  runtime.last_event = event
  runtime.job_id = event.job_id || runtime.job_id
  // Progress events from nested Comfy nodes can arrive interleaved with a
  // coarse 10% progress_state snapshot. Never make a live job move backward.
  runtime.progress = Math.max(
    Number(runtime.progress || 0),
    Number(event.overall_progress ?? runtime.progress ?? 0),
  )
  const baseTitle = settings.base_title || group.title.replace(/ · \d+%.*$/, "")
  settings.base_title = baseTitle

  if (event.type === "executing") {
    runtime.status = "running"
    restoreRunningNodes(group)
    markRemoteNode(group, event.node_id, RUNNING_COLOR)
  } else if (event.type === "execution_cached") {
    for (const nodeId of event.data?.nodes || []) markRemoteNode(group, nodeId, COMPLETE_COLOR)
  } else if (event.type === "executed") {
    markRemoteNode(group, event.node_id, COMPLETE_COLOR)
  } else if (event.type === "partition_failed" || event.type === "execution_error") {
    runtime.status = "failed"
    group.color = FAILED_COLOR
    markRemoteNode(group, event.node_id, FAILED_COLOR)
  } else if (event.type === "partition_completed") {
    runtime.status = "complete"
    restoreRunningNodes(group)
    group.color = COMPLETE_COLOR
  } else if (event.type === "provisioning_started") {
    runtime.status = `renting ${event.gpu_type || "GPU"}`
    group.color = RUNNING_COLOR
  } else if (event.type === "runner_starting") {
    runtime.status = `starting ${event.gpu_type || "runner"}`
    group.color = RUNNING_COLOR
  } else if (event.type === "provisioning_failed") {
    runtime.status = `retry in ${event.retry_seconds || "?"}s`
    group.color = RUNNING_COLOR
  } else if (event.type !== "preview") {
    runtime.status = partitionProgressStatus(event) || runtime.status
    group.color = RUNNING_COLOR
  }

  if (event.type === "preview" && event.data_base64) {
    const panel = previewPanel()
    const mimeType = ["image/jpeg", "image/png", "image/webp"].includes(event.mime_type)
      ? event.mime_type
      : "image/jpeg"
    panel.querySelector("img").src = `data:${mimeType};base64,${event.data_base64}`
    panel.style.display = "block"
  }
  const progress = Math.max(0, Math.min(100, Number(runtime.progress || 0)))
  const nodeLabel = event.node_id ? ` · node ${event.node_id}` : ""
  const statusLabel = runtime.status ? ` · ${runtime.status}` : ""
  group.title = `${baseTitle} · ${progress}%${statusLabel}${nodeLabel}`
  app.canvas?.setDirty?.(true, true)
}

function routeSelectionToFleet(groups = selectedCloudGroups()) {
  if (!groups.length) throw new Error("Select a Cloud Offload box to route to On-Prem Fleet")
  for (const group of groups) {
    const settings = group.flags?.[FLAG]
    if (!settings) continue
    settings.provider = "fleet"
    settings.base_title = `☁ Cloud Offload · ${providerLabel("fleet", settings.routing_mode)}`
    group.title = settings.base_title
    group.color = COLOR
  }
  app.canvas?.setDirty?.(true, true)
}

function markSelection() {
  const canvas = app.canvas
  const nodes = selectedNodes()
  if (!canvas?.graph || nodes.length === 0) throw new Error("Select at least one node to offload")
  const settings = partitionSettings()
  const group = new LiteGraph.LGraphGroup(`☁ Cloud Offload · ${providerLabel(settings.provider, settings.routing_mode)}`)
  const padding = 44
  group.resizeTo(new Set(nodes), padding)
  group.color = COLOR
  group.flags ||= {}
  group.flags[FLAG] = settings
  canvas.graph.add(group)
  group.recomputeInsideNodes()
  canvas.select(group)
  canvas.setDirty(true, true)
  configureGroup(group)
}

function unmarkSelection() {
  const canvas = app.canvas
  for (const group of selectedCloudGroups()) canvas.graph?.remove(group)
  canvas?.setDirty(true, true)
}

// A node's on-prem mark lives in a node property, so it serializes into the
// workflow and travels with it — unlike coordinator policy, which is a property
// of the installation. The menu and the badge are two views of that one value.
function onPremScope(node) {
  const scope = node?.properties?.[PROP_ON_PREM]
  return scope === "weights" || scope === "derived" ? scope : null
}

function setOnPremScope(nodes, scope) {
  for (const node of nodes) {
    node.properties ||= {}
    if (scope) node.properties[PROP_ON_PREM] = scope
    else delete node.properties[PROP_ON_PREM]
  }
  app.canvas?.setDirty?.(true, true)
}

// Right-clicking a node that is part of the selection marks the whole
// selection; right-clicking one outside it marks only that node.
function onPremTargets(node) {
  const selected = selectedNodes()
  return selected.includes(node) ? selected : [node]
}

function onPremMenuItem(node) {
  const current = onPremScope(node)
  return {
    content: "On-prem only",
    submenu: {
      options: ON_PREM_SCOPES.map(([scope, label]) => ({
        content: `${scope === current ? "●" : "○"} ${label}`,
        callback: () => setOnPremScope(onPremTargets(node), scope),
      })),
    },
  }
}

// Registered once per node as a callback, because the frontend re-runs it on
// every draw: clearing the property clears the badge without further wiring.
// A badge with no text measures and draws as nothing, which is the unmarked case.
function onPremBadge(node) {
  const scope = onPremScope(node)
  return new LGraphBadge({
    text: scope === "weights" ? "on-prem (weights)" : scope ? "on-prem" : "",
    fgColor: ON_PREM_BADGE_FG,
    bgColor: ON_PREM_BADGE_BG,
    fontSize: 10,
    height: 16,
    cornerRadius: 4,
  })
}

// Read from the live graph rather than the API prompt: properties are canvas
// state and never reach the prompt. Ids are stringified to match its keys.
function collectOnPremNodes(graph) {
  const marks = {}
  for (const node of graph?._nodes || graph?.nodes || []) {
    const scope = onPremScope(node)
    if (scope) marks[String(node.id)] = scope
  }
  return marks
}

function collectPartitions(graph, prompt) {
  const partitions = []
  for (const group of graph?._groups || graph?.groups || []) {
    const settings = group?.flags?.[FLAG]
    if (!settings?.enabled) continue
    group.recomputeInsideNodes?.()
    const nodes = [...(group.children || group._children || group.nodes || [])]
      .filter((item) => Array.isArray(item.inputs) && Array.isArray(item.outputs))
    if (nodes.length === 0) throw new Error(`Cloud Offload box “${group.title}” contains no nodes`)
    if (group.title.startsWith("☁ Kao Cloud")) {
      group.title = group.title.replace("☁ Kao Cloud", "☁ Cloud Offload")
    }
    if (settings.base_title?.startsWith("☁ Kao Cloud")) {
      settings.base_title = settings.base_title.replace("☁ Kao Cloud", "☁ Cloud Offload")
    }
    settings.profile = PROFILE
    const expanded = expandPartitionMembers(prompt, nodes)
    partitions.push({
      ...settings,
      title: group.title,
      members: expanded.members,
      type_map: expanded.type_map,
    })
  }
  return partitions
}

app.registerExtension({
  name: "CloudOffload.Partitions",
  commands: [
    {
      id: COMMAND_MARK,
      label: "Cloud Offload selection",
      icon: "pi pi-cloud-upload",
      function: markSelection,
    },
    {
      id: COMMAND_UNMARK,
      label: "Remove Cloud Offload box",
      icon: "pi pi-cloud",
      function: unmarkSelection,
    },
    {
      id: COMMAND_CONFIGURE,
      label: "Configure Cloud Offload box",
      icon: "pi pi-cog",
      function: () => configureGroup(),
    },
    {
      id: COMMAND_FLEET,
      label: "Route box to On-Prem Fleet",
      icon: "pi pi-server",
      function: () => routeSelectionToFleet(),
    },
  ],
  getSelectionToolboxCommands() {
    if (selectedCloudGroups().length) return [COMMAND_CONFIGURE, COMMAND_FLEET, COMMAND_UNMARK]
    if (selectedNodes().length) return [COMMAND_MARK]
    return []
  },
  getCanvasMenuItems() {
    const groups = selectedCloudGroups()
    if (!groups.length) return []
    return [
      {
        content: "Cloud Offload box",
        submenu: {
          options: [
            { content: "Configure Cloud Offload box", callback: () => configureGroup(groups[0]) },
            { content: "Route to On-Prem Fleet", callback: () => routeSelectionToFleet(groups) },
            { content: "Remove Cloud Offload box", callback: () => unmarkSelection() },
          ],
        },
      },
    ]
  },
  getNodeMenuItems(node) {
    return [onPremMenuItem(node)]
  },
  nodeCreated(node) {
    // Badges are a frontend feature, not a litegraph one; where they are absent
    // the property and its menu still work, only the marker is missing.
    if (typeof LGraphBadge !== "function" || !Array.isArray(node.badges)) return
    node.badges.push(() => onPremBadge(node))
  },
  async setup() {
    api.addEventListener("comfy.partition.progress", handlePartitionEvent)
    api.addEventListener("cloud_offload.confirmation", handleRentalConfirmation)
    void rehydratePendingConfirmations()
    const original = app.graphToPrompt.bind(app)
    app.graphToPrompt = async function (...args) {
      const result = await original(...args)
      const graph = args[0] || app.graph
      const partitions = collectPartitions(graph, result.output)
      if (!partitions.length) return result
      const onPremPatterns = await fetchOnPremPatterns()
      const requirements = await fetchPartitionRequirements(
        result.output,
        partitions,
        result.workflow,
      )
      const compiled = compilePartitions(result.output, partitions, {
        onPremPatterns,
        onPremNodes: collectOnPremNodes(graph),
        assetManifest: requirements.assetManifest,
        nodePacks: requirements.nodePacks,
        executionContracts: requirements.executionContracts,
      })
      result.output = compiled.prompt
      result.workflow.extra ||= {}
      result.workflow.extra.cloud_offload_partitions = partitions.map(({ type_map, runtime, ...item }) => item)
      return result
    }
  },
})
