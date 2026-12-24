import assert from "node:assert/strict"
import test from "node:test"

import {
  fetchOnPremPatternsWith,
  fetchPartitionRequirementsWith,
  parseOnPremConfigPayload,
  parseOnPremEntries,
  serializeOnPremEntries,
} from "./onPremPolicy.js"

test("bare globs parse as strict entries", () => {
  assert.deepEqual(parseOnPremEntries(["hero_*.safetensors", "  ", "nda_*"]), [
    { pattern: "hero_*.safetensors", scope: "derived" },
    { pattern: "nda_*", scope: "derived" },
  ])
})

test("scoped entries keep their scope", () => {
  assert.deepEqual(
    parseOnPremEntries([
      { pattern: "licensed_*.safetensors", scope: "weights" },
      { pattern: "nda_*.safetensors" },
    ]),
    [
      { pattern: "licensed_*.safetensors", scope: "weights" },
      { pattern: "nda_*.safetensors", scope: "derived" },
    ],
  )
})

test("unknown scopes fall back to the strict default", () => {
  const rows = parseOnPremEntries([{ pattern: "a*", scope: "public" }])
  assert.equal(rows[0].scope, "derived")
})

test("junk entries are dropped rather than rendered", () => {
  assert.deepEqual(parseOnPremEntries([null, 42, {}, { scope: "weights" }, ""]), [])
})

test("derived rows serialize back to bare strings", () => {
  assert.deepEqual(
    serializeOnPremEntries([
      { pattern: "hero_*.safetensors", scope: "derived" },
      { pattern: "licensed_*.safetensors", scope: "weights" },
    ]),
    ["hero_*.safetensors", { pattern: "licensed_*.safetensors", scope: "weights" }],
  )
})

test("empty patterns never reach the config", () => {
  assert.deepEqual(serializeOnPremEntries([{ pattern: "   ", scope: "weights" }, {}]), [])
})

test("a scoped policy survives a load and save unchanged", () => {
  // The regression this file exists for: the old textarea rendered a scoped
  // entry as "[object Object]" and saved that back as a pattern, silently
  // unrestricting the asset.
  const stored = [
    "hero_character_*.safetensors",
    { pattern: "licensed_base_*.safetensors", scope: "weights" },
  ]

  assert.deepEqual(serializeOnPremEntries(parseOnPremEntries(stored)), stored)
})

test("a second round trip is still stable", () => {
  const stored = [{ pattern: "licensed_*.safetensors", scope: "weights" }, "nda_*"]
  const once = serializeOnPremEntries(parseOnPremEntries(stored))

  assert.deepEqual(serializeOnPremEntries(parseOnPremEntries(once)), once)
})

test("fetchOnPremPatternsWith fails closed on config outage or non-2xx", async () => {
  await assert.rejects(
    () => fetchOnPremPatternsWith(async () => ({ ok: false, status: 502 })),
    /cannot verify on-prem residency policy.*502/i,
  )
  await assert.rejects(
    () => fetchOnPremPatternsWith(async () => { throw new Error("ECONNREFUSED") }),
    /cannot verify on-prem residency policy.*ECONNREFUSED/i,
  )
  assert.throws(
    () => parseOnPremConfigPayload({ cloud: { on_prem_assets: "not-a-list" } }),
    /invalid on_prem_assets/i,
  )
})

test("fetchOnPremPatternsWith preserves scoped entries without stringifying objects", async () => {
  const patterns = await fetchOnPremPatternsWith(async () => ({
    ok: true,
    async json() {
      return {
        cloud: {
          on_prem_assets: [
            "nda_*.safetensors",
            { pattern: "licensed_*.safetensors", scope: "weights" },
          ],
        },
      }
    },
  }))
  assert.deepEqual(patterns, [
    "nda_*.safetensors",
    { pattern: "licensed_*.safetensors", scope: "weights" },
  ])
})

test("fetchPartitionRequirementsWith fails closed on assets outage and scopes model_sources", async () => {
  const prompt = {
    "1": { class_type: "Load", inputs: {} },
    "9": { class_type: "Unrelated", inputs: {} },
  }
  const workflow = {
    nodes: [
      { id: 1, properties: { models: [{ name: "in_box.safetensors", url: "https://x/in_box.safetensors", directory: "loras" }] } },
      { id: 9, properties: { models: [{ name: "outside.safetensors", url: "https://x/outside.safetensors", directory: "loras" }] } },
    ],
  }
  const partition = { partition_id: "p1", members: ["1"] }

  await assert.rejects(
    () => fetchPartitionRequirementsWith(async () => ({ ok: false, status: 500 }), prompt, [partition], workflow),
    /cannot verify partition assets.*500/i,
  )

  const sentBodies = []
  const req = await fetchPartitionRequirementsWith(
    async (_url, init) => {
      sentBodies.push(JSON.parse(init.body))
      return {
        ok: true,
        async json() {
          return { assets: [], unknown: [], node_packs: { packs: [], unknown: [] } }
        },
      }
    },
    prompt,
    [partition],
    workflow,
  )
  assert.equal(sentBodies[0].model_sources.length, 1)
  assert.equal(sentBodies[0].model_sources[0].name, "in_box.safetensors")
  assert.deepEqual(req.assetManifest.p1, { assets: [], unknown: [] })
})
