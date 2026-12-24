import assert from "node:assert/strict"
import test from "node:test"

import {
  cacheBenefit,
  disclosureFor,
  estimateRunPodStorageMonthly,
  normalizePreparedStorage,
  mountPreparedStorage,
  recommendRightSizedVolumeGb,
  validatePreparedStorage,
  volumeDeleteQuery,
} from "./preparedStorage.js"

class FakeElement {
  constructor() {
    this.checked = false
    this.value = ""
    this.hidden = false
    this.textContent = ""
    this.style = {}
    this.listeners = {}
  }

  addEventListener(type, callback) {
    this.listeners[type] = callback
  }
}

class FakeContainer extends FakeElement {
  constructor() {
    super()
    this.elements = new Map()
  }

  querySelector(selector) {
    if (!this.elements.has(selector)) this.elements.set(selector, new FakeElement())
    return this.elements.get(selector)
  }
}

function response(payload, ok = true, status = 200) {
  return { ok, status, json: async () => payload }
}

test("prepared storage is opt-in and keeps safe defaults", () => {
  const policy = normalizePreparedStorage()
  assert.equal(policy.enabled, false)
  assert.equal(policy.policy, "smart")
  assert.equal(policy.cache_private_assets, false)
  assert.equal(policy.confirmed, false)
})

test("first-run disclosure explains cost, locality, fallback, privacy, and deletion", () => {
  const disclosure = disclosureFor({
    enabled: true,
    region: "US-KS-2",
    managed_size_gb: 100,
    cold_fallback: "ask",
    cache_private_assets: true,
  })
  assert.equal(disclosure.published_estimated_monthly_usd, 9)
  assert.match(disclosure.placement, /US-KS-2/)
  assert.match(disclosure.fallback, /decision/)
  assert.match(disclosure.private_assets, /Gated\/private/)
  assert.match(disclosure.deletion, /separate confirmed action/)
  assert.equal(disclosure.standard_monthly_usd, 9)
  assert.equal(disclosure.high_performance_monthly_usd, 14)
  assert.match(disclosure.pricing_summary, /\$0\.09\/GB\/mo STANDARD.*\$0\.14\/GB\/mo HIGH_PERFORMANCE/)
  assert.match(disclosure.roi_gate, /30-day break-even ROI/)
})

test("recommends right-sized volume clamped to 20..maxGb", () => {
  assert.equal(recommendRightSizedVolumeGb(10), 20)
  assert.equal(recommendRightSizedVolumeGb(50), 65)
  assert.equal(recommendRightSizedVolumeGb(5000), 4000)
})

test("RunPod published estimate uses flat v2 rates by tier", () => {
  assert.equal(estimateRunPodStorageMonthly(1000), 90)
  assert.equal(estimateRunPodStorageMonthly(1001), 90.09)
  assert.equal(estimateRunPodStorageMonthly(1000, "high_performance"), 140)
  assert.equal(estimateRunPodStorageMonthly(100, "HIGH_PERFORMANCE"), 14)
  assert.throws(() => estimateRunPodStorageMonthly(100, "UNKNOWN"), /Unsupported RunPod storage tier/)
})

test("reviewed policy is a stable normalized snapshot", () => {
  const live = { enabled: true, region: "US-KS-2", managed_size_gb: 250 }
  const reviewed = normalizePreparedStorage(live)
  live.region = "EU-RO-1"
  live.managed_size_gb = 4000
  assert.equal(reviewed.region, "US-KS-2")
  assert.equal(reviewed.managed_size_gb, 250)
})

test("pinned policy refuses an automatic region", () => {
  assert.match(
    validatePreparedStorage({ enabled: true, policy: "pinned", region: "auto" }),
    /concrete RunPod datacenter/
  )
})

test("cache benefit presents health evidence in user units", () => {
  assert.deepEqual(
    cacheBenefit({
      recent_benefit: { attempts: 3, bytes: 1024 ** 3, saved_ms: 12500, lost_ms: 500 },
    }),
    { attempts: 3, bytes: "1.00 GiB", saved: "12.5s saved", lost: "0.5s slower" }
  )
})

test("provider deletion query carries the exact typed provider id", () => {
  assert.equal(
    volumeDeleteQuery(true, "vol id/1"),
    "delete_provider=true&confirm_provider_volume_id=vol+id%2F1"
  )
  assert.equal(volumeDeleteQuery(false), "delete_provider=false")
})

test("mounted create rejects a legacy 9 GB policy and sends a valid 10 GB policy", async () => {
  const calls = []
  const container = new FakeContainer()
  const fetchApi = async (path, options) => {
    calls.push({ path, options })
    if (path === "/cloud_offload/cache/status") {
      return response({ policy: { enabled: true, confirmed: true, region: "US-KS-2" }, volumes: [] })
    }
    return response({})
  }
  mountPreparedStorage(container, { fetchApi, confirmAction: () => true })
  await new Promise((resolve) => setImmediate(resolve))

  const enabled = container.querySelector("[data-cache-enabled]")
  const size = container.querySelector("[data-cache-size]")
  const create = container.querySelector("[data-cache-create]")
  enabled.checked = true

  size.value = "9"
  await create.listeners.click()
  assert.equal(calls.some(({ path }) => path === "/cloud_offload/cache/volumes"), false)

  size.value = "10"
  await create.listeners.click()
  const createCall = calls.find(({ path }) => path === "/cloud_offload/cache/volumes")
  assert.ok(createCall)
  assert.equal(JSON.parse(createCall.options.body).size_gb, 10)
})
