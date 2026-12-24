import test from "node:test"
import assert from "node:assert/strict"

import {
  bindApiFetch,
  buildScalingCurveView,
  byteSize,
  candidateView,
  durationRange,
  moneyRange,
} from "./rentalConfirmationModel.js"

test("binds the ComfyUI request method to its API object", async () => {
  const api = {
    marker: "comfy-api",
    fetchApi(path) {
      assert.equal(this.marker, "comfy-api")
      return path
    },
  }

  assert.equal(await bindApiFetch(api)("/cloud_offload/test"), "/cloud_offload/test")
})

test("formats the cost and time ranges shown before rental", () => {
  assert.equal(moneyRange([0.12, 0.24]), "$0.12–$0.24")
  assert.equal(moneyRange([0.004, 0.009]), "$0.004–$0.009")
  assert.equal(durationRange([60, 120]), "1.0 min–2.0 min")
  assert.equal(byteSize(3 * 1024 ** 3), "3.0 GiB")
})

test("builds the safe candidate view with cache and rationale", () => {
  const view = candidateView(
    {
      provider: "runpod",
      gpu_type: "A100 80 GB",
      region: "US-MD-1",
      hourly_rate: 1.49,
      preparation: { coverage_percent: 88, missing_bytes: 2 * 1024 ** 3 },
      estimate: {
        total_job_cost_usd: [0.12, 0.24],
        startup_seconds: [60, 120],
        execution_seconds: [90, 180],
        confidence: "medium",
      },
    },
    { recommendation: { rationale: ["Fastest expected result."] } },
  )

  assert.deepEqual(view, {
    title: "runpod · A100 80 GB",
    region: "US-MD-1",
    hourly: "$1.49/hour",
    cost: "$0.12–$0.24",
    startup: "1.0 min–2.0 min",
    execution: "1.5 min–3.0 min",
    coverage: "88.0% prepared",
    missing: "2.0 GiB missing",
    confidence: "medium",
    rationale: ["Fastest expected result."],
  })
})

test("builds Pareto scaling curve view with topology, waves, and k>1 confirmation guard", () => {
  const curve = buildScalingCurveView({
    work_units: 8,
    recommendation: { candidate_id: "cand-1", plan_id: "plan-k4", total_slots: 4 },
    scaling_curve: [
      {
        plan_id: "plan-k1",
        candidate_id: "cand-1",
        pods: 1,
        gpus_per_pod: 1,
        total_slots: 1,
        waves: 8,
        wall_time_seconds: 240,
        total_cost_usd: 0.12,
        recommended: false,
      },
      {
        plan_id: "plan-k4",
        candidate_id: "cand-1",
        pods: 2,
        gpus_per_pod: 2,
        total_slots: 4,
        waves: 2,
        wall_time_seconds: [65, 80],
        total_cost_usd: [0.14, 0.18],
        recommended: true,
        allocation_plan_digest: "sha256:" + "a".repeat(64),
      },
    ],
  })

  assert.equal(curve.plans.length, 2)
  assert.equal(curve.recommended_plan_id, "plan-k4")
  assert.equal(curve.requires_explicit_confirm, true)
  assert.equal(curve.serial_batch_tip, null)
  assert.equal(curve.plans[0].topology, "1×1 = 1 slot")
  assert.equal(curve.plans[0].waves_label, "8 waves")
  assert.equal(curve.plans[1].topology, "2×2 = 4 slots")
  assert.equal(curve.plans[1].waves_label, "2 waves")
  assert.equal(curve.plans[1].recommended, true)
  assert.match(curve.plans[1].label, /2×2 = 4 slots · 2 waves · 1\.1 min–1\.3 min · \$0\.14–\$0\.18 · Recommended/)
})

test("shows a 1-line batch_size tip when work_units is 1", () => {
  const curve = buildScalingCurveView({
    work_units: 1,
    scaling_curve: [{ plan_id: "plan-1", pods: 1, gpus_per_pod: 1, total_slots: 1, waves: 1, wall_time_seconds: 30, total_cost_usd: 0.03, recommended: true }],
  })
  assert.equal(curve.requires_explicit_confirm, false)
  assert.match(curve.serial_batch_tip, /raise batch_size above 1/i)
})
