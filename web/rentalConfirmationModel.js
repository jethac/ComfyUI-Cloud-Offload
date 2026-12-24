export function moneyRange(values) {
  if (typeof values === "number" && Number.isFinite(values)) {
    const digits = Math.abs(values) < 0.1 ? 3 : 2
    return `$${values.toFixed(digits)}`
  }
  const range = Array.isArray(values) ? values.map(Number) : []
  if (range.length < 2 || range.some((item) => !Number.isFinite(item))) return "Cost unknown"
  const digits = Math.max(...range.map(Math.abs)) < 0.1 ? 3 : 2
  return `$${range[0].toFixed(digits)}–$${range[1].toFixed(digits)}`
}

function formatSingleDuration(seconds) {
  const num = Number(seconds)
  if (!Number.isFinite(num)) return "Time unknown"
  if (num < 60) return `${Math.max(0, Math.round(num))} sec`
  const minutes = num / 60
  return `${minutes < 10 ? minutes.toFixed(1) : Math.round(minutes)} min`
}

export function durationRange(values) {
  if (typeof values === "number" && Number.isFinite(values)) {
    return formatSingleDuration(values)
  }
  const range = Array.isArray(values) ? values.map(Number) : []
  if (range.length < 2 || range.some((item) => !Number.isFinite(item))) return "Time unknown"
  return `${formatSingleDuration(range[0])}–${formatSingleDuration(range[1])}`
}

export function byteSize(value) {
  let amount = Math.max(0, Number(value || 0))
  const units = ["B", "KiB", "MiB", "GiB", "TiB"]
  let unit = 0
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024
    unit += 1
  }
  return `${amount.toFixed(unit > 1 && amount < 10 ? 1 : 0)} ${units[unit]}`
}

export function bindApiFetch(apiObject) {
  return apiObject.fetchApi.bind(apiObject)
}

export function candidateView(candidate = {}, report = {}) {
  const estimate = candidate.estimate || {}
  const preparation = candidate.preparation || {}
  const rationale = report.recommendation?.rationale || [
    `Compatible GPU choice${candidate.rank ? ` ranked ${candidate.rank}` : ""}.`,
  ]
  return {
    title: `${candidate.provider || "Provider"} · ${candidate.gpu_type || "GPU"}`,
    region: candidate.region || "Region selected at launch",
    hourly: Number.isFinite(Number(candidate.hourly_rate))
      ? `$${Number(candidate.hourly_rate).toFixed(2)}/hour`
      : "Hourly price unknown",
    cost: moneyRange(estimate.total_job_cost_usd),
    startup: durationRange(estimate.startup_seconds),
    execution: durationRange(estimate.execution_seconds),
    coverage: `${Number(preparation.coverage_percent || 0).toFixed(1)}% prepared`,
    missing: `${byteSize(preparation.missing_bytes)} missing`,
    confidence: estimate.confidence || "unknown",
    rationale,
  }
}

export function buildScalingCurveView(report = {}) {
  const rawCurve = Array.isArray(report.scaling_curve) ? report.scaling_curve : []
  const recPlanId = report.recommendation?.plan_id ? String(report.recommendation.plan_id) : null
  const workUnits = Math.max(1, Math.trunc(Number(report.work_units ?? report.batch_size ?? 1)) || 1)

  const plans = rawCurve.map((entry = {}, index) => {
    const pods = Math.max(1, Math.trunc(Number(entry.pods ?? 1)) || 1)
    const gpusPerPod = Math.max(1, Math.trunc(Number(entry.gpus_per_pod ?? 1)) || 1)
    const totalSlots = Math.max(
      1,
      Math.trunc(Number(entry.total_slots ?? entry.slots ?? pods * gpusPerPod)) || 1,
    )
    const waves = Math.max(1, Math.trunc(Number(entry.waves ?? 1)) || 1)
    const planId = String(entry.plan_id || `plan-${index + 1}`)
    const recommended = Boolean(entry.recommended || (recPlanId && planId === recPlanId))
    const wallTime = durationRange(entry.wall_time_seconds ?? entry.wall_seconds)
    const totalCost = moneyRange(entry.total_cost_usd)
    const topology =
      totalSlots === 1
        ? "1×1 = 1 slot"
        : `${pods}×${gpusPerPod} = ${totalSlots} slots`
    const wavesLabel = `${waves} wave${waves === 1 ? "" : "s"}`
    return {
      plan_id: planId,
      candidate_id: String(entry.candidate_id || report.recommendation?.candidate_id || ""),
      pods,
      gpus_per_pod: gpusPerPod,
      total_slots: totalSlots,
      waves,
      waves_label: wavesLabel,
      wall_time: wallTime,
      total_cost: totalCost,
      recommended,
      allocation_plan_digest: entry.allocation_plan_digest
        ? String(entry.allocation_plan_digest)
        : report.allocation_plan_digest
          ? String(report.allocation_plan_digest)
          : null,
      chunk_size: Math.max(1, Math.trunc(Number(entry.chunk_size ?? entry.micro_batch_size ?? 1)) || 1),
      chunks: Math.max(1, Math.trunc(Number(entry.chunks ?? entry.num_chunks ?? 1)) || 1),
      topology,
      label: `${topology} · ${wavesLabel} · ${wallTime} · ${totalCost}${recommended ? " · Recommended" : ""}`,
    }
  })

  const recommendedPlan =
    plans.find((item) => item.recommended) ||
    (recPlanId ? plans.find((item) => item.plan_id === recPlanId) : null) ||
    plans[0] ||
    null

  return {
    plans,
    work_units: workUnits,
    recommended_plan_id: recommendedPlan ? recommendedPlan.plan_id : recPlanId,
    serial_batch_tip:
      workUnits === 1
        ? "Tip: raise batch_size above 1 to enable parallel multi-GPU sharding."
        : null,
    requires_explicit_confirm: Boolean(
      (recommendedPlan && recommendedPlan.total_slots > 1) ||
        Number(report.recommendation?.total_slots || 1) > 1,
    ),
  }
}
