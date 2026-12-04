<template>
  <section class="telemetry-widget" :data-status="anomalyState.severity">
    <header class="telemetry-header">
      <h2>MicroIndex Retrieval Telemetry</h2>
      <span class="savings-pill">{{ tokenSavingsPercent }}% Tokens Saved</span>
    </header>

    <div class="metrics-grid">
      <article class="metric-card">
        <span class="label">P95 Search Latency</span>
        <strong>{{ p95LatencyMs.toFixed(1) }} ms</strong>
      </article>
      <article class="metric-card">
        <span class="label">Active Query Samples</span>
        <strong>{{ samples.length }}</strong>
      </article>
      <article class="metric-card">
        <span class="label">Baseline vs AST Tokens</span>
        <strong>{{ totalBaselineTokens }} / {{ totalAstTokens }}</strong>
      </article>
    </div>

    <footer class="telemetry-actions">
      <button type="button" @click="exportMetricsCsv">Export CSV Report</button>
    </footer>
  </section>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue';

export interface TelemetrySample {
  queryId: string;
  latencyMs: number;
  astTokens: number;
  baselineTokens: number;
  hitAt5: boolean;
  timestampIso: string;
}

export interface AnomalyStatus {
  severity: 'healthy' | 'warning' | 'critical';
  message: string;
  p95Ms: number;
}

const props = withDefaults(
  defineProps<{
    streamUrl: string;
    latencyBudgetMs?: number;
    maxSamples?: number;
  }>(),
  {
    latencyBudgetMs: 250,
    maxSamples: 100,
  },
);

const samples = ref<TelemetrySample[]>([]);
const connectionError = ref<string | null>(null);
let eventSource: EventSource | null = null;

const totalAstTokens = computed(() =>
  samples.value.reduce((acc, item) => acc + item.astTokens, 0),
);

const totalBaselineTokens = computed(() =>
  samples.value.reduce((acc, item) => acc + item.baselineTokens, 0),
);

const tokenSavingsPercent = computed(() =>
  computeTokenSavingsPercent(totalBaselineTokens.value, totalAstTokens.value),
);

const p95LatencyMs = computed(() => {
  if (samples.value.length === 0) {
    return 0;
  }
  const sorted = [...samples.value].map((s) => s.latencyMs).sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor(0.95 * (sorted.length - 1)));
  return sorted[idx];
});

const anomalyState = computed<AnomalyStatus>(() =>
  evaluateLatencyAnomaly(p95LatencyMs.value, props.latencyBudgetMs),
);

export function computeTokenSavingsPercent(baselineTokens: number, astTokens: number): number {
  if (baselineTokens <= 0) {
    return 0;
  }
  const savings = ((baselineTokens - astTokens) / baselineTokens) * 100;
  return Number(Math.max(0, Math.min(100, savings)).toFixed(2));
}

export function evaluateLatencyAnomaly(p95Ms: number, budgetMs: number): AnomalyStatus {
  if (p95Ms > budgetMs * 1.5) {
    return {
      severity: 'critical',
      message: `P95 retrieval latency (${p95Ms.toFixed(1)} ms) exceeded critical threshold.`,
      p95Ms,
    };
  }
  if (p95Ms > budgetMs) {
    return {
      severity: 'warning',
      message: `P95 retrieval latency (${p95Ms.toFixed(1)} ms) exceeded ${budgetMs} ms budget.`,
      p95Ms,
    };
  }
  return { severity: 'healthy', message: 'Latency within SLA budget.', p95Ms };
}

function connectTelemetryStream(): void {
  if (eventSource !== null) {
    eventSource.close();
  }
  connectionError.value = null;
  eventSource = new EventSource(props.streamUrl);

  eventSource.onmessage = (event: MessageEvent<string>) => {
    try {
      const parsed = JSON.parse(event.data) as TelemetrySample;
      const next = [...samples.value, parsed];
      samples.value = next.slice(-props.maxSamples);
    } catch {
      connectionError.value = 'Malformed telemetry SSE payload.';
    }
  };

  eventSource.onerror = () => {
    connectionError.value = 'Telemetry SSE stream disconnected; waiting to reconnect.';
  };
}

function exportMetricsCsv(): string {
  const header = 'query_id,latency_ms,ast_tokens,baseline_tokens,hit_at_5,timestamp_iso';
  const rows = samples.value.map(
    (item) =>
      `${item.queryId},${item.latencyMs},${item.astTokens},${item.baselineTokens},${item.hitAt5},${item.timestampIso}`,
  );
  return [header, ...rows].join('\n');
}

onMounted(() => {
  connectTelemetryStream();
});

onBeforeUnmount(() => {
  eventSource?.close();
  eventSource = null;
});
</script>
