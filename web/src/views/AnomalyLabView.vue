<script setup lang="ts">
import type { EChartsCoreOption } from 'echarts'
import { computed } from 'vue'
import EChartPanel from '../components/EChartPanel.vue'
import type { BiReport } from '../types/ids'

const props = defineProps<{ report: BiReport }>()

const ae = computed(() => props.report.models.autoencoder)
const zd = computed(() => props.report.zero_day_experiment)

const histogramOption = computed<EChartsCoreOption>(() => {
  const bins = ae.value.error_histogram ?? []
  return {
    tooltip: { trigger: 'axis' },
    legend: { top: 0, textStyle: { color: '#B5BCC4' } },
    grid: { left: 52, right: 20, top: 38, bottom: 48 },
    xAxis: {
      type: 'category',
      name: 'MSE de Reconstrucción',
      nameLocation: 'middle',
      nameGap: 28,
      data: bins.map((b) => b.bin_start.toFixed(2)),
    },
    yAxis: {
      type: 'value',
      splitLine: { lineStyle: { color: '#3E4551' } },
      axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)}%` },
    },
    series: [
      {
        name: 'Tráfico Normal',
        type: 'bar',
        itemStyle: { color: 'rgba(127, 176, 142, 0.78)' },
        data: bins.map((b) => b.normal_pct),
      },
      {
        name: 'Tráfico de Ataque',
        type: 'bar',
        itemStyle: { color: 'rgba(201, 122, 126, 0.78)' },
        data: bins.map((b) => b.attack_pct),
      },
    ],
  }
})

const sweepOption = computed<EChartsCoreOption>(() => {
  const sweep = ae.value.threshold_sweep
  return {
    tooltip: { trigger: 'axis' },
    legend: { top: 0, textStyle: { color: '#B5BCC4' } },
    grid: { left: 48, right: 20, top: 38, bottom: 48 },
    xAxis: {
      type: 'category',
      name: 'Umbral MSE',
      nameLocation: 'middle',
      nameGap: 28,
      data: sweep.map((s) => s.threshold.toFixed(3)),
    },
    yAxis: {
      type: 'value',
      min: 0,
      max: 1,
      splitLine: { lineStyle: { color: '#3E4551' } },
      axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
    },
    series: [
      { name: 'Recall', type: 'line', smooth: true, itemStyle: { color: '#7FB08E' }, data: sweep.map((s) => s.recall) },
      { name: 'Precisión', type: 'line', smooth: true, itemStyle: { color: '#76ABAE' }, data: sweep.map((s) => s.precision) },
      { name: 'Puntaje F1', type: 'line', smooth: true, itemStyle: { color: '#9EB0C0' }, data: sweep.map((s) => s.f1) },
      { name: 'Tasa Falsos Positivos', type: 'line', smooth: true, itemStyle: { color: '#C4A484' }, data: sweep.map((s) => s.fpr) },
    ],
  }
})

const trainingLossOption = computed<EChartsCoreOption>(() => {
  const hist = ae.value.training_history ?? []
  return {
    tooltip: { trigger: 'axis' },
    legend: { top: 0, textStyle: { color: '#B5BCC4' } },
    grid: { left: 56, right: 20, top: 38, bottom: 36 },
    xAxis: { type: 'category', data: hist.map((h) => `Ép. ${h.epoch}`) },
    yAxis: {
      type: 'value',
      name: 'Pérdida MSE',
      splitLine: { lineStyle: { color: '#3E4551' } },
    },
    series: [
      { name: 'MSE Entrenamiento Normal', type: 'line', smooth: true, itemStyle: { color: '#76ABAE' }, data: hist.map((h) => h.train_loss) },
      { name: 'MSE Validación Normal', type: 'line', smooth: true, itemStyle: { color: '#7FB08E' }, data: hist.map((h) => h.val_loss) },
    ],
  }
})
</script>

<template>
  <section class="bento-grid">
    <div class="bento-kpi span-3">
      <div class="kpi-label">Categoría Excluida (Zero-Day)</div>
      <div class="kpi-value kpi-value-accent">{{ zd.held_out_category }}</div>
      <div class="kpi-note">{{ zd.held_out_test_count.toLocaleString() }} flujos inéditos en prueba</div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">Recall Supervisado Ciego</div>
      <div class="kpi-value">{{ (zd.supervised_blind_recall * 100).toFixed(1) }}%</div>
      <div class="kpi-note">
        Detectados {{ zd.supervised_blind_detected }} / {{ zd.held_out_test_count }} por similitud estructural
      </div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">Recall Autoencoder (Sin Etiquetas)</div>
      <div class="kpi-value">{{ (zd.autoencoder_recall * 100).toFixed(1) }}%</div>
      <div class="kpi-note">
        Detectados {{ zd.autoencoder_detected }} / {{ zd.held_out_test_count }} entrenando solo con tráfico sano
      </div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">Recall Híbrido Global</div>
      <div class="kpi-value">{{ (zd.hybrid_overall_recall * 100).toFixed(2) }}%</div>
      <div class="kpi-note">
        En {{ zd.held_out_category }}: {{ (zd.hybrid_recall * 100).toFixed(1) }}% | FPR global:
        {{ (zd.hybrid_overall_fpr * 100).toFixed(1) }}%
      </div>
    </div>

    <div class="bento-card span-7">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Densidad de Error de Reconstrucción (Normal vs. Ataque)</h3>
          <p class="panel-subtitle">
            Umbral calibrado en validación normal (percentil 90): {{ ae.metrics.threshold.toFixed(4) }}
          </p>
        </div>
      </div>
      <EChartPanel :option="histogramOption" height="300px" />
    </div>

    <div class="bento-card span-5">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Conclusiones Arquitectónicas</h3>
          <p class="panel-subtitle">Por qué la defensa en profundidad supera a un modelo aislado</p>
        </div>
      </div>
      <ul class="takeaway-list">
        <li>
          <strong>Calibración sin fugas:</strong> El umbral de anomalía se fija en el percentil 90
          ({{ ae.normal_quantiles?.p90 }}) de validación normal sin ver un solo ataque.
        </li>
        <li>
          <strong>Cobertura complementaria:</strong> El modelo supervisado destaca en exploits conocidos; el
          Autoencoder detecta comportamientos atípicos como <code>Generic</code>, <code>Analysis</code> y
          <code>Backdoor</code> sin firmas previas.
        </li>
        <li>
          <strong>Balance de costo operativo:</strong> Bajar el umbral MSE eleva el Recall a cambio de mayor
          volumen de alertas (FPR); el Inspector permite calibrarlo en vivo.
        </li>
      </ul>
    </div>

    <div class="bento-card span-6">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Sensibilidad al Umbral MSE</h3>
          <p class="panel-subtitle">Equilibrio entre amenazas omitidas y fatiga de alertas</p>
        </div>
      </div>
      <EChartPanel :option="sweepOption" height="275px" />
    </div>

    <div class="bento-card span-6">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Convergencia del Autoencoder PyTorch</h3>
          <p class="panel-subtitle">Arquitectura: {{ ae.hyperparameters.architecture }}</p>
        </div>
      </div>
      <EChartPanel :option="trainingLossOption" height="275px" />
    </div>
  </section>
</template>

<style scoped>
.takeaway-list {
  margin: 0;
  padding-left: 1.15rem;
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
  color: var(--ch-text-muted);
  font-size: 0.85rem;
  line-height: 1.5;
}

.takeaway-list strong {
  color: var(--ch-text);
}
</style>
