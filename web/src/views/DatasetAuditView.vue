<script setup lang="ts">
import type { EChartsCoreOption } from 'echarts'
import { computed } from 'vue'
import EChartPanel from '../components/EChartPanel.vue'
import type { BiReport } from '../types/ids'
import { translateCleaningRuleEs } from '../utils/i18nEs'

const props = defineProps<{ report: BiReport }>()

const funnelOption = computed<EChartsCoreOption>(() => {
  const raw = props.report.data_audit.raw
  const clean = props.report.data_audit.cleaned
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: { top: 0, textStyle: { color: '#B5BCC4' } },
    grid: { left: 64, right: 20, top: 38, bottom: 32 },
    xAxis: {
      type: 'category',
      data: ['CSV Original', 'Tras Deduplicación Interna', 'Tras Purga de Fugas'],
    },
    yAxis: { type: 'value', splitLine: { lineStyle: { color: '#3E4551' } } },
    series: [
      {
        name: 'Entrenamiento',
        type: 'bar',
        itemStyle: { color: '#76ABAE' },
        data: [raw.train_rows, clean.train_rows_after_dedup, clean.train_rows_after_dedup],
      },
      {
        name: 'Evaluación',
        type: 'bar',
        itemStyle: { color: '#9EB0C0' },
        data: [raw.test_rows, clean.test_rows_after_dedup, clean.test_rows_final],
      },
    ],
  }
})

const categoryComparisonOption = computed<EChartsCoreOption>(() => {
  const rawCats = props.report.data_audit.categories.test_raw
  const cleanCats = props.report.data_audit.categories.test_clean
  const ordered = Object.keys(rawCats).sort((a, b) => (rawCats[b] ?? 0) - (rawCats[a] ?? 0))
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: { top: 0, textStyle: { color: '#B5BCC4' } },
    grid: { left: 60, right: 16, top: 38, bottom: 56 },
    xAxis: { type: 'category', data: ordered, axisLabel: { rotate: 24 } },
    yAxis: { type: 'value', splitLine: { lineStyle: { color: '#3E4551' } } },
    series: [
      {
        name: 'Prueba Cruda',
        type: 'bar',
        itemStyle: { color: '#6E7785' },
        data: ordered.map((c) => rawCats[c] ?? 0),
      },
      {
        name: 'Prueba Limpia (Inédita)',
        type: 'bar',
        itemStyle: { color: '#76ABAE' },
        data: ordered.map((c) => cleanCats[c] ?? 0),
      },
    ],
  }
})
</script>

<template>
  <section class="bento-grid">
    <div class="bento-kpi span-3">
      <div class="kpi-label">Duplicados en Entrenamiento</div>
      <div class="kpi-value">{{ report.data_audit.cleaned.train_duplicates_removed.toLocaleString() }}</div>
      <div class="kpi-note">
        {{ report.data_audit.raw.train_rows.toLocaleString() }} &rarr;
        {{ report.data_audit.cleaned.train_rows_after_dedup.toLocaleString() }} flujos únicos
      </div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">Duplicados en Evaluación</div>
      <div class="kpi-value">{{ report.data_audit.cleaned.test_duplicates_removed.toLocaleString() }}</div>
      <div class="kpi-note">
        {{ report.data_audit.raw.test_rows.toLocaleString() }} &rarr;
        {{ report.data_audit.cleaned.test_rows_after_dedup.toLocaleString() }} flujos únicos
      </div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">Fugas Entre Conjuntos Purgadas</div>
      <div class="kpi-value kpi-value-accent">
        {{ report.data_audit.cleaned.test_overlap_purged.toLocaleString() }}
      </div>
      <div class="kpi-note">Vectores presentes en entrenamiento removidos de prueba</div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">Cambio en Tasa de Ataques</div>
      <div class="kpi-value">
        {{ (report.data_audit.raw.test_attack_rate * 100).toFixed(1) }}% &rarr;
        {{ (report.data_audit.cleaned.test_attack_rate * 100).toFixed(1) }}%
      </div>
      <div class="kpi-note">Balance real tras limpiar repeticiones de Generic</div>
    </div>

    <div class="bento-card span-7">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Embudo de Limpieza Anti-Fuga</h3>
          <p class="panel-subtitle">Volumen de registros en cada etapa de depuración</p>
        </div>
      </div>
      <EChartPanel :option="funnelOption" height="295px" />
    </div>

    <div class="bento-card span-5">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Reglas de Higiene y Trazabilidad</h3>
          <p class="panel-subtitle">Fuente: Cyber Range Lab — UNSW Canberra</p>
        </div>
      </div>
      <ul class="rules-list">
        <li v-for="rule in report.data_audit.cleaning_rules" :key="rule">
          {{ translateCleaningRuleEs(rule) }}
        </li>
      </ul>
    </div>

    <div class="bento-card span-12">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Distribución por Categoría en Evaluación: Crudo vs. Limpio</h3>
          <p class="panel-subtitle">
            Evidencia por qué evaluar sin deduplicar infla artificialmente las métricas
          </p>
        </div>
      </div>
      <EChartPanel :option="categoryComparisonOption" height="285px" />
    </div>
  </section>
</template>

<style scoped>
.rules-list {
  margin: 0;
  padding-left: 1.15rem;
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
  color: var(--ch-text-muted);
  font-size: 0.85rem;
  line-height: 1.45;
}
</style>
