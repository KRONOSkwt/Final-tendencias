<script setup lang="ts">
import type { EChartsCoreOption } from 'echarts'
import { computed } from 'vue'
import EChartPanel from '../components/EChartPanel.vue'
import type { BiReport } from '../types/ids'
import { describeFeatureEs } from '../utils/i18nEs'

const props = defineProps<{ report: BiReport }>()

const shapOption = computed<EChartsCoreOption>(() => {
  const items = [...props.report.shap_global].slice(0, 12).reverse()
  return {
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (params: unknown) => {
        const list = params as Array<{ dataIndex: number }>
        const item = items[list[0]?.dataIndex ?? 0]
        if (!item) return ''
        return `<strong>${item.feature}</strong><br/>${describeFeatureEs(item.feature, item.description)}<br/>|SHAP| medio: ${item.mean_abs_shap.toFixed(4)}`
      },
    },
    grid: { left: 125, right: 20, top: 16, bottom: 32 },
    xAxis: {
      type: 'value',
      name: '|SHAP| medio',
      splitLine: { lineStyle: { color: '#3E4551' } },
    },
    yAxis: { type: 'category', data: items.map((i) => i.feature) },
    series: [
      {
        name: '|SHAP| medio',
        type: 'bar',
        data: items.map((i) => i.mean_abs_shap),
        itemStyle: {
          color: (p: { dataIndex: number }) =>
            items[p.dataIndex] && items[p.dataIndex]!.mean_signed_shap >= 0 ? '#76ABAE' : '#9EB0C0',
        },
      },
    ],
  }
})

const perCategoryOption = computed<EChartsCoreOption>(() => {
  const lgbmMap = new Map(props.report.models.lightgbm.per_category.map((c) => [c.category, c.rate]))
  const aeMap = new Map(props.report.models.autoencoder.per_category.map((c) => [c.category, c.rate]))
  const categories = props.report.models.lightgbm.per_category.map((c) => c.category)
  return {
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      valueFormatter: (v: unknown) => `${(Number(v) * 100).toFixed(1)}%`,
    },
    legend: { top: 0, textStyle: { color: '#B5BCC4' } },
    grid: { left: 48, right: 16, top: 38, bottom: 56 },
    xAxis: { type: 'category', data: categories, axisLabel: { rotate: 26 } },
    yAxis: {
      type: 'value',
      min: 0,
      max: 1,
      splitLine: { lineStyle: { color: '#3E4551' } },
      axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
    },
    series: [
      {
        name: 'LightGBM (Supervisado)',
        type: 'bar',
        itemStyle: { color: '#76ABAE' },
        data: categories.map((c) => lgbmMap.get(c) ?? 0),
      },
      {
        name: 'Autoencoder (No supervisado)',
        type: 'bar',
        itemStyle: { color: '#C4A484' },
        data: categories.map((c) => aeMap.get(c) ?? 0),
      },
    ],
  }
})

const confusionOption = computed<EChartsCoreOption>(() => {
  const classes = props.report.multiclass.classes
  const matrix = props.report.multiclass.confusion_matrix
  const points: Array<[number, number, number]> = []
  for (let row = 0; row < matrix.length; row++) {
    const rowArr = matrix[row] ?? []
    const rowSum = Math.max(rowArr.reduce((acc, v) => acc + v, 0), 1)
    for (let col = 0; col < rowArr.length; col++) {
      const pct = Number(((rowArr[col] ?? 0) / rowSum).toFixed(3))
      points.push([col, row, pct])
    }
  }
  return {
    tooltip: {
      position: 'top',
      formatter: (p: { value: [number, number, number] }) => {
        const [col, row, pct] = p.value
        const rawCount = matrix[row]?.[col] ?? 0
        return `Real: <strong>${classes[row]}</strong><br/>Predicho: <strong>${classes[col]}</strong><br/>Proporción: ${(pct * 100).toFixed(1)}% (${rawCount.toLocaleString()})`
      },
    },
    grid: { left: 96, right: 20, top: 16, bottom: 72 },
    xAxis: { type: 'category', data: classes, axisLabel: { rotate: 32, fontSize: 11 } },
    yAxis: { type: 'category', data: classes, axisLabel: { fontSize: 11 } },
    visualMap: {
      min: 0,
      max: 1,
      show: false,
      inRange: { color: ['#282D35', '#4D7275', '#76ABAE'] },
    },
    series: [
      {
        type: 'heatmap',
        data: points,
        label: {
          show: true,
          fontSize: 10,
          color: '#EEEEEE',
          formatter: (p: { value: [number, number, number] }) =>
            p.value[2] >= 0.05 ? `${Math.round(p.value[2] * 100)}%` : '',
        },
      },
    ],
  }
})
</script>

<template>
  <section class="bento-grid">
    <div class="bento-card span-5">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Importancia Global SHAP</h3>
          <p class="panel-subtitle">Señales de red que más influyen en LightGBM</p>
        </div>
      </div>
      <EChartPanel :option="shapOption" height="330px" />
    </div>

    <div class="bento-card span-7">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Tasa de Detección por Categoría vs. Especificidad</h3>
          <p class="panel-subtitle">Cobertura en las 9 familias de ataque y acierto sobre tráfico normal</p>
        </div>
      </div>
      <EChartPanel :option="perCategoryOption" height="330px" />
    </div>

    <div class="bento-card span-7">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Matriz de Confusión Multiclase (Normalizada)</h3>
          <p class="panel-subtitle">
            F1 Macro: {{ (report.multiclass.macro_f1 * 100).toFixed(1) }}% | F1 Ponderado:
            {{ (report.multiclass.weighted_f1 * 100).toFixed(1) }}%
          </p>
        </div>
      </div>
      <EChartPanel :option="confusionOption" height="350px" />
    </div>

    <div class="bento-card span-5">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Desglose por Familia de Ataque</h3>
          <p class="panel-subtitle">Evidencia el efecto del desbalance en clases minoritarias</p>
        </div>
      </div>
      <div style="overflow-x: auto">
        <table class="data-table">
          <thead>
            <tr>
              <th>Categoría</th>
              <th>Precisión</th>
              <th>Recall</th>
              <th>F1</th>
              <th>Soporte</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in report.multiclass.per_class" :key="row.category">
              <td><strong>{{ row.category }}</strong></td>
              <td>{{ (row.precision * 100).toFixed(1) }}%</td>
              <td>{{ (row.recall * 100).toFixed(1) }}%</td>
              <td>{{ (row.f1 * 100).toFixed(1) }}%</td>
              <td>{{ row.support.toLocaleString() }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</template>
