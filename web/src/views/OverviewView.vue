<script setup lang="ts">
import type { EChartsCoreOption } from 'echarts'
import { computed, ref } from 'vue'
import EChartPanel from '../components/EChartPanel.vue'
import type { BiReport } from '../types/ids'
import { translateHyperparamKeyEs, translateHyperparamValEs } from '../utils/i18nEs'

const props = defineProps<{ report: BiReport }>()

type ModelKey = 'lightgbm' | 'xgboost' | 'autoencoder'
const selectedModel = ref<ModelKey>('lightgbm')

const modelLabels: Record<ModelKey, string> = {
  lightgbm: 'LightGBM (Supervisado)',
  xgboost: 'XGBoost (Supervisado)',
  autoencoder: 'Autoencoder PyTorch (No supervisado)',
}

const activeModel = computed(() => props.report.models[selectedModel.value])
const pct = (value: number) => `${(value * 100).toFixed(2)}%`

const comparisonOption = computed<EChartsCoreOption>(() => {
  const keys: ModelKey[] = ['lightgbm', 'xgboost', 'autoencoder']
  const names = ['LightGBM', 'XGBoost', 'Autoencoder (DL)']
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: { top: 0, textStyle: { color: '#B5BCC4' } },
    grid: { left: 48, right: 16, top: 38, bottom: 28 },
    xAxis: { type: 'category', data: names, axisLine: { lineStyle: { color: '#3E4551' } } },
    yAxis: {
      type: 'value',
      min: 0,
      max: 1,
      splitLine: { lineStyle: { color: '#3E4551' } },
      axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
    },
    series: [
      {
        name: 'PR-AUC',
        type: 'bar',
        itemStyle: { color: '#76ABAE' },
        data: keys.map((k) => Number(props.report.models[k].metrics.pr_auc.toFixed(4))),
      },
      {
        name: 'ROC-AUC',
        type: 'bar',
        itemStyle: { color: '#9EB0C0' },
        data: keys.map((k) => Number(props.report.models[k].metrics.roc_auc.toFixed(4))),
      },
      {
        name: 'Recall',
        type: 'bar',
        itemStyle: { color: '#7FB08E' },
        data: keys.map((k) => Number(props.report.models[k].metrics.recall.toFixed(4))),
      },
      {
        name: 'Precisión',
        type: 'bar',
        itemStyle: { color: '#C4A484' },
        data: keys.map((k) => Number(props.report.models[k].metrics.precision.toFixed(4))),
      },
    ],
  }
})

const prCurveOption = computed<EChartsCoreOption>(() => ({
  tooltip: { trigger: 'axis' },
  legend: { top: 0, textStyle: { color: '#B5BCC4' } },
  grid: { left: 48, right: 20, top: 38, bottom: 38 },
  xAxis: {
    type: 'value',
    name: 'Recall',
    min: 0,
    max: 1,
    nameLocation: 'middle',
    nameGap: 24,
    splitLine: { lineStyle: { color: '#3E4551' } },
  },
  yAxis: {
    type: 'value',
    name: 'Precisión',
    min: 0,
    max: 1,
    splitLine: { lineStyle: { color: '#3E4551' } },
  },
  series: [
    {
      name: `LightGBM (${props.report.models.lightgbm.metrics.pr_auc.toFixed(3)})`,
      type: 'line',
      showSymbol: false,
      lineStyle: { width: 2.5, color: '#76ABAE' },
      data: props.report.models.lightgbm.curves.pr.map((p) => [p.x, p.y]),
    },
    {
      name: `XGBoost (${props.report.models.xgboost.metrics.pr_auc.toFixed(3)})`,
      type: 'line',
      showSymbol: false,
      lineStyle: { width: 2.2, color: '#9EB0C0', type: 'dashed' },
      data: props.report.models.xgboost.curves.pr.map((p) => [p.x, p.y]),
    },
    {
      name: `Autoencoder (${props.report.models.autoencoder.metrics.pr_auc.toFixed(3)})`,
      type: 'line',
      showSymbol: false,
      lineStyle: { width: 2.5, color: '#C4A484' },
      data: props.report.models.autoencoder.curves.pr.map((p) => [p.x, p.y]),
    },
  ],
}))

const rocCurveOption = computed<EChartsCoreOption>(() => ({
  tooltip: { trigger: 'axis' },
  legend: { top: 0, textStyle: { color: '#B5BCC4' } },
  grid: { left: 48, right: 20, top: 38, bottom: 38 },
  xAxis: {
    type: 'value',
    name: 'Tasa de Falsos Positivos',
    min: 0,
    max: 1,
    nameLocation: 'middle',
    nameGap: 24,
    splitLine: { lineStyle: { color: '#3E4551' } },
  },
  yAxis: {
    type: 'value',
    name: 'Tasa de Verdaderos Positivos',
    min: 0,
    max: 1,
    splitLine: { lineStyle: { color: '#3E4551' } },
  },
  series: [
    {
      name: `LightGBM (${props.report.models.lightgbm.metrics.roc_auc.toFixed(3)})`,
      type: 'line',
      showSymbol: false,
      lineStyle: { width: 2.5, color: '#76ABAE' },
      data: props.report.models.lightgbm.curves.roc.map((p) => [p.x, p.y]),
    },
    {
      name: `XGBoost (${props.report.models.xgboost.metrics.roc_auc.toFixed(3)})`,
      type: 'line',
      showSymbol: false,
      lineStyle: { width: 2.2, color: '#9EB0C0', type: 'dashed' },
      data: props.report.models.xgboost.curves.roc.map((p) => [p.x, p.y]),
    },
    {
      name: `Autoencoder (${props.report.models.autoencoder.metrics.roc_auc.toFixed(3)})`,
      type: 'line',
      showSymbol: false,
      lineStyle: { width: 2.5, color: '#C4A484' },
      data: props.report.models.autoencoder.curves.roc.map((p) => [p.x, p.y]),
    },
  ],
}))
</script>

<template>
  <section class="bento-grid">
    <div class="bento-kpi span-3">
      <div class="kpi-label">PR-AUC Supervisado (LightGBM)</div>
      <div class="kpi-value kpi-value-accent">{{ pct(report.models.lightgbm.metrics.pr_auc) }}</div>
      <div class="kpi-note">ROC-AUC: {{ pct(report.models.lightgbm.metrics.roc_auc) }}</div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">Recall de Ataques</div>
      <div class="kpi-value">{{ pct(report.models.lightgbm.metrics.recall) }}</div>
      <div class="kpi-note">
        Falsos negativos: {{ report.models.lightgbm.metrics.confusion_matrix.fn.toLocaleString() }}
      </div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">PR-AUC Autoencoder (DL)</div>
      <div class="kpi-value">{{ pct(report.models.autoencoder.metrics.pr_auc) }}</div>
      <div class="kpi-note">Entrenado únicamente con tráfico normal</div>
    </div>

    <div class="bento-kpi span-3">
      <div class="kpi-label">Flujos de Evaluación Inéditos</div>
      <div class="kpi-value">{{ report.data_audit.cleaned.test_rows_final.toLocaleString() }}</div>
      <div class="kpi-note">
        Purgados
        {{
          (
            report.data_audit.cleaned.test_duplicates_removed +
            report.data_audit.cleaned.test_overlap_purged
          ).toLocaleString()
        }}
        duplicados / fugas
      </div>
    </div>

    <div class="bento-card span-7">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Comparativa de Paradigmas</h3>
          <p class="panel-subtitle">
            Boosting supervisado frente a Autoencoder no supervisado
          </p>
        </div>
      </div>
      <EChartPanel :option="comparisonOption" height="300px" />
    </div>

    <div class="bento-card span-5">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Matriz de Decisión</h3>
          <p class="panel-subtitle">{{ modelLabels[selectedModel] }}</p>
        </div>
        <select v-model="selectedModel" class="model-select">
          <option value="lightgbm">LightGBM</option>
          <option value="xgboost">XGBoost</option>
          <option value="autoencoder">Autoencoder</option>
        </select>
      </div>

      <div class="cm-grid">
        <div class="cm-cell cm-safe">
          <span class="cm-tag">Verdadero Negativo (Normal permitido)</span>
          <strong>{{ activeModel.metrics.confusion_matrix.tn.toLocaleString() }}</strong>
        </div>
        <div class="cm-cell cm-warn">
          <span class="cm-tag">Falso Positivo (Falsa alarma)</span>
          <strong>{{ activeModel.metrics.confusion_matrix.fp.toLocaleString() }}</strong>
        </div>
        <div class="cm-cell cm-alert">
          <span class="cm-tag">Falso Negativo (Amenaza omitida)</span>
          <strong>{{ activeModel.metrics.confusion_matrix.fn.toLocaleString() }}</strong>
        </div>
        <div class="cm-cell cm-safe">
          <span class="cm-tag">Verdadero Positivo (Ataque bloqueado)</span>
          <strong>{{ activeModel.metrics.confusion_matrix.tp.toLocaleString() }}</strong>
        </div>
      </div>

      <div class="hyper-row">
        <span v-for="(val, key) in activeModel.hyperparameters" :key="key" class="pill pill-muted">
          {{ translateHyperparamKeyEs(String(key)) }}: {{ translateHyperparamValEs(val) }}
        </span>
      </div>
    </div>

    <div class="bento-card span-6">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Curva Precisión-Recall</h3>
          <p class="panel-subtitle">Métrica principal ante clases desbalanceadas</p>
        </div>
      </div>
      <EChartPanel :option="prCurveOption" height="290px" />
    </div>

    <div class="bento-card span-6">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Curva ROC</h3>
          <p class="panel-subtitle">Tasa de acierto frente a falsas alarmas por umbral</p>
        </div>
      </div>
      <EChartPanel :option="rocCurveOption" height="290px" />
    </div>
  </section>
</template>

<style scoped>
.model-select {
  background: var(--ch-surface-deep);
  color: var(--ch-text);
  border: 1px solid var(--ch-border);
  border-radius: 8px;
  padding: 0.35rem 0.65rem;
  font-size: 0.82rem;
}

.cm-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.7rem;
}

.cm-cell {
  border-radius: 10px;
  padding: 0.9rem 1rem;
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
  border: 1px solid var(--ch-border);
  background: var(--ch-surface-deep);
}

.cm-cell strong {
  font-size: 1.4rem;
}

.cm-tag {
  font-size: 0.74rem;
  color: var(--ch-text-muted);
}

.cm-safe {
  border-left: 3px solid var(--tone-sage);
}

.cm-warn {
  border-left: 3px solid var(--tone-sand);
}

.cm-alert {
  border-left: 3px solid var(--tone-rose);
}

.hyper-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 0.9rem;
}
</style>
