<script setup lang="ts">
import type { EChartsCoreOption } from 'echarts'
import { computed, onMounted, ref } from 'vue'
import EChartPanel from '../components/EChartPanel.vue'
import { DEMO_PRESETS, type DemoPreset } from '../data/demoPresets'
import { fetchSamples, predictFlow } from '../services/api'
import type { BiReport, PredictResponse, SampleFlow } from '../types/ids'
import { translateVerdictEs } from '../utils/i18nEs'

const props = defineProps<{ report: BiReport }>()

const samples = ref<SampleFlow[]>([])
const selectedSampleId = ref<string>('')
const activePresetNote = ref<string>('')
const editableFeatures = ref<Record<string, string | number>>({})
const supThreshold = ref<number>(props.report.models.lightgbm.metrics.threshold)
const aeThreshold = ref<number>(props.report.models.autoencoder.metrics.threshold)
const prediction = ref<PredictResponse | null>(null)
const loading = ref(false)
const errorMessage = ref<string | null>(null)

const keyEditableFields: Array<{ key: string; label: string; type: 'number' | 'text' }> = [
  { key: 'proto', label: 'Protocolo (proto)', type: 'text' },
  { key: 'service', label: 'Servicio (service)', type: 'text' },
  { key: 'state', label: 'Estado (state)', type: 'text' },
  { key: 'sttl', label: 'TTL Origen (sttl)', type: 'number' },
  { key: 'dttl', label: 'TTL Destino (dttl)', type: 'number' },
  { key: 'dur', label: 'Duración (dur)', type: 'number' },
  { key: 'sbytes', label: 'Bytes Origen (sbytes)', type: 'number' },
  { key: 'dbytes', label: 'Bytes Destino (dbytes)', type: 'number' },
  { key: 'rate', label: 'Tasa Paquetes (rate)', type: 'number' },
  { key: 'ct_state_ttl', label: 'Conteo Estado-TTL (ct_state_ttl)', type: 'number' },
]

const selectedSample = computed(
  () =>
    samples.value.find((s) => s.sample_id === selectedSampleId.value) ??
    DEMO_PRESETS.find((p) => p.flow.sample_id === selectedSampleId.value)?.flow,
)

const shapBarOption = computed<EChartsCoreOption>(() => {
  const drivers = [...(prediction.value?.top_shap_drivers ?? [])].reverse()
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    grid: { left: 120, right: 20, top: 14, bottom: 28 },
    xAxis: {
      type: 'value',
      name: 'Impacto SHAP',
      splitLine: { lineStyle: { color: '#3E4551' } },
    },
    yAxis: { type: 'category', data: drivers.map((d) => `${d.feature}=${d.value}`) },
    series: [
      {
        type: 'bar',
        data: drivers.map((d) => d.shap_value),
        itemStyle: {
          color: (p: { dataIndex: number }) =>
            (drivers[p.dataIndex]?.shap_value ?? 0) >= 0 ? '#C97A7E' : '#7FB08E',
        },
      },
    ],
  }
})

async function runInference() {
  if (!Object.keys(editableFeatures.value).length) return
  loading.value = true
  errorMessage.value = null
  try {
    prediction.value = await predictFlow({
      features: editableFeatures.value,
      supervised_threshold: supThreshold.value,
      autoencoder_threshold: aeThreshold.value,
    })
  } catch (err) {
    errorMessage.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
}

function selectSample(sampleId: string) {
  selectedSampleId.value = sampleId
  activePresetNote.value = ''
  const match = samples.value.find((s) => s.sample_id === sampleId)
  if (match) {
    editableFeatures.value = { ...match.features }
    void runInference()
  }
}

function loadDemoPreset(preset: DemoPreset) {
  selectedSampleId.value = preset.flow.sample_id
  activePresetNote.value = preset.summary
  editableFeatures.value = { ...preset.flow.features }
  void runInference()
}

onMounted(async () => {
  try {
    samples.value = await fetchSamples()
    const firstAttack = samples.value.find((s) => s.true_label === 1) ?? samples.value[0]
    if (firstAttack) {
      selectSample(firstAttack.sample_id)
    }
  } catch (err) {
    errorMessage.value = err instanceof Error ? err.message : String(err)
  }
})
</script>

<template>
  <section class="bento-grid">
    <div class="bento-card span-5">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Selector de Flujo y Simulador</h3>
          <p class="panel-subtitle">Elige un flujo real no visto y ajusta parámetros o umbrales</p>
        </div>
      </div>

      <div class="demo-box">
        <span class="control-label">Demostración rápida (datos pregrabados):</span>
        <div class="demo-buttons">
          <button
            v-for="preset in DEMO_PRESETS"
            :key="preset.id"
            type="button"
            class="demo-btn"
            :class="{ active: selectedSampleId === preset.flow.sample_id && activePresetNote }"
            @click="loadDemoPreset(preset)"
          >
            {{ preset.buttonLabel }}
          </button>
        </div>
        <p v-if="activePresetNote" class="demo-note">{{ activePresetNote }}</p>
      </div>

      <div class="control-group">
        <label class="control-label">Flujo de Evaluación Real</label>
        <select
          :value="selectedSampleId"
          class="full-select"
          @change="selectSample(($event.target as HTMLSelectElement).value)"
        >
          <option v-for="s in samples" :key="s.sample_id" :value="s.sample_id">
            [{{ s.true_category }}] {{ s.sample_id }} — {{ s.features.proto }}/{{ s.features.service }}
            (sttl={{ s.features.sttl }}, sbytes={{ s.features.sbytes }})
          </option>
        </select>
      </div>

      <div class="sliders-row">
        <div class="control-group">
          <label class="control-label">
            Umbral Supervisado: <strong>{{ supThreshold.toFixed(2) }}</strong>
          </label>
          <input v-model.number="supThreshold" type="range" min="0.1" max="0.9" step="0.02" />
        </div>
        <div class="control-group">
          <label class="control-label">
            Umbral MSE Autoencoder: <strong>{{ aeThreshold.toFixed(4) }}</strong>
          </label>
          <input v-model.number="aeThreshold" type="range" min="0.005" max="0.5" step="0.005" />
        </div>
      </div>

      <div class="fields-grid">
        <div v-for="field in keyEditableFields" :key="field.key" class="field-item">
          <label>{{ field.label }}</label>
          <input
            v-if="field.type === 'number'"
            v-model.number="editableFeatures[field.key]"
            type="number"
            step="any"
          />
          <input v-else v-model="editableFeatures[field.key]" type="text" />
        </div>
      </div>

      <div class="action-bar">
        <span v-if="selectedSample" class="pill pill-muted">
          Etiqueta real: {{ selectedSample.true_category }}
        </span>
        <button class="run-btn" :disabled="loading" @click="runInference">
          {{ loading ? 'Evaluando...' : 'Analizar Flujo' }}
        </button>
      </div>
      <p v-if="errorMessage" class="error-text">{{ errorMessage }}</p>
    </div>

    <div class="bento-card span-7">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">Inferencia Híbrida y Explicación SHAP Local</h3>
          <p class="panel-subtitle">Evaluación simultánea de ambos motores</p>
        </div>
      </div>

      <div v-if="prediction" class="verdict-stack">
        <div
          class="verdict-banner"
          :class="prediction.hybrid_is_attack ? 'verdict-danger' : 'verdict-safe'"
        >
          <div class="verdict-label">Veredicto Híbrido</div>
          <div class="verdict-title">{{ translateVerdictEs(prediction.hybrid_verdict) }}</div>
        </div>

        <div class="sub-bento">
          <div class="mini-card">
            <div class="mini-label">Probabilidad Supervisada</div>
            <div class="mini-val">
              {{ (prediction.lightgbm_probability * 100).toFixed(1) }}%
              <span class="mini-sub">(XGB: {{ (prediction.xgboost_probability * 100).toFixed(1) }}%)</span>
            </div>
            <div class="mini-sub">
              Clase estimada: <strong>{{ prediction.predicted_category }}</strong>
            </div>
          </div>

          <div class="mini-card">
            <div class="mini-label">Error MSE del Autoencoder</div>
            <div class="mini-val">
              {{ prediction.autoencoder_mse.toFixed(4) }}
              <span class="pill" :class="prediction.autoencoder_is_anomaly ? 'pill-alert' : 'pill-safe'">
                {{ prediction.autoencoder_is_anomaly ? 'Anomalía' : 'Normal' }}
              </span>
            </div>
            <div class="mini-sub">Umbral: {{ prediction.autoencoder_threshold.toFixed(4) }}</div>
          </div>
        </div>

        <div>
          <h4 class="sub-heading">Principales variables SHAP locales (+ aumenta riesgo de ataque)</h4>
          <EChartPanel :option="shapBarOption" height="245px" />
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.demo-box {
  background: var(--ch-surface-deep);
  border: 1px solid var(--ch-border);
  border-radius: 10px;
  padding: 0.75rem 0.85rem;
  margin-bottom: 0.9rem;
}

.demo-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 0.45rem;
}

.demo-btn {
  background: var(--ch-surface);
  color: var(--ch-text);
  border: 1px solid var(--ch-border);
  border-radius: 8px;
  padding: 0.38rem 0.72rem;
  font-size: 0.79rem;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}

.demo-btn:hover {
  border-color: var(--ch-accent);
}

.demo-btn.active {
  background: rgba(118, 171, 174, 0.18);
  border-color: var(--ch-accent);
  color: var(--ch-accent);
}

.demo-note {
  margin: 0.45rem 0 0;
  font-size: 0.76rem;
  color: var(--ch-text-muted);
}

.control-group {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
  margin-bottom: 0.85rem;
}

.control-label {
  font-size: 0.8rem;
  color: var(--ch-text-muted);
}

.control-group input[type='range'] {
  accent-color: var(--ch-accent);
}

.full-select,
.field-item input {
  width: 100%;
  background: var(--ch-surface-deep);
  color: var(--ch-text);
  border: 1px solid var(--ch-border);
  border-radius: 8px;
  padding: 0.45rem 0.6rem;
  font-size: 0.84rem;
}

.sliders-row {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.85rem;
}

.fields-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.65rem;
}

.field-item label {
  display: block;
  font-size: 0.75rem;
  color: var(--ch-text-muted);
  margin-bottom: 0.2rem;
}

.action-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 1rem;
  gap: 0.75rem;
}

.run-btn {
  background: var(--ch-accent);
  color: #222831;
  font-weight: 700;
  border: none;
  border-radius: 8px;
  padding: 0.55rem 1.1rem;
  cursor: pointer;
}

.run-btn:disabled {
  opacity: 0.6;
  cursor: wait;
}

.verdict-stack {
  display: flex;
  flex-direction: column;
  gap: 0.9rem;
}

.verdict-banner {
  border-radius: 10px;
  padding: 0.9rem 1rem;
  background: var(--ch-surface-deep);
  border: 1px solid var(--ch-border);
}

.verdict-danger {
  border-left: 4px solid var(--tone-rose);
}

.verdict-safe {
  border-left: 4px solid var(--tone-sage);
}

.verdict-label {
  font-size: 0.73rem;
  text-transform: uppercase;
  color: var(--ch-text-muted);
}

.verdict-title {
  font-size: 1.12rem;
  font-weight: 700;
  margin-top: 0.2rem;
}

.sub-bento {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.75rem;
}

@media (max-width: 720px) {
  .sub-bento,
  .sliders-row,
  .fields-grid {
    grid-template-columns: 1fr;
  }
}

.mini-card {
  background: var(--ch-surface-deep);
  border: 1px solid var(--ch-border);
  border-radius: 10px;
  padding: 0.8rem 0.95rem;
}

.mini-label {
  font-size: 0.75rem;
  color: var(--ch-text-muted);
}

.mini-val {
  font-size: 1.25rem;
  font-weight: 700;
  margin: 0.25rem 0;
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.mini-sub {
  font-size: 0.78rem;
  color: var(--ch-text-muted);
}

.sub-heading {
  margin: 0 0 0.4rem;
  font-size: 0.84rem;
  color: var(--ch-text-muted);
}

.error-text {
  color: var(--tone-rose);
  font-size: 0.82rem;
}
</style>
