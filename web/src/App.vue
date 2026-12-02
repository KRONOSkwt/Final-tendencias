<script setup lang="ts">
import { Activity, Database, Eye, ShieldAlert, Sliders } from 'lucide-vue-next'
import { onMounted, ref } from 'vue'
import { fetchBiReport } from './services/api'
import type { BiReport } from './types/ids'
import AnomalyLabView from './views/AnomalyLabView.vue'
import DatasetAuditView from './views/DatasetAuditView.vue'
import ExplainabilityView from './views/ExplainabilityView.vue'
import LiveInspectorView from './views/LiveInspectorView.vue'
import OverviewView from './views/OverviewView.vue'

type TabId = 'overview' | 'audit' | 'explain' | 'anomaly' | 'inspector'

const activeTab = ref<TabId>('overview')
const report = ref<BiReport | null>(null)
const error = ref<string | null>(null)
const loading = ref(true)

const tabs: Array<{ id: TabId; label: string; icon: unknown }> = [
  { id: 'overview', label: 'Resumen Ejecutivo', icon: Activity },
  { id: 'audit', label: 'Dataset y Limpieza', icon: Database },
  { id: 'explain', label: 'SHAP y Categorías', icon: Eye },
  { id: 'anomaly', label: 'Autoencoder y Zero-Day', icon: ShieldAlert },
  { id: 'inspector', label: 'Inspector en Vivo', icon: Sliders },
]

onMounted(async () => {
  try {
    report.value = await fetchBiReport()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
})
</script>

<template>
  <div class="shell">
    <nav class="tab-bar">
      <button
        v-for="tab in tabs"
        :key="tab.id"
        class="tab-btn"
        :class="{ active: activeTab === tab.id }"
        @click="activeTab = tab.id"
      >
        <component :is="tab.icon" :size="15" />
        <span>{{ tab.label }}</span>
      </button>
    </nav>

    <main class="content">
      <div v-if="loading" class="state-box">Cargando métricas desde la API...</div>
      <div v-else-if="error" class="state-box error">
        No se pudo cargar el reporte BI: {{ error }}. Verifica que FastAPI esté activo en el puerto 8000.
      </div>
      <template v-else-if="report">
        <OverviewView v-if="activeTab === 'overview'" :report="report" />
        <DatasetAuditView v-else-if="activeTab === 'audit'" :report="report" />
        <ExplainabilityView v-else-if="activeTab === 'explain'" :report="report" />
        <AnomalyLabView v-else-if="activeTab === 'anomaly'" :report="report" />
        <LiveInspectorView v-else-if="activeTab === 'inspector'" :report="report" />
      </template>
    </main>
  </div>
</template>

<style scoped>
.shell {
  min-height: 100vh;
  max-width: 1380px;
  margin: 0 auto;
  padding: 1.25rem 1.5rem 2.5rem;
}

.tab-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  border-bottom: 1px solid var(--ch-border);
  padding-bottom: 0.9rem;
  margin-bottom: 1.15rem;
}

.tab-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  background: var(--ch-surface);
  color: var(--ch-text-muted);
  border: 1px solid var(--ch-border);
  border-radius: 10px;
  padding: 0.5rem 0.95rem;
  font-size: 0.84rem;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}

.tab-btn:hover {
  color: var(--ch-text);
  border-color: #556070;
}

.tab-btn.active {
  background: rgba(118, 171, 174, 0.16);
  color: var(--ch-accent);
  border-color: var(--ch-accent);
}

.state-box {
  background: var(--ch-surface);
  border: 1px solid var(--ch-border);
  border-radius: 14px;
  padding: 2rem;
  text-align: center;
  color: var(--ch-text-muted);
}

.state-box.error {
  color: var(--tone-rose);
  border-color: rgba(201, 122, 126, 0.45);
}
</style>
