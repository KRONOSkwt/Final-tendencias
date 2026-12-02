<script setup lang="ts">
import * as echarts from 'echarts'
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'

const props = withDefaults(
  defineProps<{
    option: echarts.EChartsCoreOption
    height?: string
  }>(),
  {
    height: '300px',
  },
)

const containerRef = ref<HTMLDivElement | null>(null)
let chart: echarts.ECharts | null = null
let resizeObserver: ResizeObserver | null = null

const baseThemeDefaults = {
  backgroundColor: 'transparent',
  textStyle: { color: '#B5BCC4' },
}

onMounted(() => {
  if (!containerRef.value) return
  chart = echarts.init(containerRef.value, 'dark')
  chart.setOption({
    ...baseThemeDefaults,
    ...props.option,
  })
  resizeObserver = new ResizeObserver(() => {
    chart?.resize()
  })
  resizeObserver.observe(containerRef.value)
})

watch(
  () => props.option,
  (nextOption) => {
    chart?.setOption(
      {
        ...baseThemeDefaults,
        ...nextOption,
      },
      { notMerge: true },
    )
  },
  { deep: true },
)

onBeforeUnmount(() => {
  resizeObserver?.disconnect()
  chart?.dispose()
  chart = null
})
</script>

<template>
  <div ref="containerRef" :style="{ width: '100%', height: props.height }" />
</template>
