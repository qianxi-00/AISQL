<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts'
import { SQ_PALETTE, localizeDisplayText } from '@/data/fallback'
import type { EChartsBlockData, EChartsSeriesPoint } from '@/types/api'

const props = defineProps<{
  block: EChartsBlockData
}>()

const containerRef = ref<HTMLDivElement | null>(null)
let chartInstance: echarts.ECharts | null = null
let resizeObserver: ResizeObserver | null = null

const localizedTitle = computed(() => localizeDisplayText(props.block.title))

function normalizePoints(data: Array<EChartsSeriesPoint | number>): EChartsSeriesPoint[] {
  return data.map((item, idx) => {
    if (typeof item === 'number') {
      return { name: `第 ${idx + 1} 项`, value: item }
    }
    const rawName = item.name ?? `第 ${idx + 1} 项`
    return {
      name: localizeDisplayText(rawName, `分类 ${idx + 1}`),
      value: Number(item.value) || 0,
    }
  })
}

function resolveSeriesName(rawName: string | undefined, fallback: string): string {
  const localized = localizeDisplayText(rawName, fallback)
  return localized || fallback
}

function buildOption(block: EChartsBlockData): echarts.EChartsOption {
  const palette = [...SQ_PALETTE]
  const unit = block.unit || ''
  const firstSeries = block.series[0]
  const firstPoints = firstSeries ? normalizePoints(firstSeries.data) : []

  if (block.chart_type === 'pie') {
    const pieSeriesName = resolveSeriesName(firstSeries?.name || block.title, '分布')
    return {
      color: palette,
      tooltip: {
        trigger: 'item',
        formatter: `{b}：{c}${unit}（{d}%）`,
      },
      legend: {
        type: 'scroll',
        orient: 'vertical',
        right: 8,
        top: 'middle',
        textStyle: { color: '#344b69', fontSize: 12 },
      },
      series: [
        {
          name: pieSeriesName,
          type: 'pie',
          radius: ['42%', '70%'],
          center: ['36%', '50%'],
          itemStyle: { borderColor: '#ffffff', borderWidth: 2, borderRadius: 4 },
          label: { show: false },
          emphasis: {
            label: { show: true, fontSize: 13, fontWeight: 700, color: '#182844' },
          },
          data: firstPoints,
        },
      ],
    }
  }

  const categories = firstPoints.map((p) => p.name)
  const isLine = block.chart_type === 'line'
  const manyLabels = categories.length > 7
  const normalizedSeries = block.series.map((s) => ({
    name: resolveSeriesName(s.name, '数量'),
    values: normalizePoints(s.data).map((p) => p.value),
  }))
  const showLegend = normalizedSeries.length >= 1

  return {
    color: palette,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: isLine ? 'line' : 'shadow' },
      valueFormatter: (value) => {
        const num = Number(value)
        const text = Number.isFinite(num) ? num.toLocaleString('zh-CN') : String(value ?? '--')
        return unit ? `${text} ${unit}` : text
      },
    },
    legend: showLegend
      ? {
          type: 'scroll',
          top: 0,
          right: 8,
          data: normalizedSeries.map((s) => s.name),
          textStyle: { color: '#344b69', fontSize: 12 },
        }
      : undefined,
    grid: {
      top: showLegend ? 36 : 18,
      left: 12,
      right: 16,
      bottom: manyLabels ? 38 : 16,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      data: categories,
      axisLine: { lineStyle: { color: '#d8e3f6' } },
      axisTick: { show: false },
      axisLabel: {
        color: '#506582',
        fontSize: 11,
        rotate: manyLabels ? 24 : 0,
        interval: 0,
        formatter: (val: string) => (val.length > 9 ? `${val.slice(0, 8)}…` : val),
      },
    },
    yAxis: {
      type: 'value',
      name: unit || undefined,
      nameTextStyle: { color: '#5d7090', fontSize: 11 },
      splitLine: { lineStyle: { color: '#e6eefb', type: 'dashed' } },
      axisLabel: { color: '#5d7090', fontSize: 11 },
    },
    series: normalizedSeries.map((s) => {
      if (isLine) {
        return {
          name: s.name,
          type: 'line',
          smooth: true,
          symbolSize: 6,
          lineStyle: { width: 2.5 },
          areaStyle: { opacity: 0.12 },
          data: s.values,
        }
      }
      return {
        name: s.name,
        type: 'bar',
        barMaxWidth: 32,
        itemStyle: { borderRadius: [5, 5, 0, 0] },
        data: s.values,
      }
    }),
  }
}

function renderChart() {
  if (!containerRef.value) return
  if (!chartInstance) {
    chartInstance = echarts.init(containerRef.value)
  }
  chartInstance.setOption(buildOption(props.block), true)
}

onMounted(() => {
  renderChart()
  if (containerRef.value && typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(() => {
      chartInstance?.resize()
    })
    resizeObserver.observe(containerRef.value)
  }
})

watch(
  () => props.block,
  () => {
    renderChart()
  },
  { deep: true },
)

onBeforeUnmount(() => {
  resizeObserver?.disconnect()
  resizeObserver = null
  chartInstance?.dispose()
  chartInstance = null
})
</script>

<template>
  <section class="sq-block">
    <h4 v-if="localizedTitle">{{ localizedTitle }}</h4>
    <div class="sq-echarts-box">
      <div ref="containerRef" class="sq-echarts-canvas" />
    </div>
  </section>
</template>
