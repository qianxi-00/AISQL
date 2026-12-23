<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts'
import { SQ_PALETTE, localizeDisplayText } from '@/data/fallback'
import type { EChartsBlockData, EChartsChartType, EChartsSeriesPoint } from '@/types/api'

const props = defineProps<{
  block: EChartsBlockData
}>()

const containerRef = ref<HTMLDivElement | null>(null)
let chartInstance: echarts.ECharts | null = null
let resizeObserver: ResizeObserver | null = null

const activeChartType = ref<EChartsChartType>(props.block.chart_type || 'bar')

watch(
  () => props.block.chart_type,
  (next) => {
    activeChartType.value = next || 'bar'
  },
)

const localizedTitle = computed(() => localizeDisplayText(props.block.title))
const isMultiSeries = computed(() => (props.block.series?.length || 0) > 1)

const switcherOptions = computed<Array<{ key: EChartsChartType; label: string; icon: string }>>(() => {
  const barKey: EChartsChartType = isMultiSeries.value ? 'grouped_bar' : 'bar'
  const options: Array<{ key: EChartsChartType; label: string; icon: string }> = [
    { key: barKey, label: '柱状图', icon: 'ri-bar-chart-2-line' },
    { key: 'horizontal_bar', label: '横条图', icon: 'ri-bar-chart-horizontal-line' },
    { key: 'line', label: '折线图', icon: 'ri-line-chart-line' },
  ]
  if (!isMultiSeries.value) {
    options.push({ key: 'pie', label: '饼图', icon: 'ri-pie-chart-2-line' })
  }
  return options
})

function isOptionActive(optKey: EChartsChartType): boolean {
  const cur = activeChartType.value
  if (optKey === 'bar' || optKey === 'grouped_bar') {
    return cur === 'bar' || cur === 'grouped_bar'
  }
  if (optKey === 'pie') {
    return cur === 'pie' || cur === 'donut'
  }
  return cur === optKey
}

function selectChartType(nextType: EChartsChartType) {
  if (activeChartType.value === nextType) return
  activeChartType.value = nextType
}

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

function formatNumericLabel(value: unknown, unit: string): string {
  const num = Number(value)
  const text = Number.isFinite(num) ? num.toLocaleString('zh-CN') : String(value ?? '--')
  return unit ? `${text}${unit}` : text
}

const canvasHeightPx = computed(() => {
  const count = props.block.series?.[0]?.data?.length || 0
  if (activeChartType.value === 'horizontal_bar') {
    const perRow = isMultiSeries.value ? 40 : 32
    return Math.min(460, Math.max(268, count * perRow + 64))
  }
  return 268
})

function buildOption(block: EChartsBlockData, chartType: EChartsChartType): echarts.EChartsOption {
  const palette = [...SQ_PALETTE]
  const unit = block.unit || ''
  const firstSeries = block.series[0]
  const firstPoints = firstSeries ? normalizePoints(firstSeries.data) : []

  // 1. 饼图 / 环形占比图
  if ((chartType === 'pie' || chartType === 'donut') && !isMultiSeries.value) {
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
          radius: ['44%', '70%'],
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
  const normalizedSeries = block.series.map((s) => ({
    name: resolveSeriesName(s.name, '数量'),
    values: normalizePoints(s.data).map((p) => p.value),
  }))
  const showLegend = normalizedSeries.length >= 1
  const axisTooltip: echarts.TooltipComponentOption = {
    trigger: 'axis',
    axisPointer: { type: chartType === 'line' ? 'line' : 'shadow' },
    valueFormatter: (value) => formatNumericLabel(value, unit),
  }

  // 2. 水平条形图（长中文名称友好展示，不倾斜截断）
  if (chartType === 'horizontal_bar') {
    const showRightLabel = normalizedSeries.length === 1 || categories.length <= 8
    return {
      color: palette,
      tooltip: axisTooltip,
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
        top: showLegend ? 34 : 14,
        left: 12,
        right: showRightLabel ? 54 : 20,
        bottom: 16,
        containLabel: true,
      },
      xAxis: {
        type: 'value',
        name: unit || undefined,
        nameTextStyle: { color: '#5d7090', fontSize: 11 },
        splitLine: { lineStyle: { color: '#e6eefb', type: 'dashed' } },
        axisLabel: { color: '#5d7090', fontSize: 11 },
      },
      yAxis: {
        type: 'category',
        inverse: true,
        data: categories,
        axisLine: { lineStyle: { color: '#d8e3f6' } },
        axisTick: { show: false },
        axisLabel: {
          color: '#344b69',
          fontSize: 12,
          interval: 0,
          width: 170,
          overflow: 'truncate',
          ellipsis: '…',
        },
      },
      series: normalizedSeries.map((s) => ({
        name: s.name,
        type: 'bar',
        barMaxWidth: normalizedSeries.length > 1 ? 14 : 20,
        itemStyle: { borderRadius: [0, 5, 5, 0] },
        label: showRightLabel
          ? {
              show: true,
              position: 'right',
              color: '#344b69',
              fontSize: 11,
              formatter: (params) => formatNumericLabel(params.value, unit),
            }
          : undefined,
        data: s.values,
      })),
    }
  }

  // 3. 折线图 / 柱状图 / 多系列分组柱图
  const isLine = chartType === 'line'
  const manyLabels = categories.length > 7
  const showPointLabels = categories.length <= 12 && normalizedSeries.length <= 2

  return {
    color: palette,
    tooltip: axisTooltip,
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
      top: showLegend ? 38 : 22,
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
          symbol: 'circle',
          symbolSize: 6,
          lineStyle: { width: 2.5 },
          areaStyle: { opacity: 0.12 },
          label: showPointLabels
            ? {
                show: true,
                position: 'top',
                color: '#344b69',
                fontSize: 11,
                formatter: (params) => formatNumericLabel(params.value, ''),
              }
            : undefined,
          data: s.values,
        }
      }
      return {
        name: s.name,
        type: 'bar',
        barMaxWidth: normalizedSeries.length > 1 ? 22 : 32,
        itemStyle: { borderRadius: [5, 5, 0, 0] },
        label:
          categories.length <= 10 && normalizedSeries.length === 1
            ? {
                show: true,
                position: 'top',
                color: '#344b69',
                fontSize: 11,
                formatter: (params) => formatNumericLabel(params.value, ''),
              }
            : undefined,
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
  chartInstance.setOption(buildOption(props.block, activeChartType.value), true)
  chartInstance.resize()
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
  [() => props.block, activeChartType],
  async () => {
    await nextTick()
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
    <div class="sq-block-head">
      <h4 v-if="localizedTitle">{{ localizedTitle }}</h4>
      <div class="sq-chart-switcher" role="group" aria-label="切换图表类型">
        <button
          v-for="opt in switcherOptions"
          :key="opt.key"
          type="button"
          class="sq-chart-switch-btn"
          :class="{ 'is-active': isOptionActive(opt.key) }"
          :aria-pressed="isOptionActive(opt.key)"
          @click="selectChartType(opt.key)"
        >
          <i :class="opt.icon" aria-hidden="true" />
          <span>{{ opt.label }}</span>
        </button>
      </div>
    </div>
    <div class="sq-echarts-box">
      <div
        ref="containerRef"
        class="sq-echarts-canvas"
        :style="{ height: `${canvasHeightPx}px` }"
      />
    </div>
  </section>
</template>
