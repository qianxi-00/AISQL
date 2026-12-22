<script setup lang="ts">
import { computed, ref } from 'vue'
import { SQ_PALETTE, formatNumberDisplay, localizeDisplayText } from '@/data/fallback'
import type { DonutBlockData } from '@/types/api'

const props = defineProps<{
  block: DonutBlockData
}>()

const hoveredIndex = ref<number | null>(null)

const totalValue = computed(() =>
  props.block.items.reduce((sum, item) => sum + (Number(item.value) || 0), 0),
)

const donutStyle = computed(() => {
  const items = props.block.items
  if (!items.length || totalValue.value <= 0) {
    return { background: '#e2e9f6' }
  }
  let acc = 0
  const stops: string[] = []
  items.forEach((item, index) => {
    const val = Math.max(0, Number(item.value) || 0)
    const start = (acc / totalValue.value) * 360
    acc += val
    const end = (acc / totalValue.value) * 360
    const color = SQ_PALETTE[index % SQ_PALETTE.length]
    stops.push(`${color} ${start.toFixed(2)}deg ${end.toFixed(2)}deg`)
  })
  return {
    background: `conic-gradient(${stops.join(', ')})`,
  }
})

const activeItem = computed(() => {
  if (hoveredIndex.value === null) return null
  return props.block.items[hoveredIndex.value] ?? null
})

const centerDisplayValue = computed(() => {
  if (activeItem.value) {
    return `${formatNumberDisplay(activeItem.value.value)}${activeItem.value.unit || props.block.unit || ''}`
  }
  return formatNumberDisplay(props.block.center_value)
})

const centerDisplayLabel = computed(() => {
  if (activeItem.value) {
    return `${localizeDisplayText(activeItem.value.name)} (${formatPercent(activeItem.value.percent)})`
  }
  return localizeDisplayText(props.block.center_label) || '总计'
})

function formatPercent(percent: number | undefined): string {
  const n = Number(percent)
  if (!Number.isFinite(n)) return '0%'
  return `${Number.isInteger(n) ? n : n.toFixed(1)}%`
}
</script>

<template>
  <section class="sq-block">
    <h4 v-if="block.title">{{ localizeDisplayText(block.title) }}</h4>
    <div class="sq-donut-block">
      <div class="sq-donut-wrap">
        <div class="sq-donut" :style="donutStyle" role="img" :aria-label="localizeDisplayText(block.title) || '占比环形图'">
          <div class="sq-donut-hole">
            <b>{{ centerDisplayValue }}</b>
            <small :title="centerDisplayLabel">{{ centerDisplayLabel }}</small>
          </div>
        </div>
      </div>

      <ul class="sq-legend">
        <li
          v-for="(item, idx) in block.items"
          :key="`${item.name}-${idx}`"
          :class="{ 'is-hovered': hoveredIndex === idx }"
          @mouseenter="hoveredIndex = idx"
          @mouseleave="hoveredIndex = null"
        >
          <span
            class="sq-legend-dot"
            :style="{ backgroundColor: SQ_PALETTE[idx % SQ_PALETTE.length] }"
          />
          <span class="sq-legend-name" :title="localizeDisplayText(item.name)">
            {{ localizeDisplayText(item.name) }}
          </span>
          <span class="sq-legend-val">
            {{ formatNumberDisplay(item.value) }}{{ item.unit || block.unit || '' }}（{{ formatPercent(item.percent) }}）
          </span>
        </li>
      </ul>
    </div>
  </section>
</template>
