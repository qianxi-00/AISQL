<script setup lang="ts">
import { computed } from 'vue'
import { formatNumberDisplay, localizeDisplayText } from '@/data/fallback'
import type { BarsBlockData, DistributionItem } from '@/types/api'

const props = defineProps<{
  block: BarsBlockData
}>()

const maxVal = computed(() => {
  const values = props.block.items.map((item) => Math.max(0, Number(item.value) || 0))
  return Math.max(...values, 0)
})

function barWidth(item: DistributionItem): string {
  if (Number.isFinite(item.percent) && item.percent > 0) {
    return `${Math.min(100, Math.max(2, item.percent))}%`
  }
  if (maxVal.value <= 0) return '0%'
  const pct = ((Number(item.value) || 0) / maxVal.value) * 100
  return `${Math.min(100, Math.max(pct > 0 ? 2 : 0, pct))}%`
}

function formatPercent(percent: number | undefined): string {
  const n = Number(percent)
  if (!Number.isFinite(n)) return '0%'
  return `${Number.isInteger(n) ? n : n.toFixed(1)}%`
}
</script>

<template>
  <section class="sq-block">
    <h4 v-if="block.title">{{ localizeDisplayText(block.title) }}</h4>
    <div v-if="block.items.length" class="sq-chart">
      <div v-for="(item, idx) in block.items" :key="`${item.name}-${idx}`" class="sq-bar">
        <span class="sq-bar-label" :title="localizeDisplayText(item.name)">
          {{ localizeDisplayText(item.name) }}
        </span>
        <span class="sq-track">
          <i :style="{ width: barWidth(item) }" />
        </span>
        <span class="sq-bar-val">
          {{ formatNumberDisplay(item.value) }}{{ item.unit || block.unit || '' }} · {{ formatPercent(item.percent) }}
        </span>
      </div>
    </div>
    <div v-else class="sq-chart">
      <span class="sq-indicator-note">暂无统计分布数据</span>
    </div>
  </section>
</template>
