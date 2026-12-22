<script setup lang="ts">
import { formatNumberDisplay, localizeDisplayText } from '@/data/fallback'
import type { TableBlockData } from '@/types/api'

defineProps<{
  block: TableBlockData
}>()

function resolvePillTone(val: unknown): string {
  const text = localizeDisplayText(String(val ?? '')).trim()
  if (['正常', '合规', '达标', '已完成', '低风险', '执行中', '正常打卡'].some((k) => text.includes(k))) {
    return '正常'
  }
  if (['超时', '预警', '待处理', '中风险', '部分'].some((k) => text.includes(k))) {
    return '超时'
  }
  if (['缺卡', '越界', '高风险', '异常', '违规', '告警', '未打卡', '未达标'].some((k) => text.includes(k))) {
    return '缺卡'
  }
  return 'default'
}

function formatColumnLabel(label: string): string {
  return localizeDisplayText(label, '统计指标')
}

function formatCell(val: unknown): string {
  if (val === null || val === undefined || val === '') return '--'
  if (typeof val === 'number') return formatNumberDisplay(val)
  return localizeDisplayText(String(val))
}
</script>

<template>
  <section class="sq-block">
    <h4 v-if="block.title">{{ localizeDisplayText(block.title) }}</h4>
    <div class="sq-table-wrap">
      <table class="sq-table">
        <thead>
          <tr>
            <th
              v-for="col in block.columns"
              :key="col.key"
              :style="{ textAlign: col.align || 'left' }"
            >
              {{ formatColumnLabel(col.label) }}
            </th>
          </tr>
        </thead>
        <tbody>
          <tr v-if="!block.rows.length">
            <td :colspan="Math.max(1, block.columns.length)" style="text-align: center; color: #647491;">
              暂无明细数据
            </td>
          </tr>
          <tr v-for="(row, rIdx) in block.rows" :key="rIdx">
            <td
              v-for="col in block.columns"
              :key="col.key"
              :style="{ textAlign: col.align || 'left' }"
            >
              <span
                v-if="col.render === 'pill'"
                class="sq-status"
                :data-tone="resolvePillTone(row[col.key])"
              >
                {{ formatCell(row[col.key]) }}
              </span>
              <template v-else>{{ formatCell(row[col.key]) }}</template>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
