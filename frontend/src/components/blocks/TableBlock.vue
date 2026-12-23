<script setup lang="ts">
import { computed } from 'vue'
import { formatNumberDisplay, localizeDisplayText } from '@/data/fallback'
import type { TableBlockData, TableColumn } from '@/types/api'

const props = defineProps<{
  block: TableBlockData
}>()

const PURE_NUMERIC_STR = /^-?\d+(?:\.\d+)?%?$/

function isNumericValue(val: unknown): boolean {
  if (typeof val === 'number') return Number.isFinite(val)
  if (typeof val !== 'string') return false
  const trimmed = val.trim().replace(/,/g, '')
  if (!trimmed || !PURE_NUMERIC_STR.test(trimmed)) return false
  // 排除 11 位及以上的手机号/编号/身份证等纯数字标识串
  if (/^\d{11,}$/.test(trimmed)) return false
  return true
}

const numericColumnKeys = computed(() => {
  const keys = new Set<string>()
  const rows = props.block.rows || []
  if (!rows.length) return keys

  for (const col of props.block.columns || []) {
    if (col.render === 'pill') continue
    let hasValue = false
    let allNumeric = true
    for (const row of rows) {
      const cell = row[col.key]
      if (cell === null || cell === undefined || cell === '') continue
      hasValue = true
      if (!isNumericValue(cell)) {
        allNumeric = false
        break
      }
    }
    if (hasValue && allNumeric) {
      keys.add(col.key)
    }
  }
  return keys
})

function resolveColumnAlign(col: TableColumn): 'left' | 'center' | 'right' {
  if (col.align) return col.align
  if (col.render === 'pill') return 'center'
  if (numericColumnKeys.value.has(col.key)) return 'right'
  return 'left'
}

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

function formatCell(val: unknown, isNumericCol: boolean): string {
  if (val === null || val === undefined || val === '') return '--'
  if (typeof val === 'number') return formatNumberDisplay(val)
  const str = String(val).trim()
  if (isNumericCol && /^-?\d+(?:\.\d+)?$/.test(str) && !/^\d{11,}$/.test(str)) {
    return formatNumberDisplay(str)
  }
  return localizeDisplayText(str)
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
              :style="{ textAlign: resolveColumnAlign(col) }"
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
              :class="{ 'is-num': numericColumnKeys.has(col.key) }"
              :style="{ textAlign: resolveColumnAlign(col) }"
            >
              <span
                v-if="col.render === 'pill'"
                class="sq-status"
                :data-tone="resolvePillTone(row[col.key])"
              >
                {{ formatCell(row[col.key], false) }}
              </span>
              <template v-else>{{ formatCell(row[col.key], numericColumnKeys.has(col.key)) }}</template>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
