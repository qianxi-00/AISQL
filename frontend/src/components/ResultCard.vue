<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { formatNumberDisplay, localizeDisplayText, resolveKpiIcon } from '@/data/fallback'
import BarsBlock from './blocks/BarsBlock.vue'
import DonutBlock from './blocks/DonutBlock.vue'
import EChartsBlock from './blocks/EChartsBlock.vue'
import IndicatorBlock from './blocks/IndicatorBlock.vue'
import TableBlock from './blocks/TableBlock.vue'
import type { DataStatus, ResultCardPayload, SessionContext } from '@/types/api'

const props = defineProps<{
  card: ResultCardPayload
  sessionContext?: SessionContext | null
  disabled?: boolean
}>()

const emit = defineEmits<{
  (e: 'ask', prompt: string): void
}>()

const activeIndicator = ref<{
  label: string
  data_status?: DataStatus
  sample_note?: string
} | null>(null)

watch(
  () => props.card,
  () => {
    activeIndicator.value = null
  },
)

function handleIndicatorChange(payload: {
  code: string
  label: string
  data_status?: DataStatus
  sample_note?: string
}) {
  activeIndicator.value = {
    label: payload.label,
    data_status: payload.data_status ?? activeIndicator.value?.data_status,
    sample_note: payload.sample_note ?? activeIndicator.value?.sample_note,
  }
}

const displayTitle = computed(() => {
  const base = localizeDisplayText(props.card.title || '')
  const nextLabel = activeIndicator.value?.label
  if (!nextLabel) return base
  const sepIdx = base.search(/[：:]/)
  if (sepIdx >= 0) {
    return `${base.slice(0, sepIdx)}：${nextLabel}`
  }
  return `${base}：${nextLabel}`
})

const displaySummary = computed(() => {
  const base = localizeDisplayText(props.card.summary || '')
  const active = activeIndicator.value
  if (!active || !base) return base
  if (active.sample_note && base.includes('当前展示指标「')) {
    return `当前展示指标「${active.label}」，${active.sample_note}。可通过下方下拉框即时切换全部 48 项三级指标。`
  }
  return base.replace(/当前展示指标「[^」]*」/, `当前展示指标「${active.label}」`)
})

const statusMeta = computed(() => {
  const status: DataStatus | undefined = activeIndicator.value?.data_status ?? props.card.data_status
  if (status === 'live') {
    return { cls: 'is-live', icon: 'ri-database-2-line', label: '实时业务库' }
  }
  if (status === 'partial') {
    return { cls: 'is-partial', icon: 'ri-information-line', label: '部分字段实时库' }
  }
  if (status === 'pending_source') {
    return { cls: 'is-pending', icon: 'ri-time-line', label: '待接入源表说明' }
  }
  return null
})

function kpiGridStyle(columns?: number) {
  if (!columns || columns <= 0) return undefined
  return {
    gridTemplateColumns: `repeat(auto-fit, minmax(${columns >= 5 ? 124 : 150}px, 1fr))`,
  }
}

const copiedSummary = ref(false)
let copyTimer: number | null = null

async function copyConclusion() {
  const parts = [displayTitle.value.trim(), displaySummary.value.trim()].filter(Boolean)
  const text = parts.join('\n')
  if (!text) return
  try {
    await navigator.clipboard.writeText(text)
  } catch {
    const ta = document.createElement('textarea')
    ta.value = text
    ta.style.position = 'fixed'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.select()
    document.execCommand('copy')
    document.body.removeChild(ta)
  }
  copiedSummary.value = true
  if (copyTimer) window.clearTimeout(copyTimer)
  copyTimer = window.setTimeout(() => {
    copiedSummary.value = false
    copyTimer = null
  }, 1800)
}

onBeforeUnmount(() => {
  if (copyTimer) {
    window.clearTimeout(copyTimer)
    copyTimer = null
  }
})

function accordionTone(tone?: string): string {
  if (tone === 'success') return '正常'
  if (tone === 'warning') return '超时'
  if (tone === 'danger') return '缺卡'
  return tone || 'default'
}
</script>

<template>
  <div class="sq-card-head">
    <h3>{{ displayTitle }}</h3>
    <div class="sq-card-head-actions">
      <button
        type="button"
        class="sq-copy-summary-btn"
        :class="{ 'is-copied': copiedSummary }"
        title="复制标题与业务分析结论"
        @click="copyConclusion"
      >
        <i :class="copiedSummary ? 'ri-check-line' : 'ri-file-copy-line'" aria-hidden="true" />
        <span>{{ copiedSummary ? '已复制' : '复制结论' }}</span>
      </button>
      <span v-if="statusMeta" class="sq-status-badge" :class="statusMeta.cls">
        <i :class="statusMeta.icon" />
        <span>{{ statusMeta.label }}</span>
      </span>
    </div>
  </div>

  <div v-if="card.scope_note" class="sq-scope-note">
    {{ card.scope_note }}
  </div>

  <p v-if="displaySummary" class="sq-answer-text">{{ displaySummary }}</p>

  <div v-if="card.meta?.length" class="sq-meta">
    {{ card.meta.join('　｜　') }}
  </div>

  <div v-if="card.notice" class="sq-notice">
    <i class="ri-information-line" />
    <span>{{ card.notice }}</span>
  </div>

  <!-- 重名消歧快捷选择芯片 -->
  <div v-if="card.disambiguation_options?.length" class="sq-chip-section">
    <span class="sq-chip-label">检测到多个匹配对象，请选择具体对象继续查询：</span>
    <div class="sq-chip-list">
      <button
        v-for="(opt, idx) in card.disambiguation_options"
        :key="`${opt.label}-${idx}`"
        type="button"
        class="sq-pill"
        :disabled="disabled"
        @click="emit('ask', opt.prompt)"
      >
        <i class="ri-user-search-line" />
        <span>{{ opt.label }}</span>
      </button>
    </div>
  </div>

  <!-- 复合积木块渲染 -->
  <template v-for="(block, bIdx) in card.blocks || []" :key="`${block.type}-${bIdx}`">
    <!-- 1. 核心指标网格 -->
    <section v-if="block.type === 'kpi_grid'" class="sq-block">
      <h4 v-if="block.title">{{ localizeDisplayText(block.title) }}</h4>
      <div class="sq-metrics" :style="kpiGridStyle(block.columns)">
        <div
          v-for="(item, kIdx) in block.items"
          :key="`${item.label}-${kIdx}`"
          class="sq-metric"
          :class="item.tone && item.tone !== 'default' ? `tone-${item.tone}` : ''"
        >
          <div class="sq-metric-head">
            <span class="sq-metric-label">{{ localizeDisplayText(item.label) }}</span>
            <i :class="resolveKpiIcon(undefined, item.label, item.icon)" />
          </div>
          <b>{{ formatNumberDisplay(item.value) }}</b>
          <small v-if="item.unit">{{ item.unit }}</small>
        </div>
      </div>
    </section>

    <!-- 2. 环形图 -->
    <DonutBlock v-else-if="block.type === 'donut'" :block="block" />

    <!-- 3. 水平进度条 -->
    <BarsBlock v-else-if="block.type === 'bars'" :block="block" />

    <!-- 4. ECharts 动态选图 -->
    <EChartsBlock v-else-if="block.type === 'echarts'" :block="block" />

    <!-- 5. 吸顶表头滚动表 -->
    <TableBlock v-else-if="block.type === 'table'" :block="block" />

    <!-- 6. 指标分布下拉选择 -->
    <IndicatorBlock
      v-else-if="block.type === 'indicator_selector'"
      :block="block"
      :session-context="sessionContext"
      @indicator-change="handleIndicatorChange"
    />

    <!-- 7. 手风琴折叠详情卡 -->
    <section v-else-if="block.type === 'accordion'" class="sq-block">
      <h4 v-if="block.title">{{ localizeDisplayText(block.title) }}</h4>
      <div class="sq-cards">
        <details
          v-for="(item, aIdx) in block.items"
          :key="`${item.header}-${aIdx}`"
          class="sq-record"
          :open="aIdx === 0 && block.items.length <= 2"
        >
          <summary>
            <span class="sq-record-summary-left">
              <i class="ri-arrow-right-s-line sq-record-arrow" />
              <span>{{ localizeDisplayText(item.header) }}</span>
            </span>
            <span v-if="item.badge" class="sq-status" :data-tone="accordionTone(item.badge_tone)">
              {{ localizeDisplayText(item.badge) }}
            </span>
          </summary>
          <div class="sq-record-body">
            <p v-for="(field, fIdx) in item.fields" :key="`${field.label}-${fIdx}`">
              <strong>{{ localizeDisplayText(field.label, '字段') }}：</strong>{{
                field.value !== null && field.value !== undefined && field.value !== ''
                  ? localizeDisplayText(field.value)
                  : '--'
              }}
            </p>
          </div>
        </details>
      </div>
    </section>
  </template>

  <!-- 追问建议芯片 -->
  <div v-if="card.suggestions?.length" class="sq-chip-section" style="margin-top: 4px;">
    <span class="sq-chip-label">您还可以继续追问：</span>
    <div class="sq-chip-list">
      <button
        v-for="(s, sIdx) in card.suggestions"
        :key="`${s}-${sIdx}`"
        type="button"
        class="sq-pill"
        :disabled="disabled"
        @click="emit('ask', s)"
      >
        <i class="ri-sparkling-line" />
        <span>{{ s }}</span>
      </button>
    </div>
  </div>
</template>
