<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { TraceStep } from '@/types/api'

const props = defineProps<{
  traces: TraceStep[]
  isLive?: boolean
}>()

const expanded = ref(Boolean(props.isLive))
const copiedKey = ref<string | null>(null)

watch(
  () => props.isLive,
  (live) => {
    expanded.value = Boolean(live)
  },
)

function onDetailsToggle(e: Event) {
  const el = e.target as HTMLDetailsElement | null
  if (el) expanded.value = el.open
}

const totalDurationMs = computed(() =>
  props.traces.reduce((acc, s) => acc + (typeof s.duration_ms === 'number' ? s.duration_ms : 0), 0),
)

const hasRepaired = computed(() => props.traces.some((s) => s.status === 'repaired'))
const hasError = computed(() => props.traces.some((s) => s.status === 'error'))
const hasRunning = computed(() => props.traces.some((s) => s.status === 'running'))

const summaryBadgeText = computed(() => {
  if (hasRunning.value || props.isLive) return '执行中'
  if (hasError.value) return '存在异常'
  if (hasRepaired.value) return '已自动修复'
  return '已完成'
})

const summaryBadgeTone = computed(() => {
  if (hasError.value) return 'danger'
  if (hasRepaired.value) return 'warning'
  if (hasRunning.value || props.isLive) return 'default'
  return '正常'
})

function stepIcon(status: TraceStep['status']): string {
  switch (status) {
    case 'done':
      return 'ri-check-line'
    case 'repaired':
      return 'ri-tools-line'
    case 'error':
      return 'ri-close-line'
    case 'skipped':
      return 'ri-skip-forward-mini-line'
    default:
      return 'ri-loader-4-line'
  }
}

async function copySql(sql: string, key: string) {
  try {
    await navigator.clipboard.writeText(sql)
    copiedKey.value = key
    window.setTimeout(() => {
      if (copiedKey.value === key) copiedKey.value = null
    }, 1800)
  } catch {
    // 兼容非 HTTPS 环境的剪贴板回退
    const ta = document.createElement('textarea')
    ta.value = sql
    ta.style.position = 'fixed'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.select()
    document.execCommand('copy')
    document.body.removeChild(ta)
    copiedKey.value = key
    window.setTimeout(() => {
      if (copiedKey.value === key) copiedKey.value = null
    }, 1800)
  }
}

function normalizeCheck(
  chk: string | { name?: string; passed?: boolean; message?: string },
): { text: string; passed: boolean } {
  if (typeof chk === 'string') {
    return { text: chk, passed: !chk.includes('失败') && !chk.includes('拦截') }
  }
  const text = chk.message || chk.name || '安全校验'
  return { text, passed: chk.passed !== false }
}
</script>

<template>
  <details v-if="traces.length" class="sq-trace-panel" :open="expanded" @toggle="onDetailsToggle">
    <summary>
      <span class="sq-trace-head-left">
        <i class="ri-route-line" />
        <span>问数执行过程</span>
        <span class="sq-status" :data-tone="summaryBadgeTone">{{ summaryBadgeText }}</span>
      </span>
      <span class="sq-trace-head-right">
        <span>{{ traces.length }} 个步骤</span>
        <span v-if="totalDurationMs > 0">· {{ totalDurationMs }} ms</span>
        <i class="ri-arrow-down-s-line sq-trace-chevron" />
      </span>
    </summary>

    <div class="sq-trace-body">
      <div v-for="(item, idx) in traces" :key="`${item.step}-${idx}`" class="sq-trace-step">
        <span class="sq-trace-dot" :class="`is-${item.status}`" :title="item.status">
          <i :class="stepIcon(item.status)" />
        </span>

        <div class="sq-trace-step-main">
          <div class="sq-trace-step-head">
            <strong>{{ item.title || item.step }}</strong>
            <span v-if="typeof item.duration_ms === 'number'" class="sq-trace-ms">
              {{ item.duration_ms }} ms
            </span>
          </div>

          <template v-if="item.detail">
            <div v-if="item.detail.rewritten_question" class="sq-trace-kv">
              改写问题：{{ item.detail.rewritten_question }}
            </div>

            <div v-if="item.detail.route" class="sq-trace-kv">
              意图路由：<strong>{{ item.detail.route }}</strong>
            </div>

            <div v-if="item.detail.reasoning" class="sq-trace-kv">
              分析说明：{{ item.detail.reasoning }}
            </div>

            <div v-if="item.detail.tables?.length" class="sq-trace-tags">
              <span v-for="tbl in item.detail.tables" :key="tbl" class="sq-trace-tag">{{ tbl }}</span>
            </div>

            <div v-if="item.detail.terms?.length" class="sq-trace-tags">
              <span v-for="term in item.detail.terms" :key="term" class="sq-trace-tag is-term">
                {{ term }}
              </span>
            </div>

            <div v-if="item.detail.sql" class="sq-sql-box">
              <div class="sq-sql-head">
                <span>生成 SQL（只读）</span>
                <button
                  type="button"
                  class="sq-sql-copy"
                  @click.stop="copySql(item.detail.sql!, `${idx}-${item.step}`)"
                >
                  <i :class="copiedKey === `${idx}-${item.step}` ? 'ri-check-line' : 'ri-file-copy-line'" />
                  <span>{{ copiedKey === `${idx}-${item.step}` ? '已复制' : '复制 SQL' }}</span>
                </button>
              </div>
              <pre class="sq-sql-code">{{ item.detail.sql }}</pre>
            </div>

            <div v-if="item.detail.guard_checks?.length" class="sq-trace-checks">
              <span
                v-for="(chk, cIdx) in item.detail.guard_checks"
                :key="cIdx"
                class="sq-trace-check"
                :class="{ 'is-fail': !normalizeCheck(chk).passed }"
              >
                {{ normalizeCheck(chk).passed ? '✓' : '✕' }} {{ normalizeCheck(chk).text }}
              </span>
            </div>

            <div v-if="typeof item.detail.row_count === 'number'" class="sq-trace-kv">
              返回行数：<strong>{{ item.detail.row_count }}</strong> 行
            </div>

            <div v-if="item.detail.error" class="sq-trace-kv" style="color: #a82538;">
              异常信息：{{ item.detail.error }}
            </div>
          </template>
        </div>
      </div>
    </div>
  </details>
</template>
