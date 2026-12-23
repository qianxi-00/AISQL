<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import type { SqlCandidateItem, TraceStep } from '@/types/api'

const props = defineProps<{
  traces: TraceStep[]
  isLive?: boolean
}>()

const expanded = ref(Boolean(props.isLive))
const copiedKey = ref<string | null>(null)
const selectedCandidateIndex = reactive<Record<string, number>>({})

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

const complexityBadge = computed<{ label: string; cls: string } | null>(() => {
  for (let i = props.traces.length - 1; i >= 0; i -= 1) {
    const detail = props.traces[i].detail
    if (!detail) continue
    if (detail.complexity === 'complex' || (detail.candidates && detail.candidates.length > 1)) {
      return { label: '复杂查询·双路择优', cls: 'is-complex' }
    }
    if (detail.complexity === 'simple') {
      return { label: '简单查询·单路', cls: 'is-simple' }
    }
  }
  return null
})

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
  } catch {
    const ta = document.createElement('textarea')
    ta.value = sql
    ta.style.position = 'fixed'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.select()
    document.execCommand('copy')
    document.body.removeChild(ta)
  }
  copiedKey.value = key
  window.setTimeout(() => {
    if (copiedKey.value === key) copiedKey.value = null
  }, 1800)
}

const ROUTE_ZH_MAP: Record<string, string> = {
  theme: '主题统计引擎',
  text2sql: '开放式智能问数',
  chitchat: '业务范围引导',
  data_query: '开放式智能问数',
  missing_source: '待接入源表说明',
  clarify: '条件澄清引导',
  out_of_scope: '超出查询范围',
  disambiguation: '重名对象消歧',
  not_found: '未检索到目标对象',
}

const GUARD_CHECK_ZH_MAP: Record<string, string> = {
  single_statement: '单语句只读',
  readonly_ast: '语法安全通过',
  whitelist_exact: '白名单表匹配',
  large_table_time_guard: '大表时间护栏',
  'outer_limit<=1000': '结果上限保护',
  org_scope_hook: '机构范围钩子',
}

const STATUS_ZH_MAP: Record<TraceStep['status'], string> = {
  done: '已完成',
  running: '执行中',
  repaired: '已自动修复',
  skipped: '已跳过',
  error: '异常',
}

const PROBE_CATEGORY_ZH_MAP: Record<string, string> = {
  person: '人员',
  org: '机构',
  dict: '字典',
  enum: '枚举',
}

function localizeRoute(route: string): string {
  return ROUTE_ZH_MAP[route.trim().toLowerCase()] || route
}

function localizeProbeCategory(category: string): string {
  return PROBE_CATEGORY_ZH_MAP[category.trim().toLowerCase()] || category
}

function localizeGuardLabel(raw: string): string {
  const trimmed = raw.trim()
  const lower = trimmed.toLowerCase()
  if (GUARD_CHECK_ZH_MAP[lower]) return GUARD_CHECK_ZH_MAP[lower]
  if (/^outer_limit\s*<=\s*\d+$/.test(lower)) return '结果上限保护'
  return trimmed
}

function normalizeCheck(
  chk: string | { name?: string; passed?: boolean; message?: string },
): { text: string; passed: boolean } {
  if (typeof chk === 'string') {
    const passed = !chk.includes('失败') && !chk.includes('拦截')
    return { text: localizeGuardLabel(chk), passed }
  }
  const rawText = chk.message || chk.name || '安全校验'
  return { text: localizeGuardLabel(rawText), passed: chk.passed !== false }
}

function isCandidateWinner(candidate: SqlCandidateItem, winner?: string): boolean {
  if (!winner) return false
  return candidate.label.trim() === winner.trim()
}

function resolveActiveCandidateIndex(
  stepKey: string,
  candidates: SqlCandidateItem[],
  winner?: string,
): number {
  const saved = selectedCandidateIndex[stepKey]
  if (typeof saved === 'number' && saved >= 0 && saved < candidates.length) {
    return saved
  }
  if (winner) {
    const winIdx = candidates.findIndex((c) => isCandidateWinner(c, winner))
    if (winIdx >= 0) return winIdx
  }
  const okIdx = candidates.findIndex((c) => c.status === 'ok')
  return okIdx >= 0 ? okIdx : 0
}

function selectCandidate(stepKey: string, index: number) {
  selectedCandidateIndex[stepKey] = index
}

function getActiveCandidate(
  stepKey: string,
  candidates: SqlCandidateItem[],
  winner?: string,
): SqlCandidateItem | null {
  if (!candidates.length) return null
  const idx = resolveActiveCandidateIndex(stepKey, candidates, winner)
  return candidates[idx] ?? candidates[0] ?? null
}
</script>

<template>
  <details v-if="traces.length" class="sq-trace-panel" :open="expanded" @toggle="onDetailsToggle">
    <summary>
      <span class="sq-trace-head-left">
        <i class="ri-route-line" />
        <span>问数执行过程</span>
        <span class="sq-status" :data-tone="summaryBadgeTone">{{ summaryBadgeText }}</span>
        <span
          v-if="complexityBadge"
          class="sq-trace-complexity"
          :class="complexityBadge.cls"
        >
          {{ complexityBadge.label }}
        </span>
      </span>
      <span class="sq-trace-head-right">
        <span>{{ traces.length }} 个步骤</span>
        <span v-if="totalDurationMs > 0">· {{ totalDurationMs }} 毫秒</span>
        <i class="ri-arrow-down-s-line sq-trace-chevron" />
      </span>
    </summary>

    <div class="sq-trace-body">
      <div v-for="(item, idx) in traces" :key="`${item.step}-${idx}`" class="sq-trace-step">
        <span
          class="sq-trace-dot"
          :class="`is-${item.status}`"
          :title="STATUS_ZH_MAP[item.status] || item.status"
        >
          <i :class="stepIcon(item.status)" />
        </span>

        <div class="sq-trace-step-main">
          <div class="sq-trace-step-head">
            <strong>{{ item.title || item.step }}</strong>
            <span v-if="typeof item.duration_ms === 'number'" class="sq-trace-ms">
              {{ item.duration_ms }} 毫秒
            </span>
          </div>

          <template v-if="item.detail">
            <div v-if="item.detail.rewritten_question" class="sq-trace-kv">
              改写问题：{{ item.detail.rewritten_question }}
            </div>

            <div v-if="item.detail.route" class="sq-trace-kv">
              意图路由：<strong>{{ localizeRoute(item.detail.route) }}</strong>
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

            <!-- 关联路径（BFS 桥表提示） -->
            <div v-if="item.detail.join_paths?.length" class="sq-trace-subblock">
              <span class="sq-trace-sublabel">表关联路径：</span>
              <div class="sq-trace-tags">
                <span
                  v-for="(jp, jIdx) in item.detail.join_paths"
                  :key="`${jp}-${jIdx}`"
                  class="sq-trace-tag is-path"
                >
                  {{ jp }}
                </span>
              </div>
            </div>

            <!-- 实时库值探查（Value Linking） -->
            <div v-if="item.detail.probed_values?.length" class="sq-trace-subblock">
              <span class="sq-trace-sublabel">实时库值探查：</span>
              <div class="sq-trace-tags">
                <span
                  v-for="(pv, pIdx) in item.detail.probed_values"
                  :key="`${pv.category}-${pv.query}-${pIdx}`"
                  class="sq-trace-tag is-probe"
                >
                  {{ localizeProbeCategory(pv.category) }}「{{ pv.query }}」→
                  {{ pv.matched?.length ? pv.matched.slice(0, 4).join('、') : '未命中' }}
                </span>
              </div>
            </div>

            <!-- 召回黄金 Few-Shot 示例 -->
            <div v-if="item.detail.fewshot_titles?.length" class="sq-trace-subblock">
              <span class="sq-trace-sublabel">参考示例：</span>
              <div class="sq-trace-tags">
                <span
                  v-for="(ft, fIdx) in item.detail.fewshot_titles"
                  :key="`${ft}-${fIdx}`"
                  class="sq-trace-tag is-term"
                >
                  {{ ft }}
                </span>
              </div>
            </div>

            <!-- 模型深度思考过程（默认折叠） -->
            <details v-if="item.detail.reasoning_content" class="sq-thinking-detail">
              <summary>
                <span><i class="ri-brain-line" aria-hidden="true" /> 模型深度思考过程</span>
                <small>{{ item.detail.reasoning_content.length }} 字</small>
              </summary>
              <pre class="sq-thinking-pre">{{ item.detail.reasoning_content }}</pre>
            </details>

            <!-- 双路候选 SQL 对比与裁判择优 -->
            <div v-if="item.detail.candidates?.length" class="sq-candidates-box">
              <div class="sq-candidate-tabs" role="tablist" aria-label="双路候选 SQL 方案对比">
                <button
                  v-for="(cand, cIdx) in item.detail.candidates"
                  :key="`${cand.label}-${cIdx}`"
                  type="button"
                  role="tab"
                  class="sq-candidate-tab"
                  :class="{
                    'is-active':
                      resolveActiveCandidateIndex(
                        `${idx}-${item.step}`,
                        item.detail.candidates,
                        item.detail.winner,
                      ) === cIdx,
                    'is-winner': isCandidateWinner(cand, item.detail.winner),
                  }"
                  :aria-selected="
                    resolveActiveCandidateIndex(
                      `${idx}-${item.step}`,
                      item.detail.candidates,
                      item.detail.winner,
                    ) === cIdx
                  "
                  @click="selectCandidate(`${idx}-${item.step}`, cIdx)"
                >
                  <span
                    class="sq-cand-dot"
                    :class="cand.status === 'ok' ? 'is-ok' : 'is-err'"
                    aria-hidden="true"
                  />
                  <span>{{ cand.label }}</span>
                  <span
                    v-if="isCandidateWinner(cand, item.detail.winner)"
                    class="sq-cand-winner-tag"
                  >
                    已采纳
                  </span>
                </button>
              </div>

              <template
                v-for="activeCand in [
                  getActiveCandidate(`${idx}-${item.step}`, item.detail.candidates, item.detail.winner),
                ]"
                :key="activeCand?.label || 'none'"
              >
                <div v-if="activeCand" class="sq-candidate-body">
                  <div class="sq-candidate-meta">
                    <span>策略：<strong>{{ activeCand.strategy }}</strong></span>
                    <span>耗时：<strong>{{ activeCand.duration_ms }} 毫秒</strong></span>
                    <span>返回：<strong>{{ activeCand.row_count }} 行</strong></span>
                    <span
                      class="sq-status"
                      :data-tone="activeCand.status === 'ok' ? '正常' : '缺卡'"
                    >
                      {{ activeCand.status === 'ok' ? '执行成功' : '执行失败' }}
                    </span>
                  </div>

                  <div v-if="activeCand.error" class="sq-trace-kv" style="color: #a82538;">
                    错误信息：{{ activeCand.error }}
                  </div>

                  <div v-if="activeCand.sql" class="sq-sql-box">
                    <div class="sq-sql-head">
                      <span>{{ activeCand.label }} · 生成 SQL（只读）</span>
                      <button
                        type="button"
                        class="sq-sql-copy"
                        @click.stop="copySql(activeCand.sql, `${idx}-cand-${activeCand.label}`)"
                      >
                        <i
                          :class="
                            copiedKey === `${idx}-cand-${activeCand.label}`
                              ? 'ri-check-line'
                              : 'ri-file-copy-line'
                          "
                        />
                        <span>
                          {{ copiedKey === `${idx}-cand-${activeCand.label}` ? '已复制' : '复制 SQL' }}
                        </span>
                      </button>
                    </div>
                    <pre class="sq-sql-code">{{ activeCand.sql }}</pre>
                  </div>

                  <details v-if="activeCand.reasoning_content" class="sq-thinking-detail">
                    <summary>
                      <span>
                        <i class="ri-brain-line" aria-hidden="true" />
                        {{ activeCand.label }} 模型深度思考过程
                      </span>
                      <small>{{ activeCand.reasoning_content.length }} 字</small>
                    </summary>
                    <pre class="sq-thinking-pre">{{ activeCand.reasoning_content }}</pre>
                  </details>
                </div>
              </template>

              <div v-if="item.detail.judge_reason" class="sq-judge-reason">
                <i class="ri-scales-3-line" aria-hidden="true" />
                <div>
                  <strong>择优理由：</strong>
                  <span>{{ item.detail.judge_reason }}</span>
                </div>
              </div>
            </div>

            <!-- 单路 SQL 展示（无双路 candidates 时） -->
            <div v-if="item.detail.sql && !item.detail.candidates?.length" class="sq-sql-box">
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
