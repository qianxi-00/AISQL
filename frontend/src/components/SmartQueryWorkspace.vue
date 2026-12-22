<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  batchDeleteSessions,
  createSession,
  deleteSession,
  fetchHealth,
  fetchOverview,
  fetchSessionDetail,
  fetchSessions,
  renameSession,
  streamChat,
} from '@/api/client'
import {
  FALLBACK_OVERVIEW,
  formatNumberDisplay,
  formatShanghaiTime,
  resolveKpiIcon,
  resolveThemeIcon,
} from '@/data/fallback'
import DebugTracePanel from './DebugTracePanel.vue'
import ResultCard from './ResultCard.vue'
import type {
  ChatSseEvent,
  ChatTurn,
  HealthResponse,
  OverviewResponse,
  PersistedMessage,
  SessionContext,
  SessionSummary,
  TraceStep,
} from '@/types/api'

const props = withDefaults(
  defineProps<{
    mode?: 'standalone' | 'modal' | 'iframe'
  }>(),
  {
    mode: 'standalone',
  },
)

const emit = defineEmits<{
  (e: 'close'): void
  (e: 'switch-host-demo'): void
}>()

/* ================= 核心业务状态 ================= */
const health = ref<HealthResponse | null>(null)
const backendOffline = ref(false)
const overview = ref<OverviewResponse>(FALLBACK_OVERVIEW)

const sessions = ref<SessionSummary[]>([])
const activeSessionId = ref<string | null>(null)
const sessionContext = ref<SessionContext | null>(null)
const turns = ref<ChatTurn[]>([])
const loadingSession = ref(false)

const historyOpen = ref(true)
const openMenuSessionId = ref<string | null>(null)

const draft = ref('')
const waiting = ref(false)
let activeAbortController: AbortController | null = null
let activeStreamingSessionId: string | null = null

/* ================= 透视模式开关（受服务端 debug_trace_allowed 严格门控） ================= */
const TRACE_STORAGE_KEY = 'aisql-debug-trace-enabled'
const debugTraceAllowed = computed(() => health.value?.debug_trace_allowed === true)
const debugTraceEnabled = ref<boolean>(readStoredTracePref())

function readStoredTracePref(): boolean {
  try {
    const raw = window.sessionStorage.getItem(TRACE_STORAGE_KEY)
    return raw === null ? true : raw === '1'
  } catch {
    return true
  }
}

function toggleDebugTrace() {
  if (!debugTraceAllowed.value) return
  debugTraceEnabled.value = !debugTraceEnabled.value
  try {
    window.sessionStorage.setItem(TRACE_STORAGE_KEY, debugTraceEnabled.value ? '1' : '0')
  } catch {
    // 忽略隐私模式存储限制
  }
}

/* ================= DOM 引用 ================= */
const sidebarRef = ref<HTMLElement | null>(null)
const scrollAreaRef = ref<HTMLElement | null>(null)
const textareaRef = ref<HTMLTextAreaElement | null>(null)
const topicTrackRef = ref<HTMLDivElement | null>(null)

/* ================= 主题条横向滚动溢出控制 ================= */
const canTopicPrev = ref(false)
const canTopicNext = ref(false)
const hasTopicOverflow = computed(() => canTopicPrev.value || canTopicNext.value)
let topicResizeObserver: ResizeObserver | null = null

function updateTopicScrollState() {
  const el = topicTrackRef.value
  if (!el) return
  canTopicPrev.value = el.scrollLeft > 2
  canTopicNext.value = el.scrollWidth - el.clientWidth - el.scrollLeft > 2
}

function scrollTopics(direction: -1 | 1) {
  const el = topicTrackRef.value
  if (!el) return
  const step = Math.max(90, el.clientWidth - 60)
  el.scrollBy({ left: direction * step, behavior: 'smooth' })
}

/* ================= 欢迎页问候语高亮拆分 ================= */
const greetingParts = computed(() => {
  const raw = (overview.value.greeting || '你好，我是智能问数助手').replace(/\s+/g, '')
  const keyword = '智能问数'
  const idx = raw.indexOf(keyword)
  if (idx < 0) return { before: raw, highlight: '', after: '' }
  return {
    before: raw.slice(0, idx),
    highlight: keyword,
    after: raw.slice(idx + keyword.length),
  }
})

const isHome = computed(() => turns.value.length === 0)

/* ================= 管理 / 重命名 / 删除弹窗状态 ================= */
type RecordsView = 'manage' | 'rename' | 'delete' | 'batch-delete'
const recordsDialogRef = ref<HTMLDialogElement | null>(null)
const renameInputRef = ref<HTMLInputElement | null>(null)
const deleteCancelBtnRef = ref<HTMLButtonElement | null>(null)
const checkAllRef = ref<HTMLInputElement | null>(null)

const recordsView = ref<RecordsView>('manage')
const recordsFromManage = ref(false)
const recordsBusy = ref(false)
const selectedSessionIds = ref<string[]>([])
const targetSession = ref<SessionSummary | null>(null)
const renameValue = ref('')
let recordsOpener: HTMLElement | null = null

const allSelected = computed(
  () => sessions.value.length > 0 && selectedSessionIds.value.length === sessions.value.length,
)
const someSelected = computed(
  () => selectedSessionIds.value.length > 0 && selectedSessionIds.value.length < sessions.value.length,
)

watch([someSelected, allSelected], () => {
  if (checkAllRef.value) {
    checkAllRef.value.indeterminate = someSelected.value
  }
})

function openRecordsDialog(view: RecordsView, session?: SessionSummary | null, fromManage = false) {
  openMenuSessionId.value = null
  recordsOpener = document.activeElement instanceof HTMLElement ? document.activeElement : null
  recordsView.value = view
  recordsFromManage.value = fromManage
  targetSession.value = session ?? null
  if (view === 'manage') {
    selectedSessionIds.value = []
  } else if (view === 'rename') {
    renameValue.value = session?.title || ''
  }

  const dlg = recordsDialogRef.value
  if (dlg && !dlg.open) {
    dlg.showModal()
  }

  nextTick(() => {
    if (view === 'rename') {
      renameInputRef.value?.focus()
      renameInputRef.value?.select()
    } else if (view === 'delete' || view === 'batch-delete') {
      deleteCancelBtnRef.value?.focus()
    }
  })
}

function closeRecordsDialog(forceClose = false) {
  if (!forceClose && recordsFromManage.value && recordsView.value !== 'manage') {
    recordsView.value = 'manage'
    recordsFromManage.value = false
    return
  }
  const dlg = recordsDialogRef.value
  if (dlg?.open) dlg.close()
}

function onRecordsDialogClose() {
  recordsBusy.value = false
  if (recordsOpener) {
    recordsOpener.focus()
    recordsOpener = null
  }
}

function onRecordsDialogBackdropClick(e: MouseEvent) {
  if (e.target === recordsDialogRef.value) {
    closeRecordsDialog(true)
  }
}

function toggleSelectAll() {
  if (allSelected.value) {
    selectedSessionIds.value = []
  } else {
    selectedSessionIds.value = sessions.value.map((s) => s.id)
  }
}

function toggleSelectOne(id: string) {
  if (selectedSessionIds.value.includes(id)) {
    selectedSessionIds.value = selectedSessionIds.value.filter((item) => item !== id)
  } else {
    selectedSessionIds.value = [...selectedSessionIds.value, id]
  }
}

async function submitRename() {
  const title = renameValue.value.trim().slice(0, 60)
  if (!title || !targetSession.value || recordsBusy.value) return
  recordsBusy.value = true
  try {
    const updated = await renameSession(targetSession.value.id, title)
    const idx = sessions.value.findIndex((s) => s.id === targetSession.value?.id)
    if (idx >= 0) {
      sessions.value[idx] = { ...sessions.value[idx], title: updated.title || title }
    }
    closeRecordsDialog()
  } catch {
    // 后端异常时保留本地标题更新反馈
    const idx = sessions.value.findIndex((s) => s.id === targetSession.value?.id)
    if (idx >= 0) {
      sessions.value[idx] = { ...sessions.value[idx], title }
    }
    closeRecordsDialog()
  } finally {
    recordsBusy.value = false
  }
}

async function handleAfterDelete(deletedIds: string[]) {
  const prevList = [...sessions.value]
  const activeIdx = activeSessionId.value ? prevList.findIndex((s) => s.id === activeSessionId.value) : -1
  const remaining = prevList.filter((s) => !deletedIds.includes(s.id))
  sessions.value = remaining
  selectedSessionIds.value = selectedSessionIds.value.filter((id) => !deletedIds.includes(id))

  if (activeSessionId.value && deletedIds.includes(activeSessionId.value)) {
    if (activeStreamingSessionId === activeSessionId.value) {
      abortCurrentStream()
    }
    if (remaining.length > 0) {
      const nextIdx = Math.min(Math.max(activeIdx, 0), remaining.length - 1)
      await selectSession(remaining[nextIdx].id)
    } else {
      activeSessionId.value = null
      sessionContext.value = null
      turns.value = []
    }
  }
}

async function confirmSingleDelete() {
  if (!targetSession.value || recordsBusy.value) return
  const delId = targetSession.value.id
  recordsBusy.value = true
  try {
    await deleteSession(delId)
  } catch {
    // 若后端已删除或离线，仍同步前端列表
  } finally {
    await handleAfterDelete([delId])
    recordsBusy.value = false
    closeRecordsDialog()
  }
}

async function confirmBatchDelete() {
  const ids = [...selectedSessionIds.value]
  if (!ids.length || recordsBusy.value) return
  recordsBusy.value = true
  try {
    await batchDeleteSessions(ids)
  } catch {
    // 忽略单项失败，同步刷新列表
  } finally {
    await handleAfterDelete(ids)
    recordsBusy.value = false
    closeRecordsDialog()
  }
}

/* ================= 搜索历史弹窗状态 ================= */
type SearchScope = 'all' | 'title' | 'content'
const searchDialogRef = ref<HTMLDialogElement | null>(null)
const searchInputRef = ref<HTMLInputElement | null>(null)
const searchQuery = ref('')
const searchScope = ref<SearchScope>('all')
const searchResults = ref<SessionSummary[]>([])
const searchLoading = ref(false)
const highlightedIndex = ref(0)
let searchTimer: number | null = null
let searchOpener: HTMLElement | null = null

function openSearchDialog() {
  openMenuSessionId.value = null
  searchOpener = document.activeElement instanceof HTMLElement ? document.activeElement : null
  searchQuery.value = ''
  searchScope.value = 'all'
  highlightedIndex.value = 0
  searchResults.value = sortSessionsDesc(sessions.value)

  const dlg = searchDialogRef.value
  if (dlg && !dlg.open) {
    dlg.showModal()
  }
  nextTick(() => {
    searchInputRef.value?.focus()
  })
  void runSearchSessions()
}

function closeSearchDialog() {
  const dlg = searchDialogRef.value
  if (dlg?.open) dlg.close()
}

function onSearchDialogClose() {
  if (searchOpener) {
    searchOpener.focus()
    searchOpener = null
  }
}

function onSearchDialogBackdropClick(e: MouseEvent) {
  if (e.target === searchDialogRef.value) {
    closeSearchDialog()
  }
}

function sortSessionsDesc(list: SessionSummary[]): SessionSummary[] {
  return [...list].sort(
    (a, b) => new Date(b.updated_at || 0).getTime() - new Date(a.updated_at || 0).getTime(),
  )
}

function filterSessionsLocally(q: string, scope: SearchScope): SessionSummary[] {
  const keyword = q.trim().toLowerCase()
  const sorted = sortSessionsDesc(sessions.value)
  if (!keyword) return sorted
  return sorted.filter((s) => {
    const inTitle = (s.title || '').toLowerCase().includes(keyword)
    const inContent = (s.preview || '').toLowerCase().includes(keyword)
    if (scope === 'title') return inTitle
    if (scope === 'content') return inContent
    return inTitle || inContent
  })
}

async function runSearchSessions() {
  const q = searchQuery.value.trim()
  const scope = searchScope.value
  searchResults.value = filterSessionsLocally(q, scope)
  highlightedIndex.value = 0
  searchLoading.value = true
  try {
    const res = await fetchSessions({ q: q || undefined, scope })
    searchResults.value = sortSessionsDesc(res.items || [])
    highlightedIndex.value = 0
  } catch {
    // 后端不可达时保留本地筛选结果
  } finally {
    searchLoading.value = false
  }
}

watch([searchQuery, searchScope], () => {
  if (!searchDialogRef.value?.open) return
  if (searchTimer) window.clearTimeout(searchTimer)
  searchTimer = window.setTimeout(() => {
    void runSearchSessions()
  }, 160)
})

function onSearchKeydown(e: KeyboardEvent) {
  if (e.isComposing) return
  if (e.key === 'Escape') {
    e.preventDefault()
    e.stopPropagation()
    closeSearchDialog()
    return
  }
  const total = searchResults.value.length
  if (e.key === 'ArrowDown') {
    if (!total) return
    e.preventDefault()
    highlightedIndex.value = (highlightedIndex.value + 1) % total
    scrollHighlightedIntoView()
  } else if (e.key === 'ArrowUp') {
    if (!total) return
    e.preventDefault()
    highlightedIndex.value = (highlightedIndex.value - 1 + total) % total
    scrollHighlightedIntoView()
  } else if (e.key === 'Enter') {
    if (!total) return
    e.preventDefault()
    const picked = searchResults.value[highlightedIndex.value]
    if (picked) {
      closeSearchDialog()
      void selectSession(picked.id)
    }
  }
}

function scrollHighlightedIntoView() {
  nextTick(() => {
    const el = searchDialogRef.value?.querySelector('.sq-search-result.is-highlighted')
    el?.scrollIntoView({ block: 'nearest' })
  })
}

/* ================= 会话 CRUD 与消息还原 ================= */
function persistedMessagesToTurns(messages: PersistedMessage[]): ChatTurn[] {
  const result: ChatTurn[] = []
  let pendingTurn: ChatTurn | null = null

  for (const msg of messages) {
    if (msg.role === 'user') {
      if (pendingTurn) {
        result.push(pendingTurn)
      }
      pendingTurn = {
        id: msg.id || `u-${result.length}`,
        question: msg.content || msg.question || '',
        createdAt: msg.created_at,
        phase: 'done',
        stageLabel: '',
        streamingTitle: '',
        streamingText: '',
        card: null,
        traces: [],
        errorMessage: null,
        debugTraceActive: false,
      }
    } else if (msg.role === 'assistant') {
      const card = msg.card || (msg.content ? { title: '查询结果', summary: msg.content } : null)
      const traces = Array.isArray(msg.traces) ? msg.traces : []
      if (pendingTurn) {
        pendingTurn.card = card
        pendingTurn.traces = traces
        pendingTurn.phase = card ? 'done' : 'error'
        pendingTurn.errorMessage = card ? null : '历史回答记录缺失'
        pendingTurn.debugTraceActive = traces.length > 0
        result.push(pendingTurn)
        pendingTurn = null
      } else {
        result.push({
          id: msg.id || `a-${result.length}`,
          question: msg.question || '',
          createdAt: msg.created_at,
          phase: card ? 'done' : 'error',
          stageLabel: '',
          streamingTitle: card?.title || '',
          streamingText: card?.summary || '',
          card,
          traces,
          errorMessage: card ? null : '历史回答记录缺失',
          debugTraceActive: traces.length > 0,
        })
      }
    }
  }

  if (pendingTurn) {
    result.push(pendingTurn)
  }
  return result
}

async function refreshSessionsList() {
  try {
    const res = await fetchSessions()
    sessions.value = sortSessionsDesc(res.items || [])
  } catch {
    // 保持已有会话列表
  }
}

async function selectSession(sessionId: string) {
  openMenuSessionId.value = null
  if (waiting.value && activeStreamingSessionId !== sessionId) {
    abortCurrentStream()
  }
  activeSessionId.value = sessionId
  loadingSession.value = true
  try {
    const detail = await fetchSessionDetail(sessionId)
    if (activeSessionId.value !== sessionId) return
    sessionContext.value = detail.context || null
    turns.value = persistedMessagesToTurns(detail.messages || [])
    await nextTick()
    if (scrollAreaRef.value && turns.value.length > 0) {
      scrollAreaRef.value.scrollTop = scrollAreaRef.value.scrollHeight
    }
  } catch {
    turns.value = []
  } finally {
    loadingSession.value = false
  }
}

async function handleNewChat() {
  openMenuSessionId.value = null
  historyOpen.value = true
  if (waiting.value) {
    abortCurrentStream()
  }
  try {
    const created = await createSession('新对话')
    sessions.value = [
      {
        id: created.id,
        title: created.title || '新对话',
        created_at: created.created_at,
        updated_at: created.updated_at,
        message_count: 0,
        preview: '',
      },
      ...sessions.value.filter((s) => s.id !== created.id),
    ]
    activeSessionId.value = created.id
    sessionContext.value = created.context || null
    turns.value = []
  } catch {
    activeSessionId.value = null
    sessionContext.value = null
    turns.value = []
  }
  nextTick(() => {
    textareaRef.value?.focus()
  })
}

function toggleRowMenu(sessionId: string) {
  openMenuSessionId.value = openMenuSessionId.value === sessionId ? null : sessionId
}

function handleBodyClick(e: MouseEvent) {
  if (!openMenuSessionId.value) return
  const target = e.target as HTMLElement | null
  if (target?.closest('.sq-row-more') || target?.closest('.sq-row-options')) return
  openMenuSessionId.value = null
}

function handleSidebarKeydown(e: KeyboardEvent) {
  if (e.key === 'Escape' && openMenuSessionId.value) {
    e.stopPropagation()
    e.preventDefault()
    openMenuSessionId.value = null
  }
}

function handleSidebarFocusout(e: FocusEvent) {
  if (!openMenuSessionId.value) return
  const next = e.relatedTarget as Node | null
  if (next && !sidebarRef.value?.contains(next)) {
    openMenuSessionId.value = null
  }
}

/* ================= 流式问数提交与三阶段状态机 ================= */
function abortCurrentStream() {
  if (activeAbortController) {
    activeAbortController.abort()
    activeAbortController = null
  }
  activeStreamingSessionId = null
  waiting.value = false
}

function upsertTrace(traces: TraceStep[], event: Extract<ChatSseEvent, { type: 'trace' }>) {
  const nextStep: TraceStep = {
    step: event.step,
    title: event.title,
    status: event.status,
    duration_ms: event.duration_ms,
    detail: event.detail,
  }
  const existingIdx = traces.findIndex((t) => t.step === event.step)
  if (existingIdx >= 0) {
    const prev = traces[existingIdx]
    traces[existingIdx] = {
      ...prev,
      ...nextStep,
      detail: { ...(prev.detail || {}), ...(nextStep.detail || {}) },
    }
  } else {
    traces.push(nextStep)
  }
}

function scrollLatestUserIntoView() {
  nextTick(() => {
    const bubbles = scrollAreaRef.value?.querySelectorAll('.sq-user')
    const lastBubble = bubbles && bubbles.length ? bubbles[bubbles.length - 1] : null
    lastBubble?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  })
}

async function submitQuestion(rawQuestion?: string) {
  const q = (rawQuestion ?? draft.value).trim().slice(0, 240)
  if (!q || waiting.value) return

  openMenuSessionId.value = null
  draft.value = ''
  waiting.value = true

  const turnId = `turn-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
  const requestDebugTrace = debugTraceAllowed.value && debugTraceEnabled.value

  const turn: ChatTurn = {
    id: turnId,
    question: q,
    createdAt: new Date().toISOString(),
    phase: 'thinking',
    stageLabel: '正在识别查询对象、时间和统计口径',
    streamingTitle: q.slice(0, 32),
    streamingText: '',
    card: null,
    traces: [],
    errorMessage: null,
    debugTraceActive: requestDebugTrace,
  }

  turns.value.push(turn)
  const reactiveTurn = turns.value[turns.value.length - 1]
  scrollLatestUserIntoView()

  const controller = new AbortController()
  activeAbortController = controller
  activeStreamingSessionId = activeSessionId.value

  try {
    await streamChat(
      {
        session_id: activeSessionId.value,
        question: q,
        debug_trace: requestDebugTrace,
        org_context: {
          org_level: 'city',
          org_code: null,
          org_name: sessionContext.value?.org_name || null,
        },
      },
      (event: ChatSseEvent) => {
        if (event.type === 'meta') {
          activeSessionId.value = event.session_id
          activeStreamingSessionId = event.session_id
          reactiveTurn.debugTraceActive = Boolean(event.debug_trace && debugTraceAllowed.value)
          const title = event.session_title || q.slice(0, 60)
          const existingIdx = sessions.value.findIndex((s) => s.id === event.session_id)
          const nowIso = new Date().toISOString()
          if (existingIdx >= 0) {
            const cur = sessions.value[existingIdx]
            sessions.value.splice(existingIdx, 1)
            sessions.value.unshift({
              ...cur,
              title: cur.title === '新对话' ? title : cur.title || title,
              updated_at: nowIso,
              preview: q,
            })
          } else {
            sessions.value.unshift({
              id: event.session_id,
              title,
              created_at: nowIso,
              updated_at: nowIso,
              message_count: 1,
              preview: q,
            })
          }
        } else if (event.type === 'stage') {
          if (reactiveTurn.phase === 'thinking') {
            reactiveTurn.stageLabel = event.label || reactiveTurn.stageLabel
          }
        } else if (event.type === 'trace') {
          if (debugTraceAllowed.value) {
            upsertTrace(reactiveTurn.traces, event)
          }
        } else if (event.type === 'delta') {
          if (reactiveTurn.phase === 'thinking') {
            reactiveTurn.phase = 'streaming'
          }
          reactiveTurn.streamingText += event.text || ''
        } else if (event.type === 'card') {
          reactiveTurn.card = {
            ...event.card,
            summary: event.card.summary || reactiveTurn.streamingText || undefined,
          }
          reactiveTurn.streamingTitle = event.card.title || reactiveTurn.streamingTitle
          reactiveTurn.phase = 'done'
        } else if (event.type === 'error') {
          reactiveTurn.phase = 'error'
          reactiveTurn.errorMessage = event.message || '问数执行失败，请稍后重试'
        } else if (event.type === 'done') {
          if (event.context) {
            sessionContext.value = event.context
          }
          if (reactiveTurn.phase !== 'done' && reactiveTurn.phase !== 'error') {
            if (reactiveTurn.card) {
              reactiveTurn.phase = 'done'
            } else if (reactiveTurn.streamingText.trim()) {
              reactiveTurn.card = {
                title: reactiveTurn.streamingTitle || '查询结果',
                summary: reactiveTurn.streamingText,
              }
              reactiveTurn.phase = 'done'
            } else {
              reactiveTurn.phase = 'error'
              reactiveTurn.errorMessage = '服务未返回有效查询结果'
            }
          }
        }
      },
      controller.signal,
    )

    if (reactiveTurn.phase === 'thinking' || reactiveTurn.phase === 'streaming') {
      if (reactiveTurn.card) {
        reactiveTurn.phase = 'done'
      } else if (reactiveTurn.streamingText.trim()) {
        reactiveTurn.card = {
          title: reactiveTurn.streamingTitle || '查询结果',
          summary: reactiveTurn.streamingText,
        }
        reactiveTurn.phase = 'done'
      } else {
        reactiveTurn.phase = 'error'
        reactiveTurn.errorMessage = '流式响应意外中断，请重试'
      }
    }

    void refreshSessionsList()
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      if (reactiveTurn.phase !== 'done') {
        reactiveTurn.phase = 'done'
        reactiveTurn.card = reactiveTurn.card || {
          title: '已停止生成',
          summary: reactiveTurn.streamingText || '本次问数请求已被手动中断。',
          notice: '您可以修改问题后重新发送，或直接点击下方主题快捷提问。',
        }
      }
    } else {
      reactiveTurn.phase = 'error'
      reactiveTurn.errorMessage =
        err instanceof Error ? err.message : '网络请求异常，请检查问数后端服务是否已启动'
    }
  } finally {
    if (activeAbortController === controller) {
      activeAbortController = null
    }
    activeStreamingSessionId = null
    waiting.value = false
    nextTick(() => {
      textareaRef.value?.focus()
    })
  }
}

function handleComposerKeydown(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    void submitQuestion()
  }
}

function handleCloseButton() {
  if (props.mode === 'iframe') {
    window.parent?.postMessage({ type: 'aisql-close' }, '*')
  } else {
    emit('close')
  }
}

function kpiDotClass(status?: string): string {
  if (status === 'live') return 'is-live'
  if (status === 'partial') return 'is-partial'
  return 'is-pending'
}

function kpiDotTitle(status?: string): string {
  if (status === 'live') return '实时业务库'
  if (status === 'partial') return '部分字段来自实时库'
  return '待接入源表'
}

/* ================= 生命周期初始化 ================= */
async function bootstrap() {
  const [healthRes, overviewRes, sessionsRes] = await Promise.allSettled([
    fetchHealth(),
    fetchOverview(),
    fetchSessions(),
  ])

  if (healthRes.status === 'fulfilled') {
    health.value = healthRes.value
    backendOffline.value = false
  } else {
    backendOffline.value = true
  }

  if (overviewRes.status === 'fulfilled') {
    overview.value = {
      ...FALLBACK_OVERVIEW,
      ...overviewRes.value,
      kpis: overviewRes.value.kpis?.length ? overviewRes.value.kpis : FALLBACK_OVERVIEW.kpis,
      themes: overviewRes.value.themes?.length ? overviewRes.value.themes : FALLBACK_OVERVIEW.themes,
    }
  }

  if (sessionsRes.status === 'fulfilled') {
    sessions.value = sortSessionsDesc(sessionsRes.value.items || [])
  }

  await nextTick()
  updateTopicScrollState()
}

onMounted(() => {
  void bootstrap()
  if (topicTrackRef.value && typeof ResizeObserver !== 'undefined') {
    topicResizeObserver = new ResizeObserver(() => {
      updateTopicScrollState()
    })
    topicResizeObserver.observe(topicTrackRef.value)
  }
})

onBeforeUnmount(() => {
  abortCurrentStream()
  topicResizeObserver?.disconnect()
  topicResizeObserver = null
  if (searchTimer) window.clearTimeout(searchTimer)
})
</script>

<template>
  <div class="sq-shell" role="application" aria-labelledby="sq-module-name">
    <!-- 顶部导航栏 -->
    <header class="sq-top">
      <div class="sq-name">
        <span class="sq-mark" aria-hidden="true">
          <i class="ri-bar-chart-box-line" />
        </span>
        <h2 id="sq-module-name">智能问数</h2>
        <span
          class="sq-demo"
          :class="backendOffline ? 'is-offline' : health?.db_connected ? 'is-live' : ''"
        >
          {{
            backendOffline
              ? '等待后端连接'
              : health?.db_connected
                ? '业务只读库实时连接'
                : '演示服务'
          }}
        </span>
      </div>

      <div class="sq-tools">
        <!-- 透视模式（测试）开关：严格仅当后端 debug_trace_allowed=true 时显示 -->
        <button
          v-if="debugTraceAllowed"
          type="button"
          class="sq-trace-toggle"
          :class="{ 'is-on': debugTraceEnabled }"
          role="switch"
          :aria-checked="debugTraceEnabled"
          title="开启后在回答卡片顶部展示透明化问数执行流水线（问题改写、选表、SQL 与安全校验）"
          @click="toggleDebugTrace"
        >
          <span class="sq-switch-track" aria-hidden="true">
            <span class="sq-switch-thumb" />
          </span>
          <span>透视模式（测试）</span>
        </button>

        <!-- 一键切换到宿主悬浮态演示（仅独立全屏模式显示） -->
        <button
          v-if="mode === 'standalone'"
          type="button"
          class="sq-top-pill"
          title="切换到模拟「广东省社区矫正广州数据分中心」宿主背景与右下角可拖动悬浮球效果"
          @click="emit('switch-host-demo')"
        >
          <i class="ri-window-line" />
          <span>演示宿主悬浮态</span>
        </button>

        <!-- 移动端专属快捷图标（<=590px 显示） -->
        <button
          type="button"
          class="sq-icon-btn sq-mobile-new"
          title="搜索历史记录"
          aria-label="搜索历史记录"
          @click="openSearchDialog"
        >
          <i class="ri-search-line" />
        </button>
        <button
          type="button"
          class="sq-icon-btn sq-mobile-new"
          title="管理历史记录"
          aria-label="管理历史记录"
          @click="openRecordsDialog('manage')"
        >
          <i class="ri-list-settings-line" />
        </button>

        <!-- 弹窗 / iframe 嵌入态关闭按钮 -->
        <button
          v-if="mode !== 'standalone'"
          type="button"
          class="sq-close"
          aria-label="关闭智能问数"
          title="关闭"
          @click="handleCloseButton"
        >
          ×
        </button>
      </div>
    </header>

    <!-- 主体两栏 -->
    <div class="sq-body" @click="handleBodyClick">
      <!-- 左侧历史记录栏 -->
      <aside
        ref="sidebarRef"
        class="sq-sidebar"
        aria-label="历史对话记录"
        @keydown="handleSidebarKeydown"
        @focusout="handleSidebarFocusout"
      >
        <div class="sq-history-tools">
          <button type="button" class="sq-new" @click="handleNewChat">
            <i class="ri-add-line" />
            <span>新建对话</span>
          </button>
          <button
            type="button"
            class="sq-icon-btn sq-manage"
            title="管理历史记录"
            aria-label="管理历史记录"
            @click="openRecordsDialog('manage')"
          >
            <i class="ri-list-settings-line" />
          </button>
        </div>

        <div class="sq-history-heading">
          <button
            type="button"
            class="sq-history-toggle"
            :aria-expanded="historyOpen"
            @click="historyOpen = !historyOpen"
          >
            <span>历史记录</span>
            <i :class="historyOpen ? 'ri-arrow-up-s-line' : 'ri-arrow-down-s-line'" />
          </button>
          <button
            type="button"
            class="sq-icon-btn sq-search-trigger"
            title="搜索历史记录"
            aria-label="搜索历史记录"
            @click="openSearchDialog"
          >
            <i class="ri-search-line" />
          </button>
        </div>

        <ul v-show="historyOpen" class="sq-history-list">
          <li v-if="!sessions.length" class="sq-history-empty">暂无历史对话</li>
          <li
            v-for="session in sessions"
            :key="session.id"
            class="sq-history-row"
            :class="{
              'is-active': activeSessionId === session.id || openMenuSessionId === session.id,
            }"
          >
            <button
              type="button"
              class="sq-history"
              :aria-current="activeSessionId === session.id ? 'true' : undefined"
              :title="session.title"
              @click="selectSession(session.id)"
            >
              {{ session.title }}
            </button>
            <button
              type="button"
              class="sq-row-more"
              :aria-expanded="openMenuSessionId === session.id"
              aria-label="更多操作"
              title="更多操作"
              @click.stop="toggleRowMenu(session.id)"
            >
              <i class="ri-more-2-fill" />
            </button>

            <div v-if="openMenuSessionId === session.id" class="sq-row-options" role="menu">
              <button
                type="button"
                role="menuitem"
                @click="openRecordsDialog('rename', session, false)"
              >
                <i class="ri-edit-line" />
                <span>重命名</span>
              </button>
              <button
                type="button"
                role="menuitem"
                class="is-danger"
                @click="openRecordsDialog('delete', session, false)"
              >
                <i class="ri-delete-bin-6-line" />
                <span>删除</span>
              </button>
            </div>
          </li>
        </ul>
      </aside>

      <!-- 中央主交互区 -->
      <main class="sq-main" :class="{ 'is-home': isHome }">
        <div ref="scrollAreaRef" class="sq-scroll">
          <!-- 欢迎页态 -->
          <section v-if="isHome" class="sq-home">
            <span class="sq-kicker">{{ overview.title || '社区矫正数据助手' }}</span>
            <h1>
              {{ greetingParts.before }}<span>{{ greetingParts.highlight }}</span>{{ greetingParts.after }}
            </h1>
            <p>{{ overview.description }}</p>

            <div class="sq-cap">
              <strong>{{ overview.subtitle.split('·')[0]?.trim() || '广州社区矫正数据概览' }}</strong>
              <span>
                {{
                  overview.subtitle.includes('·')
                    ? overview.subtitle.split('·').slice(1).join('·').trim()
                    : '广州市司法局'
                }}
                · 数据截至 {{ overview.data_as_of || health?.data_as_of || '--' }}
              </span>
            </div>

            <div class="sq-metrics">
              <button
                v-for="kpi in overview.kpis"
                :key="kpi.id"
                type="button"
                class="sq-metric sq-click"
                :disabled="waiting"
                :title="`点击查询：${kpi.prompt}`"
                @click="submitQuestion(kpi.prompt)"
              >
                <div class="sq-metric-head">
                  <i :class="resolveKpiIcon(kpi.id, kpi.label, kpi.icon)" />
                  <span
                    v-if="kpi.data_status"
                    class="sq-data-dot"
                    :class="kpiDotClass(kpi.data_status)"
                    :title="kpiDotTitle(kpi.data_status)"
                  />
                </div>
                <span class="sq-metric-label">{{ kpi.label }}</span>
                <b>{{ formatNumberDisplay(kpi.value) }}</b>
                <small>{{ kpi.unit || '' }}</small>
              </button>
            </div>
          </section>

          <!-- 对话流态 -->
          <section v-else class="sq-conversation" aria-live="polite">
            <div v-if="loadingSession" class="sq-answer">
              <div class="sq-thinking">
                <span class="sq-thinking-orb"><i class="ri-loader-4-line" /></span>
                <div class="sq-thinking-copy">
                  <strong>正在加载历史对话</strong>
                  <small>请稍候...</small>
                </div>
              </div>
            </div>

            <article v-for="turn in turns" :key="turn.id" class="sq-turn">
              <div v-if="turn.question" class="sq-user">{{ turn.question }}</div>

              <div class="sq-answer">
                <!-- 透明化流水线面板（仅服务端允许且开启透视模式，或历史记录中存有 trace 且服务端允许时渲染） -->
                <DebugTracePanel
                  v-if="debugTraceAllowed && debugTraceEnabled && turn.traces.length"
                  :traces="turn.traces"
                  :is-live="turn.phase === 'thinking' || turn.phase === 'streaming'"
                />

                <!-- 阶段 1：思考中 -->
                <div v-if="turn.phase === 'thinking'" class="sq-thinking">
                  <span class="sq-thinking-orb" aria-hidden="true">
                    <i class="ri-sparkling-line" />
                  </span>
                  <div class="sq-thinking-copy">
                    <strong>正在思考</strong>
                    <small>{{ turn.stageLabel }}</small>
                  </div>
                  <span class="sq-thinking-dots" aria-hidden="true">
                    <i /><i /><i />
                  </span>
                </div>

                <!-- 阶段 2：流式输出中 -->
                <template v-else-if="turn.phase === 'streaming'">
                  <div class="sq-stream-label">
                    <i class="ri-sparkling-line" />
                    <span>正在生成回答</span>
                  </div>
                  <h3 v-if="turn.streamingTitle">{{ turn.streamingTitle }}</h3>
                  <p class="sq-answer-text">
                    {{ turn.streamingText }}<span class="sq-stream-cursor" aria-hidden="true" />
                  </p>
                </template>

                <!-- 阶段 3：完成态完整复合卡片 -->
                <ResultCard
                  v-else-if="turn.phase === 'done' && turn.card"
                  :card="turn.card"
                  :session-context="sessionContext"
                  :disabled="waiting"
                  @ask="submitQuestion($event)"
                />

                <!-- 异常态 -->
                <div v-else-if="turn.phase === 'error'" class="sq-error-box">
                  <div class="sq-error-main">
                    <i class="ri-error-warning-line" style="font-size: 16px; margin-top: 1px;" />
                    <span>{{ turn.errorMessage || '查询未能完成，请稍后重试' }}</span>
                  </div>
                  <button
                    v-if="turn.question"
                    type="button"
                    class="sq-retry-btn"
                    :disabled="waiting"
                    @click="submitQuestion(turn.question)"
                  >
                    重试
                  </button>
                </div>
              </div>
            </article>
          </section>
        </div>

        <!-- 底部固定输入区 -->
        <footer class="sq-input-area">
          <!-- 9 大可滚动主题快捷条 -->
          <div class="sq-topic-bar">
            <span class="sq-topic-caption">可查询主题</span>
            <button
              type="button"
              class="sq-topic-nav"
              :class="{ 'no-overflow': !hasTopicOverflow }"
              :disabled="!canTopicPrev"
              aria-label="向左滚动主题"
              @click="scrollTopics(-1)"
            >
              <i class="ri-arrow-left-s-line" />
            </button>

            <div
              ref="topicTrackRef"
              class="sq-topic-track"
              @scroll.passive="updateTopicScrollState"
            >
              <button
                v-for="theme in overview.themes"
                :key="theme.id"
                type="button"
                class="sq-topic-chip"
                :disabled="waiting"
                :title="theme.prompt"
                @click="submitQuestion(theme.prompt)"
              >
                <i :class="resolveThemeIcon(theme.id, theme.label, theme.icon)" />
                <span>{{ theme.label }}</span>
              </button>
            </div>

            <button
              type="button"
              class="sq-topic-nav"
              :class="{ 'no-overflow': !hasTopicOverflow }"
              :disabled="!canTopicNext"
              aria-label="向右滚动主题"
              @click="scrollTopics(1)"
            >
              <i class="ri-arrow-right-s-line" />
            </button>
          </div>

          <!-- 多行输入盒 -->
          <div class="sq-composer">
            <textarea
              ref="textareaRef"
              v-model="draft"
              rows="2"
              maxlength="240"
              placeholder="例如：本月在矫概况和各区在矫排名，或查某人近一个月的日常定位打卡明细"
              @keydown="handleComposerKeydown"
            />
            <div class="sq-compose-foot">
              <span>可按「对象 + 时间 + 业务主题」提问　·　Shift + Enter 换行</span>
              <div class="sq-compose-actions">
                <span class="sq-char-count">{{ draft.length }}/240</span>
                <button
                  v-if="waiting"
                  type="button"
                  class="sq-stop-btn"
                  @click="abortCurrentStream"
                >
                  <i class="ri-stop-circle-line" />
                  <span>停止</span>
                </button>
                <button
                  type="button"
                  class="sq-send"
                  :disabled="waiting || !draft.trim()"
                  @click="submitQuestion()"
                >
                  <span>{{ waiting ? '回答中' : '发送' }}</span>
                  <i class="ri-send-plane-fill" />
                </button>
              </div>
            </div>
          </div>

          <p class="sq-disclaimer">
            结果基于业务只读库实时统计，仅作辅助分析参考，正式数据请以业务台账为准
          </p>
        </footer>
      </main>
    </div>

    <!-- 历史记录管理 / 重命名 / 删除原生弹窗 -->
    <dialog
      ref="recordsDialogRef"
      class="sq-records-dialog"
      :class="{ 'is-manage': recordsView === 'manage' }"
      @close="onRecordsDialogClose"
      @click="onRecordsDialogBackdropClick"
    >
      <div class="sq-records-inner">
        <!-- 1. 批量管理视图 -->
        <template v-if="recordsView === 'manage'">
          <div class="sq-records-head">
            <h3>管理历史记录</h3>
            <button type="button" class="sq-close" aria-label="关闭" @click="closeRecordsDialog(true)">
              ×
            </button>
          </div>
          <div class="sq-records-toolbar">共 {{ sessions.length }} 条历史记录</div>
          <div class="sq-records-scroll">
            <div v-if="!sessions.length" class="sq-history-empty" style="padding: 36px 12px;">
              暂无历史对话记录
            </div>
            <ul v-else class="sq-records-list">
              <li
                v-for="s in sessions"
                :key="s.id"
                :class="{ 'is-checked': selectedSessionIds.includes(s.id) }"
              >
                <input
                  type="checkbox"
                  :checked="selectedSessionIds.includes(s.id)"
                  :aria-label="`选择 ${s.title}`"
                  @change="toggleSelectOne(s.id)"
                />
                <button
                  type="button"
                  class="sq-record-title-btn"
                  @click="
                    () => {
                      closeRecordsDialog(true)
                      void selectSession(s.id)
                    }
                  "
                >
                  <strong>{{ s.title }}</strong>
                  <small>{{ formatShanghaiTime(s.updated_at) }}</small>
                </button>
                <div class="sq-record-row-actions">
                  <button
                    type="button"
                    class="sq-text-btn"
                    @click="openRecordsDialog('rename', s, true)"
                  >
                    重命名
                  </button>
                  <button
                    type="button"
                    class="sq-text-btn is-danger"
                    @click="openRecordsDialog('delete', s, true)"
                  >
                    删除
                  </button>
                </div>
              </li>
            </ul>
          </div>
          <div class="sq-records-footer">
            <label class="sq-check-all">
              <input
                ref="checkAllRef"
                type="checkbox"
                :checked="allSelected"
                :disabled="!sessions.length"
                @change="toggleSelectAll"
              />
              <span>全选（已选 {{ selectedSessionIds.length }} 条）</span>
            </label>
            <div class="sq-dialog-actions">
              <button type="button" class="sq-btn" @click="closeRecordsDialog(true)">取消</button>
              <button
                type="button"
                class="sq-btn sq-delete-confirm"
                :disabled="!selectedSessionIds.length"
                @click="openRecordsDialog('batch-delete', null, true)"
              >
                批量删除
              </button>
            </div>
          </div>
        </template>

        <!-- 2. 重命名视图 -->
        <template v-else-if="recordsView === 'rename'">
          <div class="sq-records-head">
            <h3>重命名历史记录</h3>
            <button type="button" class="sq-close" aria-label="关闭" @click="closeRecordsDialog()">
              ×
            </button>
          </div>
          <form class="sq-records-form" @submit.prevent="submitRename">
            <label>
              <span>对话名称</span>
              <input
                ref="renameInputRef"
                v-model="renameValue"
                type="text"
                maxlength="60"
                placeholder="请输入对话名称（最多 60 字）"
              />
            </label>
            <div class="sq-dialog-actions">
              <button type="button" class="sq-btn" @click="closeRecordsDialog()">取消</button>
              <button
                type="submit"
                class="sq-btn is-primary"
                :disabled="!renameValue.trim() || recordsBusy"
              >
                保存
              </button>
            </div>
          </form>
        </template>

        <!-- 3. 单条删除确认视图 -->
        <template v-else-if="recordsView === 'delete'">
          <div class="sq-records-head">
            <h3>删除历史记录</h3>
            <button type="button" class="sq-close" aria-label="关闭" @click="closeRecordsDialog()">
              ×
            </button>
          </div>
          <p class="sq-confirm-copy">
            确认删除「{{ targetSession?.title }}」？这条对话和其中的问答将一并删除。
          </p>
          <div class="sq-records-footer">
            <div class="sq-dialog-actions">
              <button
                ref="deleteCancelBtnRef"
                type="button"
                class="sq-btn"
                @click="closeRecordsDialog()"
              >
                取消
              </button>
              <button
                type="button"
                class="sq-btn sq-delete-confirm"
                :disabled="recordsBusy"
                @click="confirmSingleDelete"
              >
                确认删除
              </button>
            </div>
          </div>
        </template>

        <!-- 4. 批量删除确认视图 -->
        <template v-else-if="recordsView === 'batch-delete'">
          <div class="sq-records-head">
            <h3>批量删除历史记录</h3>
            <button type="button" class="sq-close" aria-label="关闭" @click="closeRecordsDialog()">
              ×
            </button>
          </div>
          <p class="sq-confirm-copy">
            确认删除选中的 {{ selectedSessionIds.length }} 条历史记录？这些对话及问答将一并删除。
          </p>
          <div class="sq-records-footer">
            <div class="sq-dialog-actions">
              <button
                ref="deleteCancelBtnRef"
                type="button"
                class="sq-btn"
                @click="closeRecordsDialog()"
              >
                取消
              </button>
              <button
                type="button"
                class="sq-btn sq-delete-confirm"
                :disabled="recordsBusy"
                @click="confirmBatchDelete"
              >
                确认删除
              </button>
            </div>
          </div>
        </template>
      </div>
    </dialog>

    <!-- 搜索历史原生弹窗 -->
    <dialog
      ref="searchDialogRef"
      class="sq-search-dialog"
      @close="onSearchDialogClose"
      @click="onSearchDialogBackdropClick"
      @keydown="onSearchKeydown"
    >
      <div class="sq-search-inner">
        <div class="sq-search-header">
          <div class="sq-search-field">
            <i class="ri-search-line" aria-hidden="true" />
            <input
              ref="searchInputRef"
              v-model="searchQuery"
              type="search"
              placeholder="搜索对话标题或提问内容"
              aria-label="搜索历史记录"
            />
          </div>
          <button
            type="button"
            class="sq-close"
            aria-label="关闭搜索"
            @click="closeSearchDialog"
          >
            <i class="ri-close-line" />
          </button>
        </div>

        <div class="sq-search-tabs" role="group" aria-label="搜索范围">
          <button
            type="button"
            :aria-pressed="searchScope === 'all'"
            @click="searchScope = 'all'"
          >
            全部
          </button>
          <button
            type="button"
            :aria-pressed="searchScope === 'title'"
            @click="searchScope = 'title'"
          >
            对话标题
          </button>
          <button
            type="button"
            :aria-pressed="searchScope === 'content'"
            @click="searchScope = 'content'"
          >
            提问内容
          </button>
        </div>

        <div class="sq-search-caption">
          <template v-if="searchQuery.trim()">
            搜索结果 · {{ searchResults.length }} 条{{ searchLoading ? '（检索中...）' : '' }}
          </template>
          <template v-else>最近对话</template>
        </div>

        <ul class="sq-search-results">
          <li v-if="!searchResults.length" class="sq-history-empty" style="padding: 28px 12px;">
            未找到匹配的历史对话
          </li>
          <li v-for="(item, idx) in searchResults" :key="item.id">
            <button
              type="button"
              class="sq-search-result"
              :class="{ 'is-highlighted': idx === highlightedIndex }"
              @mouseenter="highlightedIndex = idx"
              @click="
                () => {
                  closeSearchDialog()
                  void selectSession(item.id)
                }
              "
            >
              <i class="ri-chat-3-line" aria-hidden="true" />
              <span class="sq-search-result-copy">
                <strong>{{ item.title }}</strong>
                <small v-if="item.preview && item.preview !== item.title">{{ item.preview }}</small>
              </span>
              <time :datetime="item.updated_at">{{ formatShanghaiTime(item.updated_at) }}</time>
            </button>
          </li>
        </ul>

        <div class="sq-search-footer">
          <span><kbd>Esc</kbd>退出</span>
          <span><kbd>↑</kbd><kbd>↓</kbd>移动</span>
          <span><kbd>Enter</kbd>打开对话</span>
        </div>
      </div>
    </dialog>
  </div>
</template>
