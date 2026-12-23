export type DataStatus = 'live' | 'partial' | 'pending_source'

export interface HealthResponse {
  status: string
  db_connected: boolean
  llm_configured: boolean
  debug_trace_allowed: boolean
  datasource: string
  data_as_of: string
}

export interface OverviewKpiItem {
  id: string
  label: string
  value: string | number
  unit?: string
  prompt: string
  data_status?: DataStatus
  icon?: string
}

export interface ThemeShortcutItem {
  id: string
  label: string
  prompt: string
  data_status?: DataStatus
  icon?: string
}

export interface IndicatorOptionItem {
  code: string
  label: string
}

export interface IndicatorGroup {
  group: string
  items: IndicatorOptionItem[]
}

export interface OverviewResponse {
  title: string
  greeting: string
  description: string
  subtitle: string
  data_as_of: string
  kpis: OverviewKpiItem[]
  themes: ThemeShortcutItem[]
  indicator_groups: IndicatorGroup[]
}

export interface SessionSummary {
  id: string
  title: string
  created_at: string
  updated_at: string
  message_count: number
  preview?: string
}

export interface SessionContext {
  org_name?: string | null
  time_range?: {
    start_date?: string | null
    end_date?: string | null
    label?: string | null
  } | string | null
  person_name?: string | null
  [key: string]: unknown
}

export type TraceStatus = 'running' | 'done' | 'repaired' | 'skipped' | 'error'

export interface ProbedValueItem {
  category: string
  query: string
  matched: string[]
}

export interface SqlCandidateItem {
  label: string
  strategy: string
  sql: string
  status: 'ok' | 'error'
  row_count: number
  duration_ms: number
  error?: string | null
  reasoning_content?: string
}

export interface TraceDetail {
  rewritten_question?: string
  route?: string
  tables?: string[]
  terms?: string[]
  sql?: string
  reasoning?: string
  reasoning_content?: string
  complexity?: 'simple' | 'complex'
  probed_values?: ProbedValueItem[]
  fewshot_titles?: string[]
  join_paths?: string[]
  candidates?: SqlCandidateItem[]
  winner?: string
  judge_reason?: string
  guard_checks?: Array<string | { name?: string; passed?: boolean; message?: string }>
  row_count?: number
  error?: string
  [key: string]: unknown
}

export interface TraceStep {
  step: string
  title: string
  status: TraceStatus
  duration_ms?: number
  detail?: TraceDetail
}

export interface DistributionItem {
  name: string
  value: number
  percent: number
  unit?: string
}

export interface KpiGridItem {
  label: string
  value: string | number
  unit?: string
  tone?: 'default' | 'success' | 'warning' | 'danger' | string
  icon?: string
}

export interface KpiGridBlock {
  type: 'kpi_grid'
  title?: string
  columns?: number
  items: KpiGridItem[]
}

export interface DonutBlockData {
  type: 'donut'
  title?: string
  center_label?: string
  center_value: string | number
  unit?: string
  items: DistributionItem[]
}

export interface BarsBlockData {
  type: 'bars'
  title?: string
  unit?: string
  items: DistributionItem[]
}

export interface EChartsSeriesPoint {
  name: string
  value: number
}

export interface EChartsSeriesItem {
  name: string
  data: Array<EChartsSeriesPoint | number>
}

export type EChartsChartType = 'bar' | 'horizontal_bar' | 'grouped_bar' | 'line' | 'pie' | 'donut'

export interface EChartsBlockData {
  type: 'echarts'
  title?: string
  chart_type: EChartsChartType
  x_field?: string
  y_field?: string
  unit?: string
  series: EChartsSeriesItem[]
}

export interface TableColumn {
  key: string
  label: string
  align?: 'left' | 'center' | 'right'
  render?: 'pill' | 'text' | string
}

export interface TableBlockData {
  type: 'table'
  title?: string
  columns: TableColumn[]
  rows: Array<Record<string, unknown>>
}

export interface IndicatorSelectorBlockData {
  type: 'indicator_selector'
  title?: string
  selected_code: string
  groups: IndicatorGroup[]
  sample_note?: string
  data_status?: DataStatus
  unit?: string
  items: DistributionItem[]
}

export interface AccordionField {
  label: string
  value: string | number | null | undefined
}

export interface AccordionItem {
  header: string
  badge?: string
  badge_tone?: 'default' | 'success' | 'warning' | 'danger' | string
  fields: AccordionField[]
}

export interface AccordionBlockData {
  type: 'accordion'
  title?: string
  items: AccordionItem[]
}

export type ResultBlock =
  | KpiGridBlock
  | DonutBlockData
  | BarsBlockData
  | EChartsBlockData
  | TableBlockData
  | IndicatorSelectorBlockData
  | AccordionBlockData

export interface DisambiguationOption {
  label: string
  prompt: string
}

export interface ResultCardPayload {
  title: string
  scope_note?: string | null
  summary?: string | null
  meta?: string[]
  data_status?: DataStatus
  notice?: string | null
  disambiguation_options?: DisambiguationOption[]
  blocks?: ResultBlock[]
  suggestions?: string[]
}

export interface PersistedMessage {
  id: string
  role: 'user' | 'assistant'
  content?: string
  question?: string
  created_at?: string
  card?: ResultCardPayload | null
  traces?: TraceStep[] | null
}

export interface SessionDetail {
  id: string
  title: string
  created_at: string
  updated_at: string
  context?: SessionContext
  messages: PersistedMessage[]
}

export interface IndicatorDistributionResponse {
  code: string
  label: string
  data_status?: DataStatus
  sample_note?: string
  items: DistributionItem[]
}

export interface OrgContext {
  org_level: 'city' | 'district' | 'office' | string
  org_code: string | null
  org_name: string | null
}

export interface ChatStreamRequest {
  session_id: string | null
  question: string
  debug_trace: boolean
  org_context: OrgContext
}

export interface SseMetaEvent {
  type: 'meta'
  session_id: string
  session_title?: string
  message_id: string
  debug_trace: boolean
}

export interface SseStageEvent {
  type: 'stage'
  stage:
    | 'thinking'
    | 'routing'
    | 'retrieving'
    | 'generating_sql'
    | 'validating_sql'
    | 'executing_sql'
    | 'repairing_sql'
    | 'rendering'
    | string
  label: string
}

export interface SseTraceEvent {
  type: 'trace'
  step: string
  title: string
  status: TraceStatus
  duration_ms?: number
  detail?: TraceDetail
}

export interface SseDeltaEvent {
  type: 'delta'
  text: string
}

export interface SseCardEvent {
  type: 'card'
  card: ResultCardPayload
}

export interface SseErrorEvent {
  type: 'error'
  code?: string
  message: string
}

export interface SseDoneEvent {
  type: 'done'
  message_id?: string
  context?: SessionContext
}

export type ChatSseEvent =
  | SseMetaEvent
  | SseStageEvent
  | SseTraceEvent
  | SseDeltaEvent
  | SseCardEvent
  | SseErrorEvent
  | SseDoneEvent

export type AssistantPhase = 'thinking' | 'streaming' | 'done' | 'error'

export interface ChatTurn {
  id: string
  question: string
  createdAt?: string
  phase: AssistantPhase
  stageLabel: string
  streamingTitle: string
  streamingText: string
  card: ResultCardPayload | null
  traces: TraceStep[]
  errorMessage: string | null
  debugTraceActive: boolean
}
