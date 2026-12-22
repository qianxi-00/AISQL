import type { OverviewResponse } from '@/types/api'

/**
 * 原型 8 色图表调色板（循环取色 i % 8）
 */
export const SQ_PALETTE = [
  '#3268ef', // 1. 主蓝
  '#29a5e4', // 2. 天青蓝
  '#9c82f8', // 3. 紫罗兰
  '#f6a740', // 4. 琥珀橙
  '#43ae89', // 5. 翠绿
  '#df7699', // 6. 玫红
  '#72a1ad', // 7. 灰蓝青
  '#8090a7', // 8. 蓝灰
] as const

export const KPI_ICON_MAP: Record<string, string> = {
  in_correction: 'ri-group-line',
  current_in_correction: 'ri-group-line',
  monthly_added: 'ri-user-add-line',
  added: 'ri-user-add-line',
  monthly_reduced: 'ri-user-follow-line',
  reduced: 'ri-user-follow-line',
  location_alert: 'ri-map-pin-line',
  location_alerts: 'ri-map-pin-line',
  location_abnormal: 'ri-map-pin-line',
  risk_assessment: 'ri-shield-user-line',
  risk_assessments: 'ri-shield-user-line',
}

export const THEME_ICON_MAP: Record<string, string> = {
  overview: 'ri-pie-chart-line',
  intake_release: 'ri-exchange-line',
  status_change: 'ri-exchange-line',
  profile: 'ri-group-line',
  portrait: 'ri-group-line',
  supervision: 'ri-shield-check-line',
  daily_supervision: 'ri-shield-check-line',
  location: 'ri-map-pin-line',
  location_alert: 'ri-map-pin-line',
  investigation: 'ri-survey-line',
  plan: 'ri-file-list-3-line',
  correction_plan: 'ri-file-list-3-line',
  risk_assessment: 'ri-shield-user-line',
  risk: 'ri-shield-user-line',
  indicator: 'ri-bar-chart-grouped-line',
  indicators: 'ri-bar-chart-grouped-line',
}

export function resolveKpiIcon(id?: string, label?: string, fallbackIcon?: string): string {
  if (fallbackIcon) return fallbackIcon
  if (id && KPI_ICON_MAP[id]) return KPI_ICON_MAP[id]
  if (label) {
    if (label.includes('新增') || label.includes('入矫')) return 'ri-user-add-line'
    if (label.includes('减少') || label.includes('解矫')) return 'ri-user-follow-line'
    if (label.includes('定位') || label.includes('预警') || label.includes('越界')) return 'ri-map-pin-line'
    if (label.includes('风险') || label.includes('评估')) return 'ri-shield-user-line'
    if (label.includes('监管') || label.includes('教育')) return 'ri-shield-check-line'
    if (label.includes('方案')) return 'ri-file-list-3-line'
  }
  return 'ri-group-line'
}

export function resolveThemeIcon(id?: string, label?: string, fallbackIcon?: string): string {
  if (fallbackIcon) return fallbackIcon
  if (id && THEME_ICON_MAP[id]) return THEME_ICON_MAP[id]
  if (label) {
    if (label.includes('概览')) return 'ri-pie-chart-line'
    if (label.includes('收解矫') || label.includes('变更')) return 'ri-exchange-line'
    if (label.includes('画像')) return 'ri-group-line'
    if (label.includes('监管')) return 'ri-shield-check-line'
    if (label.includes('定位') || label.includes('预警')) return 'ri-map-pin-line'
    if (label.includes('调查')) return 'ri-survey-line'
    if (label.includes('方案')) return 'ri-file-list-3-line'
    if (label.includes('危险') || label.includes('风险')) return 'ri-shield-user-line'
    if (label.includes('指标')) return 'ri-bar-chart-grouped-line'
  }
  return 'ri-bar-chart-box-line'
}

export function formatNumberDisplay(value: string | number | null | undefined): string {
  if (value === null || value === undefined || value === '') return '--'
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value.toLocaleString('zh-CN') : String(value)
  }
  const trimmed = value.trim()
  if (/^-?\d+(\.\d+)?$/.test(trimmed)) {
    const num = Number(trimmed)
    if (Number.isFinite(num)) return num.toLocaleString('zh-CN')
  }
  return value
}

const ENUM_VALUE_ZH_MAP: Record<string, string> = {
  NORMAL_EXPIRE: '正常期满解矫',
  TRANSFER: '执行地变更移出',
  TERMINATE: '终止矫正',
  SUSPEND: '中止矫正',
  PASS: '达标',
  FAIL: '未达标',
  UNKNOWN: '未分类',
  NULL: '未填写',
  NONE: '未填写',
  N_A: '未填写',
}

const FIELD_ALIAS_ZH_MAP: Record<string, string> = {
  cnt: '数量',
  count: '数量',
  total: '总计',
  total_cnt: '总数量',
  person_cnt: '人数',
  pass_cnt: '达标数',
  fail_cnt: '未达标数',
  alert_cnt: '异常次数',
  apply_cnt: '申请次数',
  org_area: '区县',
  district_name: '区县',
  area_name: '区县',
  org_name: '机构名称',
  dept_name: '机构名称',
  office_name: '司法所',
  manage_level: '管理级别',
  risk_level: '风险等级',
  end_type: '结束类型',
  change_type: '变更类型',
  leave_type: '请假类型',
  leave_hours: '请假时长（小时）',
  duration: '时长',
  stat_month: '统计月份',
  month: '月份',
  stat_date: '统计日期',
  charge: '罪名',
  charge_name: '罪名',
  jzlb: '矫正类别',
  correction_type: '矫正类别',
  rate: '占比',
  percent: '占比',
  ratio: '占比',
  value: '数量',
  label: '类别',
  name: '名称',
  status: '状态',
}

const PURE_ENGLISH_IDENTIFIER = /^[A-Za-z][A-Za-z0-9_ -]*$/

/**
 * 前端展示级中文化兜底：
 * - 映射残留的英文枚举码（NORMAL_EXPIRE/TRANSFER/TERMINATE/SUSPEND 等）
 * - 映射残留的英文统计字段名（cnt/org_area/manage_level 等）
 * - 清理面向业务用户的 TOP N / KPI 字样
 */
export function localizeDisplayText(
  raw: string | number | null | undefined,
  fallbackIfPureEnglish?: string,
): string {
  if (raw === null || raw === undefined) return ''
  const str = String(raw).trim()
  if (!str) return ''

  const upperKey = str.toUpperCase().replace(/[^A-Z0-9]+/g, '_')
  if (ENUM_VALUE_ZH_MAP[upperKey]) {
    return ENUM_VALUE_ZH_MAP[upperKey]
  }

  const lowerKey = str.toLowerCase().replace(/\s+/g, '_')
  if (FIELD_ALIAS_ZH_MAP[lowerKey]) {
    return FIELD_ALIAS_ZH_MAP[lowerKey]
  }

  let result = str
    .replace(/\bTOP\s*(\d+)\b/gi, '前 $1 名')
    .replace(/\bKPI\b/g, '核心指标')

  if (/[\u4e00-\u9fff]/.test(result)) {
    result = result.replace(/([\u4e00-\u9fff])_([\u4e00-\u9fff]+)/g, '$1（$2）')
    return result
  }

  if (fallbackIfPureEnglish && PURE_ENGLISH_IDENTIFIER.test(result)) {
    return fallbackIfPureEnglish
  }

  return result
}

export function formatShanghaiTime(iso?: string): string {
  if (!iso) return ''
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return ''
  try {
    const formatter = new Intl.DateTimeFormat('zh-CN', {
      timeZone: 'Asia/Shanghai',
      month: 'numeric',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    })
    return formatter.format(date).replace(/\s+/g, ' ')
  } catch {
    const m = date.getMonth() + 1
    const d = date.getDate()
    const hh = String(date.getHours()).padStart(2, '0')
    const mm = String(date.getMinutes()).padStart(2, '0')
    return `${m}/${d} ${hh}:${mm}`
  }
}

export const FALLBACK_OVERVIEW: OverviewResponse = {
  title: '社区矫正数据助手',
  greeting: '你好，我是智能问数助手',
  description:
    '面向司法行政社区矫正场景。可以查询在矫人数、人员画像、日常定位与监管、矫正方案、危险性评估报告和指标分布。提问时可带上姓名、机构或日期。',
  subtitle: '广州社区矫正数据概览 · 广州市司法局',
  data_as_of: new Date().toISOString().slice(0, 10),
  kpis: [
    {
      id: 'in_correction',
      label: '当前在矫人数',
      value: '--',
      unit: '人',
      prompt: '本月在矫概况和各区在矫排名',
      data_status: 'live',
      icon: 'ri-group-line',
    },
    {
      id: 'monthly_added',
      label: '本月新增',
      value: '--',
      unit: '人',
      prompt: '本月新增在矫对象与增加来源',
      data_status: 'live',
      icon: 'ri-user-add-line',
    },
    {
      id: 'monthly_reduced',
      label: '本月减少',
      value: '--',
      unit: '人',
      prompt: '本月人员减少与执行地变更统计',
      data_status: 'live',
      icon: 'ri-user-follow-line',
    },
    {
      id: 'location_alert',
      label: '本月定位异常',
      value: '--',
      unit: '次',
      prompt: '本月定位预警概况',
      data_status: 'live',
      icon: 'ri-map-pin-line',
    },
    {
      id: 'risk_assessment',
      label: '本月危险性评估',
      value: '--',
      unit: '次',
      prompt: '本月危险性评估次数、风险等级和评估报告',
      data_status: 'pending_source',
      icon: 'ri-shield-user-line',
    },
  ],
  themes: [
    {
      id: 'overview',
      label: '在矫概览',
      prompt: '本月在矫概况和各区在矫排名',
      data_status: 'live',
      icon: 'ri-pie-chart-line',
    },
    {
      id: 'intake_release',
      label: '收解矫与执行地变更',
      prompt: '本季度收解矫、迁入迁出和减少原因',
      data_status: 'live',
      icon: 'ri-exchange-line',
    },
    {
      id: 'profile',
      label: '人员画像',
      prompt: '全市在矫对象矫正类别分布',
      data_status: 'live',
      icon: 'ri-group-line',
    },
    {
      id: 'supervision',
      label: '日常监管',
      prompt: '本月日常监管、教育活动和电话报告统计',
      data_status: 'live',
      icon: 'ri-shield-check-line',
    },
    {
      id: 'location',
      label: '定位与预警',
      prompt: '近一个月的日常定位情况和打卡明细',
      data_status: 'live',
      icon: 'ri-map-pin-line',
    },
    {
      id: 'investigation',
      label: '调查评估',
      prompt: '本月调查评估概况与委托来源',
      data_status: 'pending_source',
      icon: 'ri-survey-line',
    },
    {
      id: 'plan',
      label: '矫正方案',
      prompt: '查询在矫对象的矫正方案执行情况',
      data_status: 'pending_source',
      icon: 'ri-file-list-3-line',
    },
    {
      id: 'risk_assessment',
      label: '危险性评估',
      prompt: '本月危险性评估次数、风险等级和评估报告',
      data_status: 'pending_source',
      icon: 'ri-shield-user-line',
    },
    {
      id: 'indicators',
      label: '指标分布',
      prompt: '本月危险性评估指标：文化程度的数量和占比',
      data_status: 'partial',
      icon: 'ri-bar-chart-grouped-line',
    },
  ],
  indicator_groups: [],
}
