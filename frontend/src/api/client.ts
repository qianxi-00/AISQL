import type {
  ChatSseEvent,
  ChatStreamRequest,
  HealthResponse,
  IndicatorDistributionResponse,
  OverviewResponse,
  SessionDetail,
  SessionSummary,
} from '@/types/api'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

function apiUrl(path: string): string {
  return `${API_BASE}${path}`
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...(init?.headers || {}),
    },
  })

  if (!response.ok) {
    let detail = `请求失败 (${response.status})`
    try {
      const payload = await response.json()
      if (payload?.detail) {
        detail = typeof payload.detail === 'string' ? payload.detail : JSON.stringify(payload.detail)
      } else if (payload?.message) {
        detail = String(payload.message)
      }
    } catch {
      const text = await response.text().catch(() => '')
      if (text) detail = text.slice(0, 200)
    }
    throw new Error(detail)
  }

  if (response.status === 204) {
    return undefined as T
  }

  return (await response.json()) as T
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/v1/health')
}

export function fetchOverview(): Promise<OverviewResponse> {
  return requestJson<OverviewResponse>('/api/v1/overview')
}

export function fetchSessions(params?: {
  q?: string
  scope?: 'all' | 'title' | 'content'
}): Promise<{ items: SessionSummary[] }> {
  const search = new URLSearchParams()
  if (params?.q) search.set('q', params.q)
  if (params?.scope) search.set('scope', params.scope)
  const qs = search.toString()
  return requestJson<{ items: SessionSummary[] }>(`/api/v1/sessions${qs ? `?${qs}` : ''}`)
}

export function createSession(title?: string): Promise<SessionDetail> {
  return requestJson<SessionDetail>('/api/v1/sessions', {
    method: 'POST',
    body: JSON.stringify(title ? { title } : {}),
  })
}

export function fetchSessionDetail(sessionId: string): Promise<SessionDetail> {
  return requestJson<SessionDetail>(`/api/v1/sessions/${encodeURIComponent(sessionId)}`)
}

export function renameSession(sessionId: string, title: string): Promise<SessionSummary> {
  return requestJson<SessionSummary>(`/api/v1/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'PATCH',
    body: JSON.stringify({ title }),
  })
}

export function deleteSession(sessionId: string): Promise<void> {
  return requestJson<void>(`/api/v1/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
  })
}

export function batchDeleteSessions(ids: string[]): Promise<{ deleted_count: number }> {
  return requestJson<{ deleted_count: number }>('/api/v1/sessions/batch-delete', {
    method: 'POST',
    body: JSON.stringify({ ids }),
  })
}

export function fetchIndicatorDistribution(params: {
  code: string
  org_name?: string | null
  start_date?: string | null
  end_date?: string | null
}): Promise<IndicatorDistributionResponse> {
  const search = new URLSearchParams()
  search.set('code', params.code)
  if (params.org_name) search.set('org_name', params.org_name)
  if (params.start_date) search.set('start_date', params.start_date)
  if (params.end_date) search.set('end_date', params.end_date)
  return requestJson<IndicatorDistributionResponse>(`/api/v1/themes/indicator?${search.toString()}`)
}

/**
 * 消费 POST /api/v1/chat/stream 的 SSE 事件流。
 * 支持 UTF-8 分片边界安全解码、CRLF/LF 换行解析及 AbortSignal 中断。
 */
export async function streamChat(
  payload: ChatStreamRequest,
  onEvent: (event: ChatSseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(apiUrl('/api/v1/chat/stream'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(payload),
    signal,
  })

  if (!response.ok) {
    let message = `问数服务响应异常 (${response.status})`
    try {
      const errJson = await response.json()
      if (errJson?.detail) message = String(errJson.detail)
      else if (errJson?.message) message = String(errJson.message)
    } catch {
      const txt = await response.text().catch(() => '')
      if (txt) message = txt.slice(0, 200)
    }
    throw new Error(message)
  }

  if (!response.body) {
    throw new Error('当前浏览器不支持流式响应读取')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  const processBlock = (rawBlock: string) => {
    const lines = rawBlock.split(/\r?\n/)
    const dataLines: string[] = []
    for (const line of lines) {
      if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart())
      }
    }
    if (!dataLines.length) return
    const jsonStr = dataLines.join('\n').trim()
    if (!jsonStr || jsonStr === '[DONE]') return
    try {
      const parsed = JSON.parse(jsonStr) as ChatSseEvent
      if (parsed && typeof parsed.type === 'string') {
        onEvent(parsed)
      }
    } catch {
      // 忽略单帧不可解析的心跳/注释内容
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop() ?? ''
      for (const block of blocks) {
        if (block.trim()) processBlock(block)
      }
    }
    buffer += decoder.decode()
    if (buffer.trim()) {
      processBlock(buffer)
    }
  } finally {
    reader.releaseLock()
  }
}
