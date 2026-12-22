# AISQL API & SSE 契约规范（v1）

前后端统一遵循本契约。前端开发期通过 Vite 代理 `/api` 至后端（默认 `http://127.0.0.1:8100`），生产部署通过 Nginx 同源反代 `/api`。

## 1. 健康检查

`GET /api/v1/health`

```json
{
  "status": "ok",
  "db_connected": true,
  "llm_configured": false,
  "debug_trace_allowed": true,
  "datasource": "gz_correction",
  "data_as_of": "2026-12-22"
}
```

## 2. 欢迎页概览与主题元信息

`GET /api/v1/overview`

```json
{
  "title": "社区矫正数据助手",
  "greeting": "你好，我是 智能问数 助手",
  "description": "支持查询在矫人数、人员画像、日常定位与监管、收解矫变更等数据；提问可带姓名、区划或日期。",
  "subtitle": "广州社区矫正数据概览 · 广州市司法局",
  "data_as_of": "2026-12-22",
  "kpis": [
    {
      "id": "in_correction",
      "label": "当前在矫人数",
      "value": "87",
      "unit": "人",
      "prompt": "本月在矫概况和各区在矫排名",
      "data_status": "live"
    }
  ],
  "themes": [
    {
      "id": "overview",
      "label": "在矫概览",
      "prompt": "本月在矫概况和各区在矫排名",
      "data_status": "live"
    }
  ],
  "indicator_groups": [
    {
      "group": "一、基础人口特征",
      "items": [{ "code": "ind_01", "label": "1. 年龄" }]
    }
  ]
}
```

`data_status` 枚举：`live`（真实业务库实时查询）| `partial`（部分字段来自真实库）| `pending_source`（当前测试库缺表/空表，等待产品确认数据源）。

## 3. 历史会话管理

- `GET /api/v1/sessions?q=&scope=all`（`scope`: `all | title | content`）
  - 返回：`{ "items": [{ "id": "s_...", "title": "...", "created_at": "...", "updated_at": "...", "message_count": 2, "preview": "..." }] }`
- `POST /api/v1/sessions`
  - 请求：`{ "title": "新对话" }`（可选）
  - 返回：`{ "id": "s_...", "title": "新对话", "created_at": "...", "updated_at": "...", "context": {}, "messages": [] }`
- `GET /api/v1/sessions/{session_id}`
  - 返回单会话详情与完整 `messages`（每条 assistant 消息包含持久化的 `card` 与测试态 `traces`）。
- `PATCH /api/v1/sessions/{session_id}`
  - 请求：`{ "title": "新标题" }`
- `DELETE /api/v1/sessions/{session_id}`
- `POST /api/v1/sessions/batch-delete`
  - 请求：`{ "ids": ["s_1", "s_2"] }`
  - 返回：`{ "deleted_count": 2 }`

## 4. 指标分布下拉切换

`GET /api/v1/themes/indicator?code=ind_02&org_name=&start_date=&end_date=`

返回单张指标分布更新数据：
```json
{
  "code": "ind_02",
  "label": "2. 文化程度",
  "data_status": "live",
  "sample_note": "样本 87 人（实时库）",
  "items": [{ "name": "高中/中专", "value": 28, "percent": 32.2 }]
}
```

## 5. 流式问答（SSE）

`POST /api/v1/chat/stream`（`Content-Type: application/json`，响应 `text/event-stream`）

请求体：
```json
{
  "session_id": null,
  "question": "本月在矫概况和各区在矫排名",
  "debug_trace": true,
  "org_context": {
    "org_level": "city",
    "org_code": null,
    "org_name": null
  }
}
```

SSE 帧格式：每条消息为 `data: <JSON>\n\n`：

| `type` | 说明 | 核心字段 |
|---|---|---|
| `meta` | 首包元数据 | `session_id`, `session_title`, `message_id`, `debug_trace`（服务端最终生效开关） |
| `stage` | 前端思考/加载状态文案 | `stage`（`thinking`/`routing`/`retrieving`/`generating_sql`/`validating_sql`/`executing_sql`/`repairing_sql`/`rendering`）, `label` |
| `trace` | **透明流水线步骤**（仅当服务端 `DEBUG_TRACE=true` 且请求 `debug_trace=true` 时下发；生产模式彻底屏蔽） | `step`, `title`, `status`（`running`/`done`/`repaired`/`skipped`/`error`）, `duration_ms`, `detail`（含 `rewritten_question`, `route`, `tables`, `terms`, `sql`, `reasoning`, `guard_checks`, `row_count`, `error`） |
| `delta` | 流式摘要文本分片 | `text` |
| `card` | 结构化复合结果卡片 | `card`（见下节 `ResultCardPayload`） |
| `error` | 错误事件 | `code`, `message` |
| `done` | 流结束事件 | `message_id`, `context`（`org_name`, `time_range`, `person_name`） |

## 6. `ResultCardPayload` 复合卡片协议

```json
{
  "title": "本月在矫概况和各区在矫排名",
  "scope_note": "统计口径说明文本...",
  "summary": "自然语言核心摘要...",
  "meta": ["广州市司法局", "2026-12-01 至 2026-12-22", "在矫业务台账"],
  "data_status": "live",
  "notice": null,
  "disambiguation_options": [
    { "label": "姓名（编号 · 所属区）", "prompt": "查询编号 xxx 的日常定位情况" }
  ],
  "blocks": [
    {
      "type": "kpi_grid",
      "title": "核心指标",
      "columns": 4,
      "items": [{ "label": "当前在矫", "value": "87", "unit": "人", "tone": "default" }]
    },
    {
      "type": "donut",
      "title": "矫正类别分布",
      "center_label": "总人数",
      "center_value": "87",
      "items": [{ "name": "缓刑", "value": 62, "percent": 71.3 }]
    },
    {
      "type": "bars",
      "title": "罪名分布 TOP 10",
      "items": [{ "name": "危险驾驶罪", "value": 18, "percent": 20.7 }]
    },
    {
      "type": "echarts",
      "title": "动态统计图表",
      "chart_type": "bar",
      "x_field": "label",
      "y_field": "value",
      "series": [{ "name": "人数", "data": [{ "name": "天河区", "value": 15 }] }]
    },
    {
      "type": "table",
      "title": "区局与司法所排名",
      "columns": [
        { "key": "org_area", "label": "区局", "align": "left" },
        { "key": "status", "label": "状态", "align": "center", "render": "pill" }
      ],
      "rows": [{ "org_area": "天河区", "status": "正常" }]
    },
    {
      "type": "indicator_selector",
      "title": "危险性评估指标分布",
      "selected_code": "ind_02",
      "groups": [{ "group": "一、基础人口特征", "items": [{ "code": "ind_01", "label": "1. 年龄" }] }],
      "sample_note": "样本说明",
      "items": [{ "name": "高中/中专", "value": 28, "percent": 32.2 }]
    },
    {
      "type": "accordion",
      "title": "方案/报告明细",
      "items": [
        {
          "header": "标题",
          "badge": "执行中",
          "badge_tone": "success",
          "fields": [{ "label": "生效日期", "value": "2026-06-01" }]
        }
      ]
    }
  ],
  "suggestions": ["那日常监管情况呢？", "查看各区定位异常统计"]
}
```
