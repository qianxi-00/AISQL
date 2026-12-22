<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import SmartQueryWorkspace from './SmartQueryWorkspace.vue'

const emit = defineEmits<{
  (e: 'back-standalone'): void
}>()

const launcherRef = ref<HTMLButtonElement | null>(null)
const shellDialogRef = ref<HTMLDialogElement | null>(null)
const dialogShown = ref(false)

/* ================= 悬浮球 Pointer Capture + 5px 死区 + 8px 视口钳位 ================= */
interface DragOrigin {
  id: number
  x: number
  y: number
  left: number
  top: number
}

const pos = ref<{ x: number; y: number } | null>(null)
let dragOrigin: DragOrigin | null = null
let moved = false
let opener: HTMLElement | null = null

const launchStyle = computed(() => {
  if (!pos.value) return undefined
  return {
    left: `${pos.value.x}px`,
    top: `${pos.value.y}px`,
    right: 'auto',
    bottom: 'auto',
  }
})

function clampPosition(x: number, y: number): { x: number; y: number } {
  const el = launcherRef.value
  const margin = 8
  const w = el?.offsetWidth ?? 128
  const h = el?.offsetHeight ?? 48
  const maxX = Math.max(margin, window.innerWidth - w - margin)
  const maxY = Math.max(margin, window.innerHeight - h - margin)
  return {
    x: Math.min(Math.max(margin, x), maxX),
    y: Math.min(Math.max(margin, y), maxY),
  }
}

function onPointerDown(e: PointerEvent) {
  if (e.button !== 0 || !launcherRef.value) return
  const rect = launcherRef.value.getBoundingClientRect()
  dragOrigin = {
    id: e.pointerId,
    x: e.clientX,
    y: e.clientY,
    left: rect.left,
    top: rect.top,
  }
  moved = false
  try {
    launcherRef.value.setPointerCapture(e.pointerId)
  } catch {
    // 兼容无指针捕获环境
  }
}

function onPointerMove(e: PointerEvent) {
  if (!dragOrigin || e.pointerId !== dragOrigin.id) return
  const dx = e.clientX - dragOrigin.x
  const dy = e.clientY - dragOrigin.y
  if (!moved && Math.hypot(dx, dy) > 5) {
    moved = true
  }
  if (moved) {
    pos.value = clampPosition(dragOrigin.left + dx, dragOrigin.top + dy)
  }
}

function onPointerUpOrCancel(e: PointerEvent) {
  if (!dragOrigin || e.pointerId !== dragOrigin.id) return
  try {
    launcherRef.value?.releasePointerCapture(e.pointerId)
  } catch {
    // 忽略
  }
  dragOrigin = null
}

function onWindowResize() {
  if (pos.value) {
    pos.value = clampPosition(pos.value.x, pos.value.y)
  }
}

function openWorkspace() {
  opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
  const dlg = shellDialogRef.value
  if (dlg && !dlg.open) {
    dlg.showModal()
  }
  dialogShown.value = true
}

function closeWorkspace() {
  const dlg = shellDialogRef.value
  if (dlg?.open) {
    dlg.close()
  }
}

function onDialogClose() {
  dialogShown.value = false
  if (opener) {
    opener.focus()
    opener = null
  }
}

function onLauncherClick(e: MouseEvent) {
  // 鼠标/触控刚发生拖动时吞掉本次 click；键盘回车 detail === 0 正常打开
  if (e.detail !== 0 && moved) {
    moved = false
    return
  }
  moved = false
  openWorkspace()
}

onMounted(() => {
  window.addEventListener('resize', onWindowResize)
})

onBeforeUnmount(() => {
  window.removeEventListener('resize', onWindowResize)
})
</script>

<template>
  <div class="sq-host-page">
    <header class="sq-host-topbar">
      <div class="sq-host-brand">
        <span class="sq-host-emblem" aria-hidden="true">
          <i class="ri-government-line" />
        </span>
        <h1>广东省社区矫正广州数据分中心</h1>
        <span>宿主嵌入演示态</span>
      </div>
      <button type="button" class="sq-host-back" @click="emit('back-standalone')">
        <i class="ri-fullscreen-line" />
        <span>返回全屏工作台</span>
      </button>
    </header>

    <main class="sq-host-content">
      <section class="sq-host-banner">
        <div>
          <h2>宿主业务系统嵌入效果演示</h2>
          <p>
            右下角为可自由拖动的「智能问数」悬浮球（支持 Pointer Capture、5px 拖拽死区与四边 8px 视口钳位）。点击悬浮球即可弹出全屏智能问数工作台；外部系统亦可通过一行
            <code>&lt;script src="/embed.js"&gt;</code> 无侵入接入。
          </p>
        </div>
        <button type="button" class="sq-btn is-primary" @click="openWorkspace">
          立即唤起智能问数
        </button>
      </section>

      <section class="sq-host-grid" aria-label="宿主门户示意卡片">
        <div class="sq-host-card">
          <span>业务应用模块</span>
          <strong>社区矫正监管</strong>
          <small>日常报到 · 定位预警 · 请假审批</small>
        </div>
        <div class="sq-host-card">
          <span>数据共享范围</span>
          <strong>市 / 区 / 司法所</strong>
          <small>支持按机构层级上下文隔离查询</small>
        </div>
        <div class="sq-host-card">
          <span>安全访问模式</span>
          <strong>只读库直连</strong>
          <small>AST 白名单护栏 + 行数上限保护</small>
        </div>
        <div class="sq-host-card">
          <span>集成方式</span>
          <strong>悬浮球 / iframe</strong>
          <small>兼容全屏独立部署与宿主弹窗嵌入</small>
        </div>
      </section>

      <section class="sq-host-panels">
        <div class="sq-host-panel">
          <h3><i class="ri-dashboard-3-line" style="color: #245ce6;" /> 分中心常用业务入口（示意）</h3>
          <ul class="sq-host-list">
            <li>
              <span>在矫对象动态台账与区划分布</span>
              <span class="sq-status" data-tone="正常">运行中</span>
            </li>
            <li>
              <span>收解矫、迁入迁出与执行地变更汇总</span>
              <span class="sq-status" data-tone="正常">运行中</span>
            </li>
            <li>
              <span>日常定位监控与越界预警处置工作台</span>
              <span class="sq-status" data-tone="超时">待核查</span>
            </li>
            <li>
              <span>教育学习、公益活动与电话报告统计</span>
              <span class="sq-status" data-tone="正常">运行中</span>
            </li>
          </ul>
        </div>

        <div class="sq-host-panel">
          <h3><i class="ri-code-s-slash-line" style="color: #245ce6;" /> 宿主系统一行嵌入示例</h3>
          <div class="sq-sql-box">
            <div class="sq-sql-head">
              <span>HTML 嵌入代码</span>
              <span>public/embed.js</span>
            </div>
            <pre class="sq-sql-code">&lt;script
  src="/embed.js"
  data-src="/"
  data-label="智能问数"
&gt;&lt;/script&gt;</pre>
          </div>
          <p style="font-size: 12px; color: #5d7090; line-height: 1.6;">
            提示：拖动右下角悬浮球超过 5px 不会误触发弹窗；调整浏览器窗口大小时悬浮球会自动钳位在视口安全区内。
          </p>
        </div>
      </section>
    </main>

    <!-- 右下角可拖动悬浮球 -->
    <button
      ref="launcherRef"
      type="button"
      class="sq-launch"
      :style="launchStyle"
      aria-label="智能问数（可拖动）"
      aria-haspopup="dialog"
      :aria-expanded="dialogShown"
      title="点击进入智能问数，也可按住拖动"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUpOrCancel"
      @pointercancel="onPointerUpOrCancel"
      @click="onLauncherClick"
    >
      <span class="sq-launch-logo" aria-hidden="true">
        <i class="ri-bar-chart-box-line" />
      </span>
      <span>智能问数</span>
    </button>

    <!-- 全屏原生弹窗 -->
    <dialog
      ref="shellDialogRef"
      class="sq-shell"
      aria-label="智能问数全屏弹窗"
      @close="onDialogClose"
    >
      <SmartQueryWorkspace v-if="dialogShown" mode="modal" @close="closeWorkspace" />
    </dialog>
  </div>
</template>
