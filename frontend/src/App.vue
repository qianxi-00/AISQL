<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import HostDemoShell from './components/HostDemoShell.vue'
import SmartQueryWorkspace from './components/SmartQueryWorkspace.vue'

function detectIframeEmbed(): boolean {
  const params = new URLSearchParams(window.location.search)
  return params.get('embed') === '1'
}

function detectHostDemoRoute(): boolean {
  const pathname = window.location.pathname.replace(/\/+$/, '')
  return pathname.endsWith('/embed-demo')
}

const isIframeEmbed = ref(detectIframeEmbed())
const showHostDemo = ref(!isIframeEmbed.value && detectHostDemoRoute())

function switchToHostDemo() {
  showHostDemo.value = true
  try {
    window.history.pushState({ view: 'embed-demo' }, '', '/embed-demo')
  } catch {
    // 忽略非同源历史记录限制
  }
}

function switchToStandalone() {
  showHostDemo.value = false
  try {
    window.history.pushState({ view: 'standalone' }, '', '/')
  } catch {
    // 忽略
  }
}

function onPopState() {
  isIframeEmbed.value = detectIframeEmbed()
  showHostDemo.value = !isIframeEmbed.value && detectHostDemoRoute()
}

onMounted(() => {
  window.addEventListener('popstate', onPopState)
})

onBeforeUnmount(() => {
  window.removeEventListener('popstate', onPopState)
})
</script>

<template>
  <HostDemoShell v-if="showHostDemo" @back-standalone="switchToStandalone" />
  <SmartQueryWorkspace
    v-else
    :mode="isIframeEmbed ? 'iframe' : 'standalone'"
    @switch-host-demo="switchToHostDemo"
  />
</template>
