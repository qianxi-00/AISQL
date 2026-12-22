<script setup lang="ts">
import { ref, watch } from 'vue'
import { fetchIndicatorDistribution } from '@/api/client'
import BarsBlock from './BarsBlock.vue'
import type { DataStatus, DistributionItem, IndicatorSelectorBlockData, SessionContext } from '@/types/api'

const props = defineProps<{
  block: IndicatorSelectorBlockData
  sessionContext?: SessionContext | null
}>()

const emit = defineEmits<{
  (
    e: 'indicator-change',
    payload: {
      code: string
      label: string
      data_status?: DataStatus
      sample_note?: string
    },
  ): void
}>()

const selectedCode = ref(props.block.selected_code)
const currentItems = ref<DistributionItem[]>(props.block.items || [])
const sampleNote = ref(props.block.sample_note || '')
const loading = ref(false)
const errorText = ref<string | null>(null)

function findOptionLabel(code: string): string {
  for (const group of props.block.groups || []) {
    const matched = group.items.find((item) => item.code === code)
    if (matched) return matched.label
  }
  return code
}

watch(
  () => props.block,
  (next) => {
    selectedCode.value = next.selected_code
    currentItems.value = next.items || []
    sampleNote.value = next.sample_note || ''
    errorText.value = null
  },
  { deep: true },
)

async function handleSelectChange() {
  loading.value = true
  errorText.value = null
  const fallbackLabel = findOptionLabel(selectedCode.value)
  emit('indicator-change', {
    code: selectedCode.value,
    label: fallbackLabel,
  })
  try {
    const tr = props.sessionContext?.time_range
    const startDate = typeof tr === 'object' && tr ? tr.start_date : undefined
    const endDate = typeof tr === 'object' && tr ? tr.end_date : undefined
    const res = await fetchIndicatorDistribution({
      code: selectedCode.value,
      org_name: props.sessionContext?.org_name || undefined,
      start_date: startDate || undefined,
      end_date: endDate || undefined,
    })
    currentItems.value = res.items || []
    if (res.sample_note) {
      sampleNote.value = res.sample_note
    }
    emit('indicator-change', {
      code: res.code || selectedCode.value,
      label: res.label || fallbackLabel,
      data_status: res.data_status,
      sample_note: res.sample_note,
    })
  } catch (err) {
    errorText.value = err instanceof Error ? err.message : '指标数据加载失败'
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <section class="sq-block">
    <h4 v-if="block.title">{{ block.title }}</h4>

    <div class="sq-indicator-bar">
      <label class="sq-indicator-label">
        <span>选择三级指标：</span>
        <select
          v-model="selectedCode"
          class="sq-select"
          :disabled="loading"
          @change="handleSelectChange"
        >
          <optgroup v-for="group in block.groups" :key="group.group" :label="group.group">
            <option v-for="item in group.items" :key="item.code" :value="item.code">
              {{ item.label }}
            </option>
          </optgroup>
        </select>
      </label>
      <span v-if="loading" class="sq-indicator-note">正在刷新指标分布...</span>
      <span v-else-if="sampleNote" class="sq-indicator-note">{{ sampleNote }}</span>
    </div>

    <div v-if="errorText" class="sq-notice">
      <i class="ri-error-warning-line" />
      <span>{{ errorText }}</span>
    </div>

    <BarsBlock
      :block="{
        type: 'bars',
        unit: block.unit || '人',
        items: currentItems,
      }"
    />
  </section>
</template>
