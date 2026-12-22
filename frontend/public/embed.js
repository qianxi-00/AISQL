/**
 * AISQL 独立轻量级悬浮球嵌入脚本
 * 用法（宿主页面一行挂载）：
 * <script src="/embed.js" data-src="http://<your-aisql-host>/" data-label="智能问数"></script>
 */
(function () {
  if (window.__AISQL_EMBED_MOUNTED__) return
  window.__AISQL_EMBED_MOUNTED__ = true

  var currentScript = document.currentScript
  var rawSrc =
    (currentScript && currentScript.getAttribute('data-src')) ||
    (window.location.origin + '/')
  var label = (currentScript && currentScript.getAttribute('data-label')) || '智能问数'
  var zIndex = Number((currentScript && currentScript.getAttribute('data-z-index')) || 1600)

  function buildEmbedUrl(base) {
    try {
      var u = new URL(base, window.location.href)
      if (!u.searchParams.has('embed')) {
        u.searchParams.set('embed', '1')
      }
      return u.toString()
    } catch (_) {
      return base.indexOf('?') >= 0 ? base + '&embed=1' : base + '?embed=1'
    }
  }

  var style = document.createElement('style')
  style.id = 'aisql-embed-style'
  style.textContent = [
    '.aisql-embed-launch{position:fixed;right:26px;bottom:28px;z-index:' + zIndex + ';',
    'display:inline-flex;align-items:center;gap:9px;padding:6px 13px 6px 6px;',
    'border:1px solid #cfddff;border-radius:27px;background:#ffffff;color:#1549a6;',
    'font:700 13px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;',
    'box-shadow:0 7px 24px #174eb73d;cursor:grab;touch-action:none;user-select:none;',
    'transition:box-shadow .16s ease,border-color .16s ease;}',
    '.aisql-embed-launch:hover{border-color:#719aff;box-shadow:0 10px 28px #174eb74d;}',
    '.aisql-embed-launch:active{cursor:grabbing;}',
    '.aisql-embed-launch:focus-visible{outline:2px solid #417bff;outline-offset:2px;}',
    '.aisql-embed-logo{width:35px;height:35px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;',
    'background:linear-gradient(135deg,#1764ff,#5e5df6);color:#fff;box-shadow:0 4px 12px #3459df33;flex-shrink:0;}',
    '.aisql-embed-dialog{width:100vw;height:100dvh;max-width:none;max-height:none;margin:0;padding:0;border:0;background:#fff;overflow:hidden;}',
    '.aisql-embed-dialog::backdrop{background:#18274455;}',
    '.aisql-embed-frame{width:100%;height:100%;border:0;display:block;background:#fff;}',
    '@media (max-width:590px){.aisql-embed-launch{right:13px;bottom:17px;}}',
  ].join('')
  document.head.appendChild(style)

  var btn = document.createElement('button')
  btn.type = 'button'
  btn.className = 'aisql-embed-launch'
  btn.setAttribute('aria-label', label + '（可拖动）')
  btn.setAttribute('aria-haspopup', 'dialog')
  btn.setAttribute('aria-expanded', 'false')
  btn.title = '点击进入' + label + '，也可按住拖动'
  btn.innerHTML =
    '<span class="aisql-embed-logo" aria-hidden="true">' +
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<rect x="3" y="3" width="18" height="18" rx="3"></rect>' +
    '<path d="M8 16v-4"></path><path d="M12 16V8"></path><path d="M16 16v-6"></path>' +
    '</svg></span><span>' + label + '</span>'

  var dialog = document.createElement('dialog')
  dialog.className = 'aisql-embed-dialog'
  dialog.setAttribute('aria-label', label)

  var iframe = document.createElement('iframe')
  iframe.className = 'aisql-embed-frame'
  iframe.title = label
  iframe.setAttribute('allow', 'clipboard-write')
  dialog.appendChild(iframe)

  var frameLoaded = false
  var opener = null
  var pointer = null
  var moved = false
  var pos = null

  function clamp(x, y) {
    var margin = 8
    var maxX = Math.max(margin, window.innerWidth - btn.offsetWidth - margin)
    var maxY = Math.max(margin, window.innerHeight - btn.offsetHeight - margin)
    return {
      x: Math.min(Math.max(margin, x), maxX),
      y: Math.min(Math.max(margin, y), maxY),
    }
  }

  function applyPos(next) {
    pos = next
    btn.style.left = next.x + 'px'
    btn.style.top = next.y + 'px'
    btn.style.right = 'auto'
    btn.style.bottom = 'auto'
  }

  btn.addEventListener('pointerdown', function (e) {
    if (e.button !== 0) return
    var rect = btn.getBoundingClientRect()
    pointer = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      left: rect.left,
      top: rect.top,
    }
    moved = false
    try {
      btn.setPointerCapture(e.pointerId)
    } catch (_) {}
  })

  btn.addEventListener('pointermove', function (e) {
    if (!pointer || e.pointerId !== pointer.id) return
    var dx = e.clientX - pointer.x
    var dy = e.clientY - pointer.y
    if (!moved && Math.hypot(dx, dy) > 5) {
      moved = true
    }
    if (moved) {
      applyPos(clamp(pointer.left + dx, pointer.top + dy))
    }
  })

  function endDrag(e) {
    if (!pointer || e.pointerId !== pointer.id) return
    try {
      btn.releasePointerCapture(e.pointerId)
    } catch (_) {}
    pointer = null
  }
  btn.addEventListener('pointerup', endDrag)
  btn.addEventListener('pointercancel', endDrag)

  window.addEventListener('resize', function () {
    if (pos) applyPos(clamp(pos.x, pos.y))
  })

  function openModal() {
    opener = document.activeElement
    if (!frameLoaded) {
      iframe.src = buildEmbedUrl(rawSrc)
      frameLoaded = true
    }
    if (typeof dialog.showModal === 'function') {
      if (!dialog.open) dialog.showModal()
    } else {
      dialog.setAttribute('open', 'open')
    }
    btn.setAttribute('aria-expanded', 'true')
  }

  function closeModal() {
    if (dialog.open && typeof dialog.close === 'function') {
      dialog.close()
    } else {
      dialog.removeAttribute('open')
    }
    btn.setAttribute('aria-expanded', 'false')
    if (opener && typeof opener.focus === 'function') {
      opener.focus()
    }
    opener = null
  }

  btn.addEventListener('click', function (e) {
    if (e.detail !== 0 && moved) {
      moved = false
      return
    }
    moved = false
    openModal()
  })

  dialog.addEventListener('close', function () {
    btn.setAttribute('aria-expanded', 'false')
    if (opener && typeof opener.focus === 'function') {
      opener.focus()
    }
    opener = null
  })

  window.addEventListener('message', function (event) {
    if (event.data && event.data.type === 'aisql-close') {
      closeModal()
    }
  })

  function mount() {
    document.body.appendChild(btn)
    document.body.appendChild(dialog)
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mount)
  } else {
    mount()
  }
})()
