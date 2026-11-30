import { api, h } from './api.js'
import { drawBracketBox } from './labeler.js'

// Run the box detector on frames spread across a solve and show them in a grid,
// so the model can be judged by eye. Frames you boxed yourself are skipped where
// possible, so these are frames the model never saw.
export async function previewView(root, id) {
  const meta = await api.solve(id)
  const labels = await api.labels(id)
  let cancelled = false

  const count = h('select', {}, ...[20, 40, 80].map((n) => h('option', { value: n, selected: n === 40 }, `${n} frames`)))
  const showMine = h('input', { type: 'checkbox' })
  const status = h('span', { class: 'muted small' })
  const grid = h('div', { class: 'preview-grid' })
  const runBtn = h('button', { class: 'primary', onClick: run }, 'Run again')

  root.append(
    h('div', { class: 'row wrap' },
      h('a', { href: '#/' }, '← Solves'),
      h('h2', {}, `Test the box detector · ${id}`),
    ),
    h('div', { class: 'panel' },
      h('div', { class: 'row wrap' },
        count, runBtn,
        h('label', {}, showMine, 'Also show my boxes (green) where I made one'),
        status,
      ),
      h('div', { class: 'muted small' },
        'Blue brackets = model. Number = confidence. Red tile = model found no cube. ',
        'Frames you boxed yourself are avoided, so these are new to the model.'),
    ),
    grid,
  )

  function pickFrames(n) {
    const total = meta.frame_count
    const out = []
    for (let i = 0; i < n; i++) {
      let f = Math.floor(((i + 0.5) / n) * total)
      // Nudge off frames that have a hand-made box.
      for (let d = 0; d < 15 && labels[String(f)]; d++) f = Math.min(total - 1, f + 3)
      out.push(f)
    }
    return [...new Set(out)]
  }

  function tile(frame) {
    const canvas = h('canvas', { class: 'preview-canvas' })
    const cap = h('div', { class: 'small muted' }, `frame ${frame} · ${(frame / meta.fps).toFixed(2)} s · …`)
    const el = h('div', { class: 'preview-tile' }, canvas, cap)
    return { el, canvas, cap, frame }
  }

  async function fill(t) {
    const img = new Image()
    img.src = api.frameUrl(id, t.frame)
    await img.decode()
    const scale = 360 / Math.max(img.width, img.height)
    t.canvas.width = Math.round(img.width * scale)
    t.canvas.height = Math.round(img.height * scale)
    const ctx = t.canvas.getContext('2d')
    ctx.drawImage(img, 0, 0, t.canvas.width, t.canvas.height)
    const W = t.canvas.width, H = t.canvas.height

    const mine = labels[String(t.frame)]?.box
    if (showMine.checked && mine) drawBracketBox(ctx, mine[0] * W, mine[1] * H, mine[2] * W, mine[3] * H, '#3ccf7a')

    const det = (await api.detect(id, t.frame)).detection
    if (!det) {
      t.el.classList.add('miss')
      t.cap.textContent = `frame ${t.frame} · ${(t.frame / meta.fps).toFixed(2)} s · no cube found`
      return null
    }
    const [x0, y0, x1, y1] = det.box
    drawBracketBox(ctx, x0 * W, y0 * H, x1 * W, y1 * H)
    ctx.font = 'bold 14px system-ui'
    ctx.fillStyle = '#4ea1ff'
    ctx.fillText(det.conf.toFixed(2), x0 * W + 4, Math.max(14, y0 * H - 6))
    if (det.conf < 0.5) t.el.classList.add('low')
    t.cap.textContent = `frame ${t.frame} · ${(t.frame / meta.fps).toFixed(2)} s · conf ${det.conf.toFixed(2)}`
    return det.conf
  }

  async function run() {
    const model = await api.model()
    if (!model.available) {
      status.textContent = 'No model trained yet.'
      return
    }
    runBtn.disabled = true
    const frames = pickFrames(Number(count.value))
    const tiles = frames.map(tile)
    grid.replaceChildren(...tiles.map((t) => t.el))
    let found = 0, missed = 0, low = 0
    for (const [i, t] of tiles.entries()) {
      if (cancelled) return
      status.textContent = `Running ${i + 1}/${tiles.length}…`
      try {
        const conf = await fill(t)
        if (conf == null) missed++
        else { found++; if (conf < 0.5) low++ }
      } catch (e) {
        t.cap.textContent = `frame ${t.frame}: ${e.message}`
      }
    }
    status.textContent = `Found the cube in ${found}/${tiles.length}` +
      (low ? ` (${low} with low confidence)` : '') + (missed ? ` · missed ${missed}` : '')
    runBtn.disabled = false
  }

  count.addEventListener('change', run)
  showMine.addEventListener('change', run)
  run()
  return () => { cancelled = true }
}
