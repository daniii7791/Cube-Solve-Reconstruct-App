import { api, h } from './api.js'

const SUGGESTIONS = 40 // evenly spaced frames offered per round
const ACCENT = '#4ea1ff'

/** Corner-bracket box, like a camera focus square. */
export function drawBracketBox(ctx, x0, y0, x1, y1, color = ACCENT, faint = false) {
  const w = x1 - x0, hgt = y1 - y0
  const len = Math.max(10, Math.min(w, hgt) * 0.18)
  ctx.save()
  ctx.strokeStyle = color
  ctx.globalAlpha = faint ? 0.35 : 1
  ctx.lineWidth = 1
  ctx.strokeRect(x0, y0, w, hgt)
  ctx.lineWidth = 4
  ctx.lineCap = 'round'
  const corner = (x, y, dx, dy) => {
    ctx.beginPath(); ctx.moveTo(x + dx * len, y); ctx.lineTo(x, y); ctx.lineTo(x, y + dy * len); ctx.stroke()
  }
  corner(x0, y0, 1, 1); corner(x1, y0, -1, 1); corner(x1, y1, -1, -1); corner(x0, y1, 1, -1)
  ctx.restore()
}

export async function labelView(root, id) {
  const meta = await api.solve(id)
  let labels = await api.labels(id)
  const model = await api.model()

  let frame = 0
  let box = null        // [x0, y0, x1, y1] normalised, or null
  let noCube = false
  let fromModel = false // box is a model suggestion, not yet confirmed
  let dirty = false
  let drag = null       // {mode: 'new'|'move'|'corner', ...}

  const img = new Image()
  const canvas = h('canvas', { class: 'label-canvas' })
  const ctx = canvas.getContext('2d')
  const title = h('div', { class: 'row wrap' })
  const hint = h('div', { class: 'hint' })
  const chips = h('div', { class: 'chips' })
  const slider = h('input', { type: 'range', min: 0, max: meta.frame_count - 1, value: 0, class: 'wide' })
  slider.addEventListener('input', () => go(Number(slider.value)))

  const round = (offset) => Array.from({ length: SUGGESTIONS }, (_, i) => Math.round(((i + offset) * meta.frame_count) / SUGGESTIONS))
  const suggestions = [...new Set([...round(0.5), ...round(1)])].filter((f) => f < meta.frame_count).sort((a, b) => a - b)
  const nextSuggestion = () => suggestions.find((f) => f > frame && !labels[f]) ?? suggestions.find((f) => !labels[f])

  function renderInfo() {
    const n = Object.keys(labels).length
    title.replaceChildren(
      h('a', { href: '#/' }, '← Solves'),
      h('strong', {}, `Frame ${frame} / ${meta.frame_count - 1}`),
      h('span', { class: 'muted' }, `${(frame / meta.fps).toFixed(2)} s`),
      labels[frame] ? h('span', { class: 'pill ok' }, labels[frame].box ? 'labelled' : 'no cube') : null,
      dirty ? h('span', { class: 'pill warn' }, 'unsaved') : null,
      h('span', { class: 'muted' }, `${n} labelled in this video`),
    )
    hint.textContent = noCube ? 'Marked: no cube in this frame. Enter to save.'
      : !box ? 'Drag to draw a box around the cube, or press N if there is no cube.'
        : 'Drag the square onto the cube and drag its corners to fit it. Enter to save and go to the next frame.'
    chips.replaceChildren(...suggestions.map((f) => h('button', {
      class: `chip ${labels[f] ? 'done' : ''} ${f === frame ? 'now' : ''}`,
      onClick: () => go(f),
    }, String(f))))
  }

  function draw() {
    if (!img.naturalWidth) return
    const w = canvas.clientWidth
    const s = w / img.naturalWidth
    const H = img.naturalHeight * s
    canvas.width = w * devicePixelRatio
    canvas.height = H * devicePixelRatio
    canvas.style.height = `${H}px`
    ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
    ctx.drawImage(img, 0, 0, w, H)
    if (noCube) {
      ctx.fillStyle = '#0008'; ctx.fillRect(0, 0, w, H)
      ctx.fillStyle = '#fff'; ctx.font = '20px system-ui'; ctx.fillText('No cube in frame', 16, 32)
      return
    }
    if (box) drawBracketBox(ctx, box[0] * w, box[1] * H, box[2] * w, box[3] * H, fromModel ? '#ffb547' : ACCENT)
  }

  /** Starting square for an unlabelled frame: the nearest labelled box, else a square in the middle. */
  function defaultBox() {
    const boxed = Object.entries(labels).filter(([, l]) => l.box).map(([f, l]) => [Math.abs(Number(f) - frame), l.box])
    if (boxed.length) return [...boxed.sort((a, b) => a[0] - b[0])[0][1]]
    const aspect = meta.width / meta.height // a square on screen is narrower in normalised x
    const side = 0.35
    return [0.5 - (side / aspect) / 2, 0.5 - side / 2, 0.5 + (side / aspect) / 2, 0.5 + side / 2]
  }

  async function go(f) {
    if (dirty && !fromModel && !confirm('Discard the unsaved box on this frame?')) return
    frame = Math.max(0, Math.min(meta.frame_count - 1, f))
    slider.value = frame
    const existing = labels[frame]
    noCube = existing ? existing.box === null : false
    box = existing ? (existing.box ? [...existing.box] : null) : defaultBox()
    fromModel = !existing // a starting square to adjust, like a model guess
    dirty = !existing
    renderInfo()
    img.src = api.frameUrl(id, frame)
    await img.decode().catch(() => {})
    draw()
    // Pre-fill unlabelled frames from the model, so labelling becomes checking.
    if (!existing && model.available) {
      try {
        const { detection } = await api.detect(id, frame)
        if (frame === Number(slider.value) && fromModel && !noCube && detection) {
          box = detection.box
          renderInfo(); draw()
        }
      } catch { /* no prediction */ }
    }
  }

  async function save() {
    if (!noCube && !box) { hint.textContent = 'Draw a box first, or press N if there is no cube.'; return false }
    labels[frame] = await api.putLabel(id, frame, noCube ? null : box)
    box = labels[frame].box
    fromModel = false
    dirty = false
    renderInfo(); draw()
    return true
  }

  // ---------------------------------------------------------------- mouse
  const toNorm = (e) => {
    const r = canvas.getBoundingClientRect()
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]
  }
  canvas.addEventListener('pointerdown', (e) => {
    if (noCube) return
    const [x, y] = toNorm(e)
    const r = canvas.getBoundingClientRect()
    canvas.setPointerCapture(e.pointerId)
    if (box) {
      const corners = [[0, 1], [2, 1], [2, 3], [0, 3]]
      const near = corners.find(([cx, cy]) => Math.hypot((box[cx] - x) * r.width, (box[cy] - y) * r.height) < 14)
      if (near) { drag = { mode: 'corner', cx: near[0], cy: near[1] }; return }
      if (x > box[0] && x < box[2] && y > box[1] && y < box[3]) { drag = { mode: 'move', x, y, start: [...box] }; return }
    }
    drag = { mode: 'new', x, y, prev: box }
    box = [x, y, x, y]
  })
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return
    const [x, y] = toNorm(e)
    if (drag.mode === 'new') box = [Math.min(drag.x, x), Math.min(drag.y, y), Math.max(drag.x, x), Math.max(drag.y, y)]
    else if (drag.mode === 'corner') { box[drag.cx] = x; box[drag.cy] = y }
    else {
      const dx = x - drag.x, dy = y - drag.y, s = drag.start
      const cdx = Math.min(1 - s[2], Math.max(-s[0], dx)), cdy = Math.min(1 - s[3], Math.max(-s[1], dy))
      box = [s[0] + cdx, s[1] + cdy, s[2] + cdx, s[3] + cdy]
    }
    fromModel = false
    dirty = true
    draw()
  })
  canvas.addEventListener('pointerup', () => {
    if (!drag) return
    if (box) box = [Math.min(box[0], box[2]), Math.min(box[1], box[3]), Math.max(box[0], box[2]), Math.max(box[1], box[3])]
    if (box && (box[2] - box[0] < 0.01 || box[3] - box[1] < 0.01)) box = drag.prev ?? null // a click, not a drag
    drag = null
    renderInfo(); draw()
  })

  // ---------------------------------------------------------------- keys
  const onKey = async (e) => {
    if (e.target instanceof HTMLInputElement && e.target.type !== 'range') return
    const step = e.shiftKey ? 10 : 1
    if (e.key === 'ArrowRight') { e.preventDefault(); go(frame + step) }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); go(frame - step) }
    else if (e.key === 'Enter') {
      e.preventDefault()
      if (await save()) { const n = nextSuggestion(); if (n !== undefined) go(n) }
    } else if (e.key === 'Backspace' || e.key.toLowerCase() === 'c') {
      e.preventDefault(); box = null; noCube = false; fromModel = false; dirty = true; renderInfo(); draw()
    } else if (e.key.toLowerCase() === 'n') {
      noCube = !noCube; dirty = true; renderInfo(); draw()
    } else if (e.key === ']') {
      const n = nextSuggestion(); if (n !== undefined) go(n)
    }
  }
  window.addEventListener('keydown', onKey)
  const onResize = () => draw()
  window.addEventListener('resize', onResize)

  root.append(
    title,
    h('div', { class: 'label-layout' },
      h('div', {}, canvas, slider, hint),
      h('aside', { class: 'panel small' },
        h('h3', {}, 'How to box the cube'),
        h('p', {}, 'Tight around the cube itself: every visible edge of the cube inside, fingers and background out as much as possible. Partly hidden cube: box where the cube is, including the hidden part you can infer.'),
        h('h3', {}, 'Keys'),
        h('ul', {},
          h('li', {}, h('kbd', {}, 'Enter'), ' save, next suggested frame'),
          h('li', {}, h('kbd', {}, '←'), h('kbd', {}, '→'), ' frame (Shift ×10)'),
          h('li', {}, h('kbd', {}, 'N'), ' no cube in frame'),
          h('li', {}, h('kbd', {}, '⌫'), ' clear the box'),
          h('li', {}, h('kbd', {}, ']'), ' skip to next suggestion'),
        ),
        model.available ? h('p', { class: 'muted' }, 'Model loaded: orange boxes are its guesses. Fix and press Enter.') : null,
      ),
    ),
    h('h3', {}, 'Suggested frames'),
    chips,
  )
  renderInfo()
  await go(nextSuggestion() ?? 0)

  return () => {
    window.removeEventListener('keydown', onKey)
    window.removeEventListener('resize', onResize)
  }
}
