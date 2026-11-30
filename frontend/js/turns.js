import { api, h } from './api.js'

// Keyboard: a letter is the clockwise turn, Shift+letter the prime.
const FACE_KEYS = { KeyR: 'R', KeyU: 'U', KeyF: 'F', KeyL: 'L', KeyD: 'D', KeyB: 'B', KeyM: 'M', KeyE: 'E', KeyS: 'S', KeyX: 'x', KeyY: 'y', KeyZ: 'z' }
const SPEEDS = [0.1, 0.25, 0.5, 1]
const COLORS = ['white', 'yellow', 'green', 'blue', 'red', 'orange']
const OPPOSITE = { white: 'yellow', yellow: 'white', green: 'blue', blue: 'green', red: 'orange', orange: 'red' }

const parse = (m) => { const [, base, suf] = /^([A-Za-z])(2'|2|'|)$/.exec(m); return { base, suf } }
const fmt = (base, suf) => base + suf
function makeDouble(m) { const { base } = parse(m); return fmt(base, '2') }
function toggleWide(m) {
  const { base, suf } = parse(m)
  if ('URFDLB'.includes(base)) return fmt(base.toLowerCase(), suf)
  if ('urfdlb'.includes(base)) return fmt(base.toUpperCase(), suf)
  return m
}
function invert(m) { const { base, suf } = parse(m); return fmt(base, suf === "'" ? '' : suf === '' ? "'" : '2') }

export async function turnsView(root, id) {
  const meta = await api.solve(id)
  const fps = meta.fps
  let data = await api.turns(id)
  let moves = data.moves.map((m) => ({ ...m }))
  let orientation = { ...data.orientation }

  // Starting orientation: which colour is on top and which faces you when the video starts.
  const upSel = h('select', {})
  const frontSel = h('select', {})
  function renderOrientation() {
    upSel.replaceChildren(...COLORS.map((c) => h('option', { value: c, selected: c === orientation.up }, c)))
    frontSel.replaceChildren(...COLORS.filter((c) => c !== orientation.up && c !== OPPOSITE[orientation.up])
      .map((c) => h('option', { value: c, selected: c === orientation.front }, c)))
  }
  upSel.addEventListener('change', () => {
    orientation.up = upSel.value
    if (orientation.front === orientation.up || orientation.front === OPPOSITE[orientation.up]) {
      orientation.front = COLORS.find((c) => c !== orientation.up && c !== OPPOSITE[orientation.up])
    }
    renderOrientation()
    upSel.blur() // give the keyboard back to move entry
    changed()
  })
  frontSel.addEventListener('change', () => { orientation.front = frontSel.value; frontSel.blur(); changed() })
  renderOrientation()
  let selected = -1
  // Re-timing: walk through the existing move list and pin each one to the frame where it happens.
  let retimeIdx = null // index of the next move to pin, or null when not re-timing
  let saveTimer = null
  let saveState = 'saved'
  let player = null
  let shownAlgKey = null

  const video = h('video', { src: `/api/solves/${id}/video`, muted: true, playsinline: true, preload: 'auto', class: 'turn-video' })
  const frameLabel = h('strong', {})
  const status = h('div', { class: 'row wrap' })
  const slider = h('input', { type: 'range', min: 0, max: meta.frame_count - 1, value: 0, class: 'wide' })
  const list = h('div', { class: 'chips turn-list' })
  const cubeBox = h('div', { class: 'cube3d' }, h('p', { class: 'muted small' }, 'Loading 3D cube…'))
  const videoError = h('p', { class: 'warn' })
  const speed = h('select', {}, ...SPEEDS.map((s) => h('option', { value: s, selected: s === 0.25 }, `${s}×`)))
  // Turn animations speed up with the video so the cube keeps pace (1× at 0.25× playback).
  const syncTempo = () => { if (player) player.tempoScale = Math.max(1, Number(speed.value) * 4) }
  speed.addEventListener('change', () => { video.playbackRate = Number(speed.value); syncTempo(); speed.blur() })
  const playBtn = h('button', { onClick: () => togglePlay() }, 'Play')

  const frameNow = () => Math.min(meta.frame_count - 1, Math.max(0, Math.floor(video.currentTime * fps + 1e-3)))
  const seek = (f) => { video.pause(); video.currentTime = (Math.max(0, Math.min(meta.frame_count - 1, f)) + 0.5) / fps }
  function togglePlay() { video.paused ? video.play() : video.pause() }

  video.addEventListener('loadedmetadata', () => { video.playbackRate = Number(speed.value); seek(0) })
  video.addEventListener('error', () => {
    videoError.textContent = "This browser can't play the video (likely HEVC). Re-record with iPhone Settings → Camera → Formats → Most Compatible, or try Safari/Edge."
  })
  video.addEventListener('play', () => { playBtn.textContent = 'Pause' })
  video.addEventListener('pause', () => { playBtn.textContent = 'Play' })
  slider.addEventListener('input', () => seek(Number(slider.value)))

  // ---------------------------------------------------------------- moves
  function addMove(move) {
    const f = frameNow()
    // Insert after any moves on the same or earlier frames.
    let i = moves.findIndex((m) => m.frame > f)
    if (i < 0) i = moves.length
    moves.splice(i, 0, { frame: f, move })
    selected = i
    changed()
  }
  function editSelected(fn) {
    if (selected < 0 || selected >= moves.length) return
    moves[selected] = fn(moves[selected])
    moves.sort((a, b) => a.frame - b.frame)
    changed()
  }
  function deleteSelected() {
    if (selected < 0 || selected >= moves.length) return
    moves.splice(selected, 1)
    selected = Math.min(selected, moves.length - 1)
    changed()
  }
  // ---------------------------------------------------------------- re-timing
  const retimeBtn = h('button', { onClick: (e) => { e.currentTarget.blur(); retimeIdx === null ? startRetime() : stopRetime() } }, 'Re-time turns')
  const retimeBox = h('div', { class: 'retime-box' })
  function startRetime() {
    if (!moves.length) return
    retimeIdx = selected >= 0 ? selected : 0
    seek(retimeIdx > 0 ? moves[retimeIdx - 1].frame : Math.max(0, moves[0].frame - 30))
    renderRetime(); renderList(); updateCube()
  }
  function stopRetime() { retimeIdx = null; renderRetime(); renderList(); updateCube() }
  function pinNext() {
    if (retimeIdx === null || retimeIdx >= moves.length) return
    // Never before the previous turn: the order (and so "ends solved") must not change.
    const f = Math.max(frameNow(), retimeIdx > 0 ? moves[retimeIdx - 1].frame : 0)
    moves[retimeIdx].frame = f
    delete moves[retimeIdx].unsure
    // Later turns that still sit earlier keep their order (they get pinned next).
    for (let j = retimeIdx + 1; j < moves.length; j++) if (moves[j].frame < f) moves[j].frame = f
    selected = retimeIdx
    retimeIdx++
    if (retimeIdx >= moves.length) { retimeIdx = null; video.pause() }
    changed(); renderRetime(); updateCube()
  }
  function unpin() {
    if (retimeIdx === null || retimeIdx === 0) return
    retimeIdx--
    selected = retimeIdx
    video.pause()
    seek(Math.max(0, moves[retimeIdx].frame - 15))
    renderRetime(); renderList(); updateCube()
  }
  function renderRetime() {
    retimeBtn.textContent = retimeIdx === null ? 'Re-time turns' : 'Stop re-timing'
    retimeBtn.classList.toggle('primary', retimeIdx !== null)
    if (retimeIdx === null) { retimeBox.replaceChildren(); return }
    const next = moves.slice(retimeIdx, retimeIdx + 6).map((m) => m.move)
    retimeBox.replaceChildren(
      h('div', {}, 'Next turn: ', h('span', { class: 'retime-next mono' }, next[0] ?? '—'),
        h('span', { class: 'muted mono' }, '  then ', next.slice(1).join(' ') || '…')),
      h('div', { class: 'muted small' }, `${retimeIdx} of ${moves.length} pinned · `,
        h('kbd', {}, 'T'), ' or ', h('kbd', {}, 'Enter'), ' = it happens now · ',
        h('kbd', {}, '⌫'), ' = undo the last pin'),
    )
  }
  // ---------------------------------------------------------------- auto-timing
  const autoBtn = h('button', { onClick: (e) => { e.currentTarget.blur(); autoTime() } }, 'Auto-time turns')
  const autoBox = h('div', { class: 'retime-box' })
  let undoFrames = null
  async function autoTime() {
    if (!moves.length) { autoBox.replaceChildren(h('span', { class: 'warn' }, 'Type the moves first (in order), then auto-time them.')); return }
    if (retimeIdx !== null) stopRetime()
    clearTimeout(saveTimer)
    if (saveState !== 'saved') await save()
    autoBtn.disabled = true
    const order = moves.map((m) => m.move)
    try {
      let job = await api.startAutotime(id)
      while (job.state === 'running') {
        autoBox.replaceChildren(h('span', {}, `Auto-timing… ${job.message}`),
          h('span', { class: 'muted small' }, 'A new video takes a few minutes the first time.'))
        await new Promise((r) => setTimeout(r, 1500))
        job = await api.autotime(id)
      }
      if (job.state !== 'done') throw new Error(job.message)
      const res = job.result
      if (res.length !== moves.length || moves.some((m, i) => m.move !== order[i])) {
        throw new Error('The moves changed while auto-timing; run it again.')
      }
      undoFrames = moves.map((m) => m.frame)
      const sorted = res.map((r) => r.confidence).sort((a, b) => a - b)
      const cut = sorted[Math.floor(sorted.length / 4)] ?? 0
      res.forEach((r, i) => { moves[i].frame = r.frame; moves[i].unsure = r.confidence <= cut })
      const unsure = moves.filter((m) => m.unsure).length
      changed()
      autoBox.replaceChildren(
        h('div', {}, `Placed ${moves.length} turns. `, h('strong', {}, `${unsure} least sure`), ' have an orange ring — check those first.'),
        h('div', { class: 'row wrap small' },
          h('span', { class: 'muted' }, 'If one is off: click it, then Re-time turns from there, or nudge with [ ].'),
          h('button', { onClick: undoAuto }, 'Undo auto-timing')),
      )
    } catch (e) {
      autoBox.replaceChildren(h('span', { class: 'warn' }, `Auto-timing failed: ${e.message}`))
    }
    autoBtn.disabled = false
  }
  function undoAuto() {
    if (!undoFrames || undoFrames.length !== moves.length) return
    moves.forEach((m, i) => { m.frame = undoFrames[i]; delete m.unsure })
    undoFrames = null
    autoBox.replaceChildren(h('span', { class: 'muted' }, 'Auto-timing undone.'))
    changed()
  }
  api.turnModel().then((t) => { if (!t.available) { autoBtn.disabled = true; autoBtn.title = 'No turn model trained yet' } }).catch(() => {})

  const sharedFrames = () => {
    const c = {}
    for (const m of moves) c[m.frame] = (c[m.frame] ?? 0) + 1
    return c
  }

  function changed() {
    saveState = 'unsaved'
    renderList()
    renderStatus()
    clearTimeout(saveTimer)
    saveTimer = setTimeout(save, 600)
  }
  async function save() {
    saveState = 'saving'
    renderStatus()
    try {
      data = await api.putTurns(id, moves, orientation)
      saveState = 'saved'
      shownAlgKey = null // the starting rotation may have changed
      updateCube()
    } catch (e) {
      saveState = `error: ${e.message}`
    }
    renderStatus()
  }

  // ---------------------------------------------------------------- rendering
  function renderStatus() {
    const shared = sharedFrames()
    const untimed = moves.filter((m) => shared[m.frame] > 1).length
    status.replaceChildren(
      h('span', {}, `${moves.length} moves marked`),
      untimed ? h('span', { class: 'pill warn', title: 'Several turns on one frame: the turn model can only learn from turns with their own frame. Use Re-time turns.' },
        `${untimed} share a frame`) : null,
      h('span', { class: `pill ${data.ends_solved ? 'ok' : 'bad'}` }, data.ends_solved ? 'Ends solved ✓' : 'Doesn’t end solved yet'),
      h('span', { class: 'muted' }, saveState === 'saved' ? 'Saved' : saveState === 'saving' ? 'Saving…' : saveState),
    )
  }

  function renderList() {
    const f = frameNow()
    const shared = sharedFrames()
    list.replaceChildren(...moves.map((m, i) => h('button', {
      class: `chip ${i === selected ? 'now' : ''} ${m.frame > f ? 'future' : ''} ${shared[m.frame] > 1 ? 'shared' : ''} ${m.unsure ? 'unsure' : ''} ${i === retimeIdx ? 'retime' : ''}`,
      title: `frame ${m.frame} · ${(m.frame / fps).toFixed(2)} s`,
      onClick: () => { selected = i; seek(m.frame); renderList() },
    }, m.move)))
  }

  // What the 3D cube shows: `base` turns baked into the setup, `animated` turns played on top.
  let shown = { rotation: null, base: [], animated: [] }
  const ANIMATE_MAX = 3 // more new turns than this at once (a jump) cuts straight to the state

  function updateCube() {
    if (!player) return
    const f = frameNow()
    const upTo = (retimeIdx === null ? moves : moves.slice(0, retimeIdx)).filter((m) => m.frame <= f).map((m) => m.move)
    const key = `${data.rotation}|${upTo.join(' ')}`
    if (key === shownAlgKey) return
    shownAlgKey = key

    const current = [...shown.base, ...shown.animated]
    const extra = upTo.slice(current.length)
    const continues = shown.rotation === data.rotation && current.every((m, i) => upTo[i] === m)
    if (continues && extra.length > 0 && extra.length <= ANIMATE_MAX && player.experimentalAddMove) {
      // Playing forward past a turn: animate it.
      for (const m of extra) player.experimentalAddMove(m)
      shown.animated.push(...extra)
      return
    }
    // Anything else (seeking back, jumping, editing earlier turns): show the state directly.
    player.experimentalSetupAlg = `${meta.scramble} ${data.rotation ?? ''} ${upTo.join(' ')}`
    player.alg = ''
    shown = { rotation: data.rotation, base: upTo, animated: [] }
  }

  let lastFrame = -1
  let raf = 0
  const tick = () => {
    raf = requestAnimationFrame(tick)
    const f = frameNow()
    if (f === lastFrame) return
    lastFrame = f
    slider.value = f
    frameLabel.textContent = `Frame ${f} · ${(f / fps).toFixed(2)} s`
    renderList()
    updateCube()
  }

  // ---------------------------------------------------------------- keys
  const onKey = (e) => {
    if (e.target instanceof HTMLInputElement && e.target.type !== 'range') return
    if (e.target instanceof HTMLSelectElement) return
    if (e.ctrlKey || e.metaKey || e.altKey) return
    const step = e.shiftKey ? 10 : 1
    if (retimeIdx !== null) {
      // Re-timing: only pin / unpin / transport keys, so a stray letter can't add a move.
      if (e.code === 'KeyT' || e.code === 'Enter') { e.preventDefault(); pinNext(); return }
      if (e.code === 'Backspace') { e.preventDefault(); unpin(); return }
      if (e.code === 'Escape') { e.preventDefault(); stopRetime(); return }
      if (!['Space', 'ArrowRight', 'ArrowLeft', 'Period', 'Comma'].includes(e.code)) return
    }
    if (e.code === 'Space') { e.preventDefault(); togglePlay() }
    else if (e.code === 'ArrowRight' || e.code === 'Period') { e.preventDefault(); seek(frameNow() + step) }
    else if (e.code === 'ArrowLeft' || e.code === 'Comma') { e.preventDefault(); seek(frameNow() - step) }
    else if (FACE_KEYS[e.code]) { e.preventDefault(); addMove(FACE_KEYS[e.code] + (e.shiftKey ? "'" : '')) }
    else if (e.code === 'Digit2') { e.preventDefault(); editSelected((m) => ({ ...m, move: makeDouble(m.move) })) }
    else if (e.code === 'KeyW') { e.preventDefault(); editSelected((m) => ({ ...m, move: toggleWide(m.move) })) }
    else if (e.code === 'KeyI') { e.preventDefault(); editSelected((m) => ({ ...m, move: invert(m.move) })) }
    else if (e.code === 'BracketLeft') { e.preventDefault(); editSelected((m) => ({ ...m, frame: Math.max(0, m.frame - 1) })) }
    else if (e.code === 'BracketRight') { e.preventDefault(); editSelected((m) => ({ ...m, frame: Math.min(meta.frame_count - 1, m.frame + 1) })) }
    else if (e.code === 'Backspace' || e.code === 'Delete') { e.preventDefault(); deleteSelected() }
  }
  window.addEventListener('keydown', onKey)

  root.append(
    h('div', { class: 'row wrap' },
      h('a', { href: '#/' }, '← Solves'),
      h('strong', {}, 'Label turns'),
      h('span', { class: 'mono small muted' }, meta.scramble),
    ),
    h('div', { class: 'turn-layout' },
      h('div', { class: 'panel' },
        video, videoError,
        h('div', { class: 'row wrap' }, playBtn, h('label', {}, 'Speed ', speed), frameLabel, autoBtn, retimeBtn),
        slider,
        autoBox,
        retimeBox,
      ),
      h('div', { class: 'panel' },
        h('h3', {}, 'Starting orientation'),
        h('div', { class: 'row wrap' }, h('label', {}, 'Up ', upSel), h('label', {}, 'Front ', frontSel)),
        h('p', { class: 'muted small' }, 'How the scrambled cube is held when the video starts: the colour on top, and the colour facing you.'),
        h('h3', {}, 'Rotations'),
        h('div', { class: 'rot-pad' }, ...['x', "x'", 'x2', 'y', "y'", 'y2', 'z', "z'", 'z2'].map((m) =>
          h('button', {
            title: `Add ${m} at the current frame`,
            onClick: (e) => { e.currentTarget.blur(); addMove(m) }, // blur: Space shouldn't re-click it
          }, m))),
        h('h3', {}, 'Cube after the marked turns'),
        cubeBox,
        status,
        h('h3', {}, 'Keys'),
        h('ul', { class: 'small' },
          h('li', {}, h('kbd', {}, 'R'), ' R turn, ', h('kbd', {}, 'Shift'), '+', h('kbd', {}, 'R'), ' R′ (same for U F L D B M E S, and X Y Z rotations)'),
          h('li', {}, h('kbd', {}, '2'), ' make it a double, ', h('kbd', {}, 'W'), ' wide (R→r), ', h('kbd', {}, 'I'), ' flip direction'),
          h('li', {}, h('kbd', {}, 'Space'), ' play/pause, ', h('kbd', {}, '←'), h('kbd', {}, '→'), ' frame (Shift ×10)'),
          h('li', {}, h('kbd', {}, '['), h('kbd', {}, ']'), ' nudge the selected turn a frame, ', h('kbd', {}, '⌫'), ' delete it'),
          h('li', {}, h('strong', {}, 'Re-time turns'), ': play slowly and press ', h('kbd', {}, 'T'), ' each time a turn starts; the next move in the list is pinned there (starts from the selected turn)'),
        ),
        h('p', { class: 'muted small' }, 'Mark each turn on the frame where it starts moving. Include whole-cube rotations (x, y, z) so the 3D cube matches how you hold it.'),
      ),
    ),
    h('h3', {}, 'Marked turns (click to jump)'),
    list,
  )
  renderStatus()
  renderList()
  raf = requestAnimationFrame(tick)

  // 3D cube from cubing.js (loaded from its CDN).
  import('https://cdn.cubing.net/v0/js/cubing/twisty').then(({ TwistyPlayer }) => {
    player = new TwistyPlayer({
      puzzle: '3x3x3',
      experimentalSetupAlg: meta.scramble,
      alg: '',
      background: 'none',
      controlPanel: 'none',
      hintFacelets: 'floating',
    })
    player.style.width = '100%'
    player.style.height = '260px'
    cubeBox.replaceChildren(player)
    syncTempo()
    shownAlgKey = null
    updateCube()
  }).catch(() => { cubeBox.replaceChildren(h('p', { class: 'warn small' }, "Couldn't load cubing.js (needs internet).")) })

  return () => {
    cancelAnimationFrame(raf)
    window.removeEventListener('keydown', onKey)
    clearTimeout(saveTimer)
    if (saveState === 'unsaved') save()
    video.pause()
  }
}
