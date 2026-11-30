import { api, h } from './api.js'

export async function solvesView(root) {
  const status = h('p', { class: 'muted' })
  const scramble = h('input', { type: 'text', placeholder: "Scramble, e.g. R U2 F' …", required: true, class: 'wide' })
  const file = h('input', { type: 'file', accept: 'video/*', required: true })
  const submit = h('button', { class: 'primary', type: 'submit' }, 'Upload')
  const list = h('div', { class: 'list' })

  const form = h('form', {
    class: 'panel',
    onSubmit: async (e) => {
      e.preventDefault()
      if (!file.files[0]) return
      submit.disabled = true
      status.textContent = 'Uploading…'
      try {
        const meta = await api.upload(file.files[0], scramble.value)
        status.textContent = `Uploaded: ${meta.frame_count} frames at ${meta.fps} fps. ${(meta.warnings ?? []).join(' ')}`
        form.reset()
        await refresh()
      } catch (err) {
        status.textContent = `Upload failed: ${err.message}`
      } finally {
        submit.disabled = false
      }
    },
  },
    h('h2', {}, 'Upload a solve'),
    h('label', {}, 'Scramble (as you applied it: white top, green front)', scramble),
    h('label', {}, 'Video (1080p, 50+ fps, under 200 MB)', file),
    h('div', { class: 'row' }, submit),
    status,
  )

  async function refresh() {
    const solves = await api.solves()
    list.replaceChildren(
      ...(solves.length ? solves.map(row) : [h('p', { class: 'muted' }, 'No solves yet.')]),
    )
  }

  function row(s) {
    return h('div', { class: 'item' },
      h('div', {},
        h('strong', {}, new Date(s.created * 1000).toLocaleString()),
        h('div', { class: 'muted small mono' }, s.scramble),
        h('div', { class: 'muted small' },
          `${s.width}×${s.height}, ${s.fps} fps, ${s.duration ?? '?'} s · ${s.labeled} frames boxed · ${s.turns_labelled ?? 0} turns marked`),
        ...(s.warnings ?? []).map((w) => h('div', { class: 'warn small' }, w)),
      ),
      h('div', { class: 'row' },
        h('a', { class: 'button primary', href: `#/label/${s.id}` }, 'Box the cube'),
        h('a', { class: 'button', href: `#/turns/${s.id}` }, 'Label turns'),
        h('a', { class: 'button', href: `#/preview/${s.id}` }, 'Test model'),
        h('button', {
          onClick: async () => {
            if (!confirm('Delete this solve and its labels?')) return
            await api.deleteSolve(s.id)
            refresh()
          },
        }, 'Delete'),
      ),
    )
  }

  root.append(form, h('h2', {}, 'Solves'), list)
  await refresh()
}
