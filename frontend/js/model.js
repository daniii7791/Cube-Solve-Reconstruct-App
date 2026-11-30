import { api, h } from './api.js'

export async function modelView(root) {
  const info = h('div', { class: 'panel' })
  const log = h('pre', { class: 'log' })
  const epochs = h('input', { type: 'number', min: 5, max: 300, value: 60 })
  const train = h('button', {
    class: 'primary',
    onClick: async () => {
      try {
        const r = await api.train(Number(epochs.value))
        log.textContent = `Started. Dataset: ${JSON.stringify(r.dataset)}\n`
      } catch (e) {
        log.textContent = e.message
      }
      refresh()
    },
  }, 'Train model')

  async function refresh() {
    const m = await api.model()
    info.replaceChildren(
      h('h2', {}, 'Cube box detector'),
      h('p', {}, m.available ? 'A trained model is available (models/cube_box.pt).' : 'No model trained yet.'),
      h('p', { class: 'muted' }, `${m.total_labels} boxed frames across all solves. Aim for 150+ from 4–5 videos, including frames where your hands cover part of the cube.`),
      h('div', { class: 'row' }, h('label', {}, 'Epochs ', epochs), m.training ? h('span', { class: 'pill' }, 'Training…') : train),
      m.exit_code != null && m.exit_code !== 0 ? h('p', { class: 'warn' }, `Last training failed (exit ${m.exit_code}).`) : null,
    )
    if (m.log) log.textContent = m.log
    log.scrollTop = log.scrollHeight
    return m
  }

  root.append(info, log)
  await refresh()
  const timer = setInterval(refresh, 3000)
  return () => clearInterval(timer)
}
