import { solvesView } from './solves.js'
import { labelView } from './labeler.js'
import { modelView } from './model.js'
import { turnsView } from './turns.js'
import { previewView } from './preview.js'

const view = document.getElementById('view')
let cleanup = null

async function route() {
  cleanup?.()
  cleanup = null
  view.replaceChildren()
  const [, page, id] = location.hash.replace(/^#/, '').split('/')
  try {
    if (page === 'label' && id) cleanup = await labelView(view, id)
    else if (page === 'turns' && id) cleanup = await turnsView(view, id)
    else if (page === 'preview' && id) cleanup = await previewView(view, id)
    else if (page === 'model')cleanup = await modelView(view)
    else cleanup = await solvesView(view)
  } catch (e) {
    view.textContent = `Error: ${e.message}`
  }
}

window.addEventListener('hashchange', route)
route()
