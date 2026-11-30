async function request(method, url, body) {
  const opts = { method, headers: {} }
  if (body instanceof FormData) opts.body = body
  else if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json'
    opts.body = JSON.stringify(body)
  }
  const res = await fetch(url, opts)
  const data = res.headers.get('content-type')?.includes('json') ? await res.json() : null
  if (!res.ok) throw new Error(data?.detail ?? `${res.status} ${res.statusText}`)
  return data
}

export const api = {
  solves: () => request('GET', '/api/solves'),
  solve: (id) => request('GET', `/api/solves/${id}`),
  upload: (file, scramble) => {
    const fd = new FormData()
    fd.append('video_file', file)
    fd.append('scramble', scramble)
    return request('POST', '/api/solves', fd)
  },
  deleteSolve: (id) => request('DELETE', `/api/solves/${id}`),
  labels: (id) => request('GET', `/api/solves/${id}/labels`),
  putLabel: (id, frame, box) => request('PUT', `/api/solves/${id}/labels/${frame}`, { box }),
  deleteLabel: (id, frame) => request('DELETE', `/api/solves/${id}/labels/${frame}`),
  detect: (id, frame) => request('GET', `/api/solves/${id}/detect/${frame}`),
  model: () => request('GET', '/api/model'),
  train: (epochs) => request('POST', '/api/model/train', { epochs }),
  turns: (id) => request('GET', `/api/solves/${id}/turns`),
  putTurns: (id, moves, orientation) => request('PUT', `/api/solves/${id}/turns`, { moves, orientation }),
  turnModel: () => request('GET', '/api/turnmodel'),
  startAutotime: (id) => request('POST', `/api/solves/${id}/turns/autotime`),
  autotime: (id) => request('GET', `/api/solves/${id}/turns/autotime`),
  frameUrl:(id, frame) => `/api/solves/${id}/frames/${frame}.jpg`,
}

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag)
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) el.addEventListener(k.slice(2).toLowerCase(), v)
    else if (k === 'class') el.className = v
    else if (v !== false && v != null) el.setAttribute(k, v === true ? '' : v)
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c instanceof Node ? c : String(c))
  return el
}
