// ── REAL BACKEND CLIENT (quickAneBackend.py) ─────────────────────
const BASE = import.meta.env.VITE_API_URL || 'http://localhost:5000/api'

async function parse(res) {
  if (!res.ok) {
    let msg = `Request failed (HTTP ${res.status})`
    try { const j = await res.json(); if (j.error) msg = j.error } catch { /* ignore */ }
    throw new Error(msg)
  }
  return res.json()
}
const guard = (e) => {
  if (e instanceof TypeError) throw new Error(`Cannot reach backend at ${BASE} — is quickAneBackend.py running?`)
  throw e
}
const postJson = (path, body) =>
  fetch(`${BASE}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    .then(parse).catch(guard)

const real = {
  upload: (files) => {
    const fd = new FormData(); files.forEach((f) => fd.append('images', f))
    return fetch(`${BASE}/upload`, { method: 'POST', body: fd }).then(parse).catch(guard)
  },
  preprocess: (session_id, image_id, params) => postJson('/preprocess', { session_id, image_id, params }),
  segment:    (session_id, image_id)         => postJson('/segment',    { session_id, image_id }),
  classify:   (session_id, image_id)         => postJson('/classify',   { session_id, image_id }),
  report:     (session_id, image_id, patient) => postJson('/report',    { session_id, image_id, patient }),
}

export const api = real
