const BASE = '/api'

export async function fetchMetadata(sceneId) {
  const r = await fetch(`${BASE}/scene/${sceneId}/metadata`)
  if (!r.ok) throw new Error('Failed to fetch metadata')
  return r.json()
}

export async function fetchObjects(sceneId, params = {}) {
  const qs = new URLSearchParams(params).toString()
  const r = await fetch(`${BASE}/scene/${sceneId}/objects${qs ? '?' + qs : ''}`)
  if (!r.ok) throw new Error('Failed to fetch objects')
  return r.json()
}

export async function fetchObject(sceneId, objectId) {
  const r = await fetch(`${BASE}/scene/${sceneId}/objects/${objectId}`)
  if (!r.ok) throw new Error('Failed to fetch object')
  return r.json()
}

export async function askQuestion(sceneId, question) {
  const r = await fetch(`${BASE}/scene/${sceneId}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
  if (!r.ok) throw new Error('Failed to get answer')
  return r.json()
}

export function splatUrl(sceneId) {
  return `${BASE}/scene/${sceneId}/splat`
}
