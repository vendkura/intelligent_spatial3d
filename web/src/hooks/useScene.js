import { useState, useEffect } from 'react'
import { fetchMetadata, fetchObjects } from '../utils/api'

export function useScene(sceneId) {
  const [metadata, setMetadata] = useState(null)
  const [objects, setObjects]   = useState([])
  const [loading, setLoading]   = useState(true)
  const [error, setError]       = useState(null)

  useEffect(() => {
    if (!sceneId) return
    setLoading(true)
    setError(null)

    Promise.all([fetchMetadata(sceneId), fetchObjects(sceneId)])
      .then(([meta, objs]) => {
        setMetadata(meta)
        setObjects(objs.objects || [])
      })
      .catch(err => setError(err.message))
      .finally(() => setLoading(false))
  }, [sceneId])

  return { metadata, objects, loading, error }
}
