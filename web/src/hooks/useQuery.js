import { useState } from 'react'
import { askQuestion } from '../utils/api'

export function useQuery(sceneId) {
  const [answer, setAnswer]               = useState(null)
  const [referencedObjects, setReferenced] = useState([])
  const [loading, setLoading]             = useState(false)
  const [error, setError]                 = useState(null)

  async function ask(question) {
    if (!question.trim()) return
    setLoading(true)
    setError(null)
    setAnswer(null)
    setReferenced([])

    try {
      const result = await askQuestion(sceneId, question)
      setAnswer(result.answer)
      setReferenced(result.referenced_objects || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return { ask, answer, referencedObjects, loading, error }
}
