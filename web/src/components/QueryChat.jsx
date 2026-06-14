import { useState } from 'react'
import { useQuery } from '../hooks/useQuery'

const SUGGESTIONS = [
  'What furniture is near the sofa?',
  'How many chairs are in the scene?',
  'What is near the door?',
  'What objects are in the room?',
]

export default function QueryChat({ sceneId, onHighlight }) {
  const [input, setInput] = useState('')
  const [history, setHistory] = useState([])
  const { ask, loading } = useQuery(sceneId)

  async function handleSubmit(question) {
    const q = question || input.trim()
    if (!q) return
    setInput('')

    const userMsg = { role: 'user', text: q }
    setHistory(h => [...h, userMsg])

    const result = await ask(q)

    // ask() stores answer in hook state, but we want it in local history too
    // Re-call via the service directly
    const { askQuestion } = await import('../utils/api')
    try {
      const r = await askQuestion(sceneId, q)
      setHistory(h => [...h, { role: 'assistant', text: r.answer, refs: r.referenced_objects }])
      if (onHighlight) onHighlight(r.referenced_objects || [])
    } catch {
      setHistory(h => [...h, { role: 'assistant', text: 'Sorry, I could not answer that.', refs: [] }])
    }
  }

  return (
    <div className="flex flex-col h-full">
      <div className="px-4 py-3 border-b border-gray-700">
        <h3 className="text-sm font-medium text-gray-300">Spatial Query</h3>
        <p className="text-xs text-gray-600 mt-0.5">Ask anything about this scene</p>
      </div>

      {/* Message history */}
      <div className="flex-1 overflow-y-auto px-4 py-3 space-y-3 min-h-0">
        {history.length === 0 && (
          <div className="space-y-2">
            <p className="text-xs text-gray-600 mb-2">Try asking:</p>
            {SUGGESTIONS.map(s => (
              <button
                key={s}
                onClick={() => handleSubmit(s)}
                className="w-full text-left text-xs text-gray-400 bg-gray-800 hover:bg-gray-700 px-3 py-2 rounded-lg transition-colors"
              >
                {s}
              </button>
            ))}
          </div>
        )}

        {history.map((msg, i) => (
          <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div className={`max-w-[90%] rounded-lg px-3 py-2 text-xs leading-relaxed ${
              msg.role === 'user'
                ? 'bg-blue-600 text-white'
                : 'bg-gray-800 text-gray-300'
            }`}>
              {msg.text}
            </div>
          </div>
        ))}

        {loading && (
          <div className="flex justify-start">
            <div className="bg-gray-800 rounded-lg px-3 py-2">
              <div className="flex space-x-1">
                <div className="w-1.5 h-1.5 bg-gray-500 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                <div className="w-1.5 h-1.5 bg-gray-500 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                <div className="w-1.5 h-1.5 bg-gray-500 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Input */}
      <div className="px-4 py-3 border-t border-gray-700">
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && handleSubmit()}
            placeholder="Ask about the scene..."
            className="flex-1 bg-gray-800 text-gray-200 text-xs rounded-lg px-3 py-2 outline-none border border-gray-700 focus:border-blue-500 transition-colors placeholder-gray-600"
          />
          <button
            onClick={() => handleSubmit()}
            disabled={loading || !input.trim()}
            className="bg-blue-600 hover:bg-blue-500 disabled:bg-gray-700 disabled:text-gray-500 text-white text-xs px-3 py-2 rounded-lg transition-colors"
          >
            Send
          </button>
        </div>
      </div>
    </div>
  )
}
