const CATEGORY_COLORS = {
  furniture:     'bg-blue-500/20 text-blue-300 border-blue-500/30',
  architectural: 'bg-green-500/20 text-green-300 border-green-500/30',
  equipment:     'bg-yellow-500/20 text-yellow-300 border-yellow-500/30',
  decor:         'bg-purple-500/20 text-purple-300 border-purple-500/30',
  other:         'bg-gray-500/20 text-gray-300 border-gray-500/30',
}

export default function InfoPanel({ object, onClose }) {
  if (!object) {
    return (
      <div className="flex flex-col items-center justify-center h-full text-gray-600 text-sm px-4 text-center">
        <div className="text-3xl mb-3">🎯</div>
        <p>Click any marker in the 3D scene to inspect an object</p>
      </div>
    )
  }

  const colorClass = CATEGORY_COLORS[object.category] || CATEGORY_COLORS.other
  const [x, y, z] = object.position_3d.map(v => v.toFixed(2))

  return (
    <div className="p-4 space-y-4">
      <div className="flex items-start justify-between">
        <div>
          <h2 className="text-lg font-semibold text-white capitalize">{object.label}</h2>
          <span className={`inline-block mt-1 text-xs px-2 py-0.5 rounded border ${colorClass}`}>
            {object.category}
          </span>
        </div>
        <button
          onClick={onClose}
          className="text-gray-500 hover:text-gray-300 transition-colors text-lg leading-none"
        >✕</button>
      </div>

      <div className="space-y-2">
        <div className="text-xs text-gray-500 uppercase tracking-wider">Position (meters)</div>
        <div className="bg-gray-800 rounded-lg p-3 font-mono text-sm text-gray-300">
          <div>x: <span className="text-blue-400">{x}</span></div>
          <div>y: <span className="text-green-400">{y}</span></div>
          <div>z: <span className="text-red-400">{z}</span></div>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-500 mb-1">Confidence</div>
          <div className="text-white font-medium">{(object.confidence * 100).toFixed(0)}%</div>
          <div className="mt-1.5 w-full bg-gray-700 rounded-full h-1">
            <div
              className="bg-blue-500 h-1 rounded-full"
              style={{ width: `${object.confidence * 100}%` }}
            />
          </div>
        </div>
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-500 mb-1">Views</div>
          <div className="text-white font-medium">{object.num_views} images</div>
        </div>
      </div>

      <div className="text-xs text-gray-600">ID: {object.id}</div>
    </div>
  )
}
