export default function LoadingProgress({ progress, label }) {
  if (progress >= 100) return null

  return (
    <div className="absolute bottom-0 left-0 right-0 bg-gray-900/90 border-t border-gray-700 px-4 py-3">
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs text-gray-400">{label || 'Loading scene...'}</span>
        <span className="text-xs text-gray-400">{Math.round(progress)}%</span>
      </div>
      <div className="w-full bg-gray-700 rounded-full h-1.5">
        <div
          className="bg-blue-500 h-1.5 rounded-full transition-all duration-300"
          style={{ width: `${progress}%` }}
        />
      </div>
    </div>
  )
}
