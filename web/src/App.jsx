import { useRef, useState } from 'react'
import { useScene } from './hooks/useScene'
import SplatViewer from './components/SplatViewer'
import ObjectMarkers from './components/ObjectMarkers'
import InfoPanel from './components/InfoPanel'
import QueryChat from './components/QueryChat'
import './index.css'

const SCENE_ID = 'room'

const CATEGORY_COLORS = {
  furniture:     'bg-blue-500',
  architectural: 'bg-green-500',
  equipment:     'bg-yellow-500',
  decor:         'bg-purple-500',
  other:         'bg-gray-500',
}

export default function App() {
  const { metadata, objects, loading } = useScene(SCENE_ID)
  const [selectedObject, setSelectedObject]   = useState(null)
  const [highlightedIds, setHighlightedIds]   = useState([])
  const [viewer, setViewer]                   = useState(null)
  const viewerContainerRef                    = useRef(null)

  return (
    <div className="flex flex-col w-screen h-screen bg-gray-950 text-gray-200 overflow-hidden">

      {/* Header */}
      <header className="flex items-center justify-between px-4 py-2 bg-gray-900 border-b border-gray-800 shrink-0">
        <div className="flex items-center gap-3">
          <span className="text-blue-400 font-bold text-sm tracking-wide">SpatialDemo</span>
          <span className="text-gray-600 text-xs">|</span>
          <span className="text-gray-400 text-xs">Scene: {SCENE_ID}</span>
          {metadata && (
            <span className="text-gray-600 text-xs">
              {metadata.num_tagged_objects} objects tagged
            </span>
          )}
        </div>

        {/* Category legend */}
        <div className="flex items-center gap-3">
          {Object.entries(CATEGORY_COLORS).map(([cat, color]) => (
            <div key={cat} className="flex items-center gap-1">
              <div className={`w-2 h-2 rounded-full ${color}`} />
              <span className="text-xs text-gray-500 capitalize">{cat}</span>
            </div>
          ))}
        </div>
      </header>

      {/* Main content */}
      <div className="flex flex-1 min-h-0">

        {/* 3D Viewer (70%) */}
        <div className="relative flex-1 min-w-0" ref={viewerContainerRef}>
          {loading ? (
            <div className="flex items-center justify-center h-full text-gray-600 text-sm">
              Loading scene data...
            </div>
          ) : (
            <>
              <SplatViewer
                sceneId={SCENE_ID}
                onReady={setViewer}
              />
              <ObjectMarkers
                objects={objects}
                viewer={viewer}
                selectedId={selectedObject?.id}
                highlightedIds={highlightedIds}
                onSelect={setSelectedObject}
                containerRef={viewerContainerRef}
              />
            </>
          )}
        </div>

        {/* Side panel (30%) */}
        <div className="w-80 shrink-0 bg-gray-900 border-l border-gray-800 flex flex-col">

          {/* Object info panel */}
          <div className="flex-1 min-h-0 border-b border-gray-800 overflow-y-auto">
            <InfoPanel
              object={selectedObject}
              onClose={() => setSelectedObject(null)}
            />
          </div>

          {/* Object list (collapsed when object selected) */}
          {!selectedObject && objects.length > 0 && (
            <div className="h-40 overflow-y-auto border-b border-gray-800 px-3 py-2">
              <p className="text-xs text-gray-600 mb-2 uppercase tracking-wider">All Objects</p>
              <div className="space-y-1">
                {objects.map(obj => (
                  <button
                    key={obj.id}
                    onClick={() => setSelectedObject(obj)}
                    className={`w-full flex items-center gap-2 text-left px-2 py-1.5 rounded text-xs transition-colors
                      ${highlightedIds.includes(obj.id)
                        ? 'bg-blue-600/30 text-blue-300'
                        : 'hover:bg-gray-800 text-gray-400'}`}
                  >
                    <div className={`w-1.5 h-1.5 rounded-full shrink-0 ${CATEGORY_COLORS[obj.category] || 'bg-gray-500'}`} />
                    <span className="capitalize">{obj.label}</span>
                    <span className="ml-auto text-gray-600">{obj.id}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Query chat */}
          <div className="flex-1 min-h-0 flex flex-col">
            <QueryChat
              sceneId={SCENE_ID}
              onHighlight={setHighlightedIds}
            />
          </div>
        </div>
      </div>
    </div>
  )
}
