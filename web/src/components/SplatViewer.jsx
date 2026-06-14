import { useEffect, useRef, useState, Component } from 'react'
import LoadingProgress from './LoadingProgress'
import { splatUrl } from '../utils/api'

// ─── Error Boundary ────────────────────────────────────────────────────────
class SplatErrorBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }
  static getDerivedStateFromError(error) {
    return { error: error.message }
  }
  render() {
    if (this.state.error) {
      return <SplatPlaceholder message={this.state.error} />
    }
    return this.props.children
  }
}

// ─── Placeholder when splat not available ──────────────────────────────────
function SplatPlaceholder({ message }) {
  return (
    <div className="flex flex-col items-center justify-center w-full h-full bg-gray-950 text-gray-600 text-sm space-y-3">
      <div className="text-6xl">🌐</div>
      <p className="font-medium text-gray-500">3D Splat Not Yet Generated</p>
      <p className="text-center px-12 max-w-sm text-xs leading-relaxed">
        Run <code className="bg-gray-800 text-gray-300 px-1.5 py-0.5 rounded">python -m pipeline.step3_splat</code> to
        train the Gaussian Splat. The semantic data and query chat below are fully functional.
      </p>
      {message && (
        <p className="text-xs text-gray-700 max-w-sm text-center">{message}</p>
      )}
    </div>
  )
}

// ─── Inner viewer (can throw) ───────────────────────────────────────────────
function SplatViewerInner({ sceneId, onReady }) {
  const containerRef            = useRef(null)
  const [progress, setProgress] = useState(0)
  const [error, setError]       = useState(null)

  useEffect(() => {
    if (!containerRef.current || !sceneId) return

    let viewer = null
    let cancelled = false

    async function init() {
      try {
        // Dynamic import so a missing splat file doesn't crash at module load
        const GaussianSplats3D = await import('@mkkellogg/gaussian-splats-3d')

        if (cancelled) return

        viewer = new GaussianSplats3D.Viewer({
          rootElement:            containerRef.current,
          cameraUp:               [0, -1, 0],
          initialCameraPosition:  [0, 0, 4],
          initialCameraLookAt:    [0, 0, 0],
          selfDrivenMode:         true,
          dynamicScene:           false,
          sharedMemoryForWorkers: false,
          progressiveLoad:        true,
        })

        await viewer.addSplatScene(splatUrl(sceneId), {
          progressiveLoad: true,
          splatAlphaRemovalThreshold: 5,
          format: GaussianSplats3D.SceneFormat.Ply,
          onProgress: (pct) => !cancelled && setProgress(Math.round(pct * 100)),
        })

        if (cancelled) return
        viewer.start()

        if (viewer.controls) {
          viewer.controls.minPolarAngle = 0
          viewer.controls.maxPolarAngle = Math.PI
          viewer.controls.screenSpacePanning = true
        }

        if (onReady) onReady(viewer)
      } catch (err) {
        if (!cancelled) setError(err.message)
      }
    }

    init()

    return () => {
      cancelled = true
      try { viewer?.dispose() } catch (_) {}
    }
  }, [sceneId])

  if (error) return <SplatPlaceholder message={error} />

  return (
    <div className="relative w-full h-full bg-gray-950">
      <div ref={containerRef} className="w-full h-full" />
      {progress < 100 && (
        <LoadingProgress progress={progress} label="Loading Gaussian Splat..." />
      )}
    </div>
  )
}

// ─── Public export — always safe ───────────────────────────────────────────
export default function SplatViewer({ sceneId, onReady }) {
  return (
    <SplatErrorBoundary>
      <SplatViewerInner sceneId={sceneId} onReady={onReady} />
    </SplatErrorBoundary>
  )
}
