// ObjectMarkers renders clickable 2D overlays on top of the 3D viewer
// by projecting 3D positions to screen space each frame.
// We use a simple HTML overlay approach (no R3F needed) for compatibility
// with the GaussianSplats3D viewer's own render loop.

import { useEffect, useRef } from 'react'
import * as THREE from 'three'

const CATEGORY_COLORS = {
  furniture:     '#3b82f6',
  architectural: '#22c55e',
  equipment:     '#eab308',
  decor:         '#a855f7',
  other:         '#6b7280',
}

export default function ObjectMarkers({ objects, viewer, selectedId, highlightedIds, onSelect, containerRef }) {
  const markersRef = useRef({})

  useEffect(() => {
    if (!viewer || !objects.length || !containerRef?.current) return

    const container = containerRef.current
    const camera    = viewer.camera

    // Filter objects within reasonable scene bounds (removes bad triangulations)
    const validObjects = objects.filter(obj => {
      const [x, y, z] = obj.position_3d
      return Math.abs(x) < 6 && Math.abs(y) < 6 && Math.abs(z) < 10
    })

    // Create marker elements
    validObjects.forEach(obj => {
      if (markersRef.current[obj.id]) return

      const el = document.createElement('div')
      el.style.cssText = `
        position: absolute;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        border: 2px solid white;
        cursor: pointer;
        transform: translate(-50%, -50%);
        transition: transform 0.15s, opacity 0.15s;
        pointer-events: all;
        z-index: 10;
      `
      el.title = obj.label
      el.dataset.id = obj.id

      el.addEventListener('click', () => onSelect && onSelect(obj))
      container.appendChild(el)
      markersRef.current[obj.id] = { el, obj }
    })

    // Update marker positions each animation frame
    const vec = new THREE.Vector3()
    let animId

    function update() {
      animId = requestAnimationFrame(update)
      if (!camera) return

      const w = container.clientWidth
      const h = container.clientHeight

      validObjects.forEach(obj => {
        const entry = markersRef.current[obj.id]
        if (!entry) return

        const [x, y, z] = obj.position_3d
        vec.set(x, y, z)
        vec.project(camera)

        // vec is in NDC (-1..1), convert to pixels
        // Y is NOT flipped because cameraUp=[0,-1,0] already inverts the projection Y
        const px = (vec.x * 0.5 + 0.5) * w
        const py = (vec.y * 0.5 + 0.5) * h

        // Hide if behind camera
        if (vec.z > 1) {
          entry.el.style.display = 'none'
          return
        }

        entry.el.style.display = 'block'
        entry.el.style.left = `${px}px`
        entry.el.style.top  = `${py}px`

        const isSelected    = obj.id === selectedId
        const isHighlighted = highlightedIds?.includes(obj.id)
        const color = CATEGORY_COLORS[obj.category] || CATEGORY_COLORS.other

        entry.el.style.backgroundColor = color
        entry.el.style.boxShadow = isSelected
          ? `0 0 0 3px white, 0 0 12px ${color}`
          : isHighlighted
            ? `0 0 0 2px white, 0 0 8px ${color}`
            : `0 0 4px ${color}`
        entry.el.style.transform = `translate(-50%, -50%) scale(${isSelected ? 1.6 : isHighlighted ? 1.4 : 1})`
      })
    }

    update()
    return () => {
      cancelAnimationFrame(animId)
      // Clean up markers
      Object.values(markersRef.current).forEach(({ el }) => el.remove())
      markersRef.current = {}
    }
  }, [viewer, objects, selectedId, highlightedIds])

  return null  // renders into the container DOM directly
}
