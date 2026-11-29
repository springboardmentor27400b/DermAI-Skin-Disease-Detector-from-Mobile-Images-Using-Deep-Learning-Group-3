import { useState, useRef, useEffect, useCallback } from 'react'
import {
  RotateCwIcon,
  RotateCcwIcon,
  CropIcon,
  RefreshIcon,
  CheckIcon,
  XIcon,
  Spinner,
} from './Icons'

/**
 * DermAI Mobile-Friendly Image Cropping & Rotation Component (Module 3 - Phase 3)
 * ==============================================================================
 * Provides client-side interactive rotation and cropping using native browser
 * HTML5 Canvas and PointerEvent APIs without external dependencies.
 *
 * Capabilities:
 * - 90° clockwise and counterclockwise rotation
 * - Interactive draggable and resizable crop box with corner and edge handles
 * - Touch & mouse pointer events with boundary clamping and touch-action: none
 * - Full-resolution offscreen canvas export preserving natural pixel acuity
 * - Clean EXIF normalization (exported canvas blob has standard orientation,
 *   preventing double-rotation in backend Pillow/OpenCV)
 * - Reset and Cancel workflows
 *
 * @param {Object} props
 * @param {File|Blob} props.file - Original image file to edit.
 * @param {boolean} props.isOpen - Whether editor modal is visible.
 * @param {Function} props.onApply - Callback receiving edited File (newFile).
 * @param {Function} props.onCancel - Callback closing editor without changes.
 */
export function ImageEditor({
  file,
  isOpen = false,
  onApply,
  onCancel,
}) {
  const [imageObj, setImageObj] = useState(null)
  const [naturalWidth, setNaturalWidth] = useState(0)
  const [naturalHeight, setNaturalHeight] = useState(0)
  const [rotation, setRotation] = useState(0) // 0, 90, 180, 270
  // Normalized crop box: x, y, width, height in range [0, 1] relative to rotated image
  const [cropBox, setCropBox] = useState({ x: 0.05, y: 0.05, width: 0.9, height: 0.9 })
  const [isExporting, setIsExporting] = useState(false)
  const [exportError, setExportError] = useState('')

  const canvasRef = useRef(null)
  const containerRef = useRef(null)
  const dragRef = useRef(null)
  const [displayDims, setDisplayDims] = useState({ width: 300, height: 300 })

  // 1. Load image file into an HTMLImageElement
  useEffect(() => {
    if (!file || !isOpen) {
      setImageObj(null)
      return
    }

    let isSubscribed = true
    const url = URL.createObjectURL(file)
    const img = new Image()

    img.onload = () => {
      if (!isSubscribed) return
      setNaturalWidth(img.naturalWidth || img.width)
      setNaturalHeight(img.naturalHeight || img.height)
      setImageObj(img)
      setRotation(0)
      setCropBox({ x: 0.05, y: 0.05, width: 0.9, height: 0.9 })
      setExportError('')
    }

    img.onerror = () => {
      if (!isSubscribed) return
      setExportError('Unable to load image for editing.')
    }

    img.src = url

    return () => {
      isSubscribed = false
      URL.revokeObjectURL(url)
    }
  }, [file, isOpen])

  // Rotated natural dimensions
  const is90or270 = rotation === 90 || rotation === 270
  const rotNaturalW = is90or270 ? naturalHeight : naturalWidth
  const rotNaturalH = is90or270 ? naturalWidth : naturalHeight

  // 2. Render rotated image onto display canvas
  const drawDisplayCanvas = useCallback(() => {
    if (!imageObj || !canvasRef.current || !containerRef.current) return

    const container = containerRef.current
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    // Available viewport in container (responsive max 420px height)
    const maxViewportW = Math.min(container.clientWidth || 480, 560)
    const maxViewportH = 380

    const scale = Math.min(maxViewportW / rotNaturalW, maxViewportH / rotNaturalH, 1)
    const dispW = Math.max(120, Math.round(rotNaturalW * scale))
    const dispH = Math.max(120, Math.round(rotNaturalH * scale))

    setDisplayDims({ width: dispW, height: dispH })

    canvas.width = dispW
    canvas.height = dispH

    ctx.save()
    ctx.clearRect(0, 0, dispW, dispH)

    if (rotation === 90) {
      ctx.translate(dispW, 0)
      ctx.rotate(Math.PI / 2)
      ctx.drawImage(imageObj, 0, 0, dispH, dispW)
    } else if (rotation === 180) {
      ctx.translate(dispW, dispH)
      ctx.rotate(Math.PI)
      ctx.drawImage(imageObj, 0, 0, dispW, dispH)
    } else if (rotation === 270) {
      ctx.translate(0, dispH)
      ctx.rotate((3 * Math.PI) / 2)
      ctx.drawImage(imageObj, 0, 0, dispH, dispW)
    } else {
      ctx.drawImage(imageObj, 0, 0, dispW, dispH)
    }
    ctx.restore()
  }, [imageObj, rotation, rotNaturalW, rotNaturalH])

  useEffect(() => {
    drawDisplayCanvas()
  }, [drawDisplayCanvas])

  // Window resize observer to keep display canvas crisp
  useEffect(() => {
    const handleResize = () => drawDisplayCanvas()
    window.addEventListener('resize', handleResize)
    return () => window.removeEventListener('resize', handleResize)
  }, [drawDisplayCanvas])

  // 3. Rotation Handlers
  const handleRotateCw = () => {
    setRotation(prev => (prev + 90) % 360)
    // Reset crop box proportionally on orientation change to keep it within new bounds
    setCropBox({ x: 0.05, y: 0.05, width: 0.9, height: 0.9 })
  }

  const handleRotateCcw = () => {
    setRotation(prev => (prev + 270) % 360)
    setCropBox({ x: 0.05, y: 0.05, width: 0.9, height: 0.9 })
  }

  // 4. Crop Reset
  const handleResetCrop = () => {
    setCropBox({ x: 0.0, y: 0.0, width: 1.0, height: 1.0 })
  }

  // Full reset (restore rotation to 0 and crop to default)
  const handleResetAll = () => {
    setRotation(0)
    setCropBox({ x: 0.05, y: 0.05, width: 0.9, height: 0.9 })
    setExportError('')
  }

  // 5. Pointer Event Handlers for Dragging and Resizing
  const handlePointerDown = (e, handleType) => {
    e.preventDefault()
    e.stopPropagation()

    dragRef.current = {
      handle: handleType,
      startX: e.clientX,
      startY: e.clientY,
      startCrop: { ...cropBox },
      dispW: displayDims.width,
      dispH: displayDims.height,
    }

    window.addEventListener('pointermove', handlePointerMove)
    window.addEventListener('pointerup', handlePointerUp)
    window.addEventListener('pointercancel', handlePointerUp)
  }

  const handlePointerMove = (e) => {
    if (!dragRef.current) return
    const { handle, startX, startY, startCrop, dispW, dispH } = dragRef.current

    const dx = (e.clientX - startX) / dispW
    const dy = (e.clientY - startY) / dispH

    const MIN_DIM = 0.08 // Minimum 8% crop dimension to prevent zero-size

    let newCrop = { ...startCrop }

    if (handle === 'move') {
      newCrop.x = Math.max(0, Math.min(1 - startCrop.width, startCrop.x + dx))
      newCrop.y = Math.max(0, Math.min(1 - startCrop.height, startCrop.y + dy))
    } else {
      // Corner & Edge resizing
      if (handle.includes('w')) {
        // West: moving left boundary
        const maxX = startCrop.x + startCrop.width - MIN_DIM
        const proposedX = Math.max(0, Math.min(maxX, startCrop.x + dx))
        newCrop.width = startCrop.width + (startCrop.x - proposedX)
        newCrop.x = proposedX
      }
      if (handle.includes('e')) {
        // East: moving right boundary
        newCrop.width = Math.max(MIN_DIM, Math.min(1 - startCrop.x, startCrop.width + dx))
      }
      if (handle.includes('n')) {
        // North: moving top boundary
        const maxY = startCrop.y + startCrop.height - MIN_DIM
        const proposedY = Math.max(0, Math.min(maxY, startCrop.y + dy))
        newCrop.height = startCrop.height + (startCrop.y - proposedY)
        newCrop.y = proposedY
      }
      if (handle.includes('s')) {
        // South: moving bottom boundary
        newCrop.height = Math.max(MIN_DIM, Math.min(1 - startCrop.y, startCrop.height + dy))
      }
    }

    setCropBox(newCrop)
  }

  const handlePointerUp = () => {
    dragRef.current = null
    window.removeEventListener('pointermove', handlePointerMove)
    window.removeEventListener('pointerup', handlePointerUp)
    window.removeEventListener('pointercancel', handlePointerUp)
  }

  // 6. Apply Edits & Generate Output File
  const handleApply = () => {
    if (!imageObj || isExporting) return

    setIsExporting(true)
    setExportError('')

    try {
      // Compute pixel crop coordinates in full natural rotated coordinates
      const cropPxX = Math.round(cropBox.x * rotNaturalW)
      const cropPxY = Math.round(cropBox.y * rotNaturalH)
      const cropPxW = Math.max(32, Math.round(cropBox.width * rotNaturalW))
      const cropPxH = Math.max(32, Math.round(cropBox.height * rotNaturalH))

      // Offscreen export canvas with full-resolution crop dimensions
      const exportCanvas = document.createElement('canvas')
      exportCanvas.width = cropPxW
      exportCanvas.height = cropPxH
      const exportCtx = exportCanvas.getContext('2d')

      if (!exportCtx) {
        throw new Error('Unable to initialize export canvas context.')
      }

      exportCtx.save()
      // Translate to align the cropped region with the top-left of the export canvas
      exportCtx.translate(-cropPxX, -cropPxY)

      if (rotation === 90) {
        exportCtx.translate(rotNaturalW, 0)
        exportCtx.rotate(Math.PI / 2)
        exportCtx.drawImage(imageObj, 0, 0, naturalWidth, naturalHeight)
      } else if (rotation === 180) {
        exportCtx.translate(rotNaturalW, rotNaturalH)
        exportCtx.rotate(Math.PI)
        exportCtx.drawImage(imageObj, 0, 0, naturalWidth, naturalHeight)
      } else if (rotation === 270) {
        exportCtx.translate(0, rotNaturalH)
        exportCtx.rotate((3 * Math.PI) / 2)
        exportCtx.drawImage(imageObj, 0, 0, naturalWidth, naturalHeight)
      } else {
        exportCtx.drawImage(imageObj, 0, 0, naturalWidth, naturalHeight)
      }
      exportCtx.restore()

      const mimeType = file?.type === 'image/png' ? 'image/png' : 'image/jpeg'
      const quality = 0.95 // High-quality JPEG export

      exportCanvas.toBlob(
        (blob) => {
          setIsExporting(false)
          if (!blob) {
            setExportError('Failed to generate image blob from canvas.')
            return
          }

          // Build clean safe filename preserving base name
          const originalName = file?.name || 'edited_skin_lesion.jpg'
          const baseName = originalName.replace(/\.[^/.]+$/, '')
          const ext = mimeType === 'image/png' ? '.png' : '.jpg'
          const safeFilename = `${baseName}_edited${ext}`

          const editedFile = new File([blob], safeFilename, {
            type: mimeType,
            lastModified: Date.now(),
          })

          // Memory cleanup
          exportCanvas.width = 0
          exportCanvas.height = 0

          if (onApply) {
            onApply(editedFile)
          }
        },
        mimeType,
        quality
      )
    } catch (err) {
      setIsExporting(false)
      setExportError(err.message || 'An error occurred while exporting edited image.')
    }
  }

  // Escape key listener for accessible dismissal
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape' && isOpen) {
        onCancel()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [isOpen, onCancel])

  if (!isOpen) return null

  // Estimated output dimensions
  const estimatedOutputW = Math.round(cropBox.width * rotNaturalW)
  const estimatedOutputH = Math.round(cropBox.height * rotNaturalH)

  return (
    <div
      className="image-editor-overlay animate-fade-in"
      role="dialog"
      aria-modal="true"
      aria-labelledby="image-editor-title"
    >
      <div className="image-editor-modal">
        {/* Header */}
        <div className="image-editor-header">
          <div className="editor-title-group">
            <CropIcon size={20} className="editor-title-icon" />
            <h3 id="image-editor-title" className="image-editor-title">
              Crop &amp; Rotate Image
            </h3>
          </div>
          <button
            type="button"
            className="editor-close-btn"
            onClick={onCancel}
            title="Cancel and close editor"
            aria-label="Close editor"
          >
            <XIcon size={18} />
          </button>
        </div>

        {/* Viewport Workspace */}
        <div className="image-editor-workspace" ref={containerRef}>
          {exportError && (
            <div className="alert alert-error editor-error-banner" role="alert">
              <span>{exportError}</span>
            </div>
          )}

          <div
            className="editor-canvas-wrapper"
            style={{
              width: `${displayDims.width}px`,
              height: `${displayDims.height}px`,
            }}
          >
            {/* Display Canvas with Rotated Image */}
            <canvas ref={canvasRef} className="editor-display-canvas" />

            {/* Interactive Crop Layer */}
            <div
              className="editor-crop-overlay"
              style={{
                width: `${displayDims.width}px`,
                height: `${displayDims.height}px`,
              }}
            >
              {/* Semi-transparent dark masks outside crop box */}
              <div
                className="crop-mask mask-top"
                style={{
                  top: 0,
                  left: 0,
                  width: '100%',
                  height: `${cropBox.y * 100}%`,
                }}
              />
              <div
                className="crop-mask mask-bottom"
                style={{
                  top: `${(cropBox.y + cropBox.height) * 100}%`,
                  left: 0,
                  width: '100%',
                  bottom: 0,
                }}
              />
              <div
                className="crop-mask mask-left"
                style={{
                  top: `${cropBox.y * 100}%`,
                  left: 0,
                  width: `${cropBox.x * 100}%`,
                  height: `${cropBox.height * 100}%`,
                }}
              />
              <div
                className="crop-mask mask-right"
                style={{
                  top: `${cropBox.y * 100}%`,
                  left: `${(cropBox.x + cropBox.width) * 100}%`,
                  right: 0,
                  height: `${cropBox.height * 100}%`,
                }}
              />

              {/* Active Crop Box */}
              <div
                className="crop-active-box"
                style={{
                  top: `${cropBox.y * 100}%`,
                  left: `${cropBox.x * 100}%`,
                  width: `${cropBox.width * 100}%`,
                  height: `${cropBox.height * 100}%`,
                }}
                onPointerDown={(e) => handlePointerDown(e, 'move')}
                title="Drag to reposition crop area"
              >
                {/* Rule of thirds grid lines */}
                <div className="crop-grid-line grid-h1" />
                <div className="crop-grid-line grid-h2" />
                <div className="crop-grid-line grid-v1" />
                <div className="crop-grid-line grid-v2" />

                {/* 4 Corner Resize Handles */}
                <div
                  className="crop-handle handle-nw"
                  onPointerDown={(e) => handlePointerDown(e, 'nw')}
                  title="Resize top-left"
                />
                <div
                  className="crop-handle handle-ne"
                  onPointerDown={(e) => handlePointerDown(e, 'ne')}
                  title="Resize top-right"
                />
                <div
                  className="crop-handle handle-se"
                  onPointerDown={(e) => handlePointerDown(e, 'se')}
                  title="Resize bottom-right"
                />
                <div
                  className="crop-handle handle-sw"
                  onPointerDown={(e) => handlePointerDown(e, 'sw')}
                  title="Resize bottom-left"
                />

                {/* 4 Edge Resize Handles */}
                <div
                  className="crop-handle handle-n"
                  onPointerDown={(e) => handlePointerDown(e, 'n')}
                  title="Resize top"
                />
                <div
                  className="crop-handle handle-s"
                  onPointerDown={(e) => handlePointerDown(e, 's')}
                  title="Resize bottom"
                />
                <div
                  className="crop-handle handle-e"
                  onPointerDown={(e) => handlePointerDown(e, 'e')}
                  title="Resize right"
                />
                <div
                  className="crop-handle handle-w"
                  onPointerDown={(e) => handlePointerDown(e, 'w')}
                  title="Resize left"
                />
              </div>
            </div>
          </div>
        </div>

        {/* Toolbar & Actions */}
        <div className="image-editor-toolbar">
          {/* Output Dimensions Badge */}
          <div className="editor-dims-indicator">
            <span className="dims-label">Output:</span>
            <strong className="dims-val">
              {estimatedOutputW} × {estimatedOutputH} px
            </strong>
            {rotation !== 0 && (
              <span className="dims-rotation-pill">{rotation}°</span>
            )}
          </div>

          {/* Quick Tools */}
          <div className="editor-tools-row">
            <button
              type="button"
              className="btn-secondary btn-sm editor-tool-btn"
              onClick={handleRotateCcw}
              title="Rotate 90 degrees counter-clockwise"
              aria-label="Rotate left"
            >
              <RotateCcwIcon size={16} />
              <span>Rotate Left</span>
            </button>

            <button
              type="button"
              className="btn-secondary btn-sm editor-tool-btn"
              onClick={handleRotateCw}
              title="Rotate 90 degrees clockwise"
              aria-label="Rotate right"
            >
              <RotateCwIcon size={16} />
              <span>Rotate Right</span>
            </button>

            <button
              type="button"
              className="btn-secondary btn-sm editor-tool-btn"
              onClick={handleResetCrop}
              title="Reset crop area to entire image"
              aria-label="Reset crop"
            >
              <RefreshIcon size={14} />
              <span>Full Frame</span>
            </button>

            <button
              type="button"
              className="btn-secondary btn-sm editor-tool-btn"
              onClick={handleResetAll}
              title="Reset all rotations and cropping"
              aria-label="Reset all"
            >
              <span>Reset All</span>
            </button>
          </div>

          {/* Bottom Confirmation Actions */}
          <div className="editor-footer-actions">
            <button
              type="button"
              className="btn-secondary editor-btn-cancel"
              onClick={onCancel}
              disabled={isExporting}
            >
              Cancel
            </button>
            <button
              type="button"
              className="btn-primary editor-btn-apply"
              onClick={handleApply}
              disabled={isExporting || !imageObj}
            >
              {isExporting ? (
                <>
                  <Spinner size={16} />
                  <span>Processing...</span>
                </>
              ) : (
                <>
                  <CheckIcon size={16} />
                  <span>Apply Changes</span>
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}

export default ImageEditor

