import CoreGraphics
import Foundation

struct AimResult: Equatable {
    /// Bounding box in normalized `[0, 1]` coordinates with top-left origin.
    let topLeftBox: CGRect
    /// Aim point in normalized `[0, 1]` coordinates with top-left origin.
    let aimPoint: CGPoint
    /// Horizontal angular error in degrees (positive = target right of center, unless inverted).
    let angleX: Float
    /// Vertical angular error in degrees (positive = target below center, unless inverted).
    let angleY: Float
    /// Detection confidence `[0, 1]`.
    let confidence: Float
    /// Short label describing the active Vision signal (e.g. `"pose"`, `"body"`, `"upper"`, `"face"`).
    var sourceLabel: String = "person"
}

enum TrackingGeometry {
    /// Converts Vision's bottom-left normalized bounding box (and optional anatomical chest point)
    /// into top-left normalized coordinates and computes angular errors using the active camera FOV.
    /// When `visionAimPoint` is nil, places the aim point at `(midX, minY + verticalAimRatio * height)`.
    static func computeAim(
        visionBoundingBox: CGRect,
        visionAimPoint: CGPoint? = nil,
        verticalAimRatio: CGFloat = 0.3,
        confidence: Float,
        fovX: Float,
        fovY: Float,
        invertX: Bool = false,
        invertY: Bool = false,
        sourceLabel: String = "person"
    ) -> AimResult {
        let topLeftRect = CGRect(
            x: visionBoundingBox.minX,
            y: 1.0 - visionBoundingBox.maxY,
            width: visionBoundingBox.width,
            height: visionBoundingBox.height
        )

        let cx: CGFloat
        let cy: CGFloat
        if let visionAimPoint {
            cx = min(max(visionAimPoint.x, 0.0), 1.0)
            cy = min(max(1.0 - visionAimPoint.y, 0.0), 1.0)
        } else {
            cx = topLeftRect.midX
            cy = topLeftRect.minY + verticalAimRatio * topLeftRect.height
        }

        var angleX = Float(cx - 0.5) * fovX
        var angleY = Float(cy - 0.5) * fovY

        if invertX { angleX = -angleX }
        if invertY { angleY = -angleY }

        return AimResult(
            topLeftBox: topLeftRect,
            aimPoint: CGPoint(x: cx, y: cy),
            angleX: angleX,
            angleY: angleY,
            confidence: confidence,
            sourceLabel: sourceLabel
        )
    }

    /// Computes horizontal and vertical FOV in degrees from `AVCaptureDevice.activeFormat.videoFieldOfView`
    /// (which describes FOV along the sensor's longer axis), accounting for frame orientation and zoom.
    static func computeFOV(
        nativeHorizontalFOVDeg: Float,
        frameWidth: CGFloat,
        frameHeight: CGFloat,
        zoomFactor: CGFloat = 1.0
    ) -> (fovX: Float, fovY: Float) {
        guard nativeHorizontalFOVDeg > 0,
              frameWidth > 0,
              frameHeight > 0 else {
            return (57.0, 46.0)
        }

        let safeZoom = max(Float(zoomFactor), 1.0)
        let longPx = Float(max(frameWidth, frameHeight))
        let shortPx = Float(min(frameWidth, frameHeight))

        let halfLongRad = (nativeHorizontalFOVDeg * .pi / 180.0) * 0.5
        let tanHalfLong = tanf(halfLongRad) / safeZoom
        let tanHalfShort = tanHalfLong * (shortPx / longPx)

        let longFOV = 2.0 * atanf(tanHalfLong) * 180.0 / .pi
        let shortFOV = 2.0 * atanf(tanHalfShort) * 180.0 / .pi

        if frameWidth >= frameHeight {
            return (fovX: longFOV, fovY: shortFOV)
        } else {
            return (fovX: shortFOV, fovY: longFOV)
        }
    }

    /// Returns the sub-rect inside `containerSize` where `contentSize` renders under `.resizeAspect`.
    static func aspectFitRect(contentSize: CGSize, in containerSize: CGSize) -> CGRect {
        guard contentSize.width > 0,
              contentSize.height > 0,
              containerSize.width > 0,
              containerSize.height > 0 else {
            return CGRect(origin: .zero, size: containerSize)
        }

        let scale = min(
            containerSize.width / contentSize.width,
            containerSize.height / contentSize.height
        )
        let renderedWidth = contentSize.width * scale
        let renderedHeight = contentSize.height * scale
        let originX = (containerSize.width - renderedWidth) * 0.5
        let originY = (containerSize.height - renderedHeight) * 0.5

        return CGRect(x: originX, y: originY, width: renderedWidth, height: renderedHeight)
    }
}
