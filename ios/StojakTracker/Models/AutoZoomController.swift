import CoreGraphics
import Foundation

/// A single selectable lens of the active camera (e.g. 0.5x ultra wide, 1x wide, 3x telephoto).
struct LensOption: Identifiable, Equatable {
    let id: Int
    /// `AVCaptureDevice.videoZoomFactor` at which this lens is the primary camera.
    let zoomFactor: CGFloat
    /// User-facing magnification, where the main wide camera is `1.0`.
    let displayZoom: Double

    var label: String {
        let rounded = (displayZoom * 10).rounded() / 10
        if rounded == rounded.rounded() {
            return String(format: "%.0f×", rounded)
        }
        return String(format: "%.1f×", rounded)
    }
}

/// Thread-safe snapshot of the camera zoom state used by `AutoZoomController`.
struct ZoomSnapshot {
    var lenses: [LensOption]
    var currentZoom: CGFloat
    var minZoom: CGFloat
    var maxZoom: CGFloat
    /// Device zoom factor of the lens the user picked manually.
    var manualBaseZoom: CGFloat
    /// Device zoom factor of the main (1x) lens, used when the target is lost.
    var homeZoom: CGFloat
}

struct AutoZoomSettings {
    /// Automatically pick the lens (0.5x / 1x / tele) from the subject's apparent size.
    var autoLens: Bool
    /// Continuously zoom (digitally, on top of the selected lens) to keep the subject at `targetFill`.
    var autoDigital: Bool
    /// Desired subject height as a fraction of the frame height.
    var targetFill: CGFloat
    /// Maximum extra zoom on top of the selected lens.
    var maxDigital: CGFloat
}

/// Decides which zoom factor the camera should aim for so the tracked person keeps a constant apparent size.
///
/// The controller only produces a *target*; `CameraManager` ramps towards it with a critically damped
/// filter, so the visual result is smooth. Everything here is heavily filtered (EMA in log-space,
/// lens hysteresis and a dead band) to avoid hunting back and forth.
final class AutoZoomController {
    /// Seconds without a detection before the zoom slowly returns to the home lens.
    static let lostHoldDuration: CFAbsoluteTime = 2.0

    private let lock = NSLock()
    private var smoothedLogNeed: Double?
    private var lensIndex: Int?
    private var lastSeen: CFAbsoluteTime = 0
    private var lastOutput: CGFloat?

    func reset() {
        lock.lock()
        resetLocked()
        lock.unlock()
    }

    private func resetLocked() {
        smoothedLogNeed = nil
        lensIndex = nil
        lastSeen = 0
        lastOutput = nil
    }

    /// - Parameter box: tracked person's bounding box, normalized, top-left origin. `nil` when no target.
    /// - Returns: desired device zoom factor, or `nil` when auto zoom shouldn't touch the camera.
    func desiredZoom(
        box: CGRect?,
        now: CFAbsoluteTime,
        snapshot: ZoomSnapshot,
        settings: AutoZoomSettings
    ) -> CGFloat? {
        lock.lock()
        defer { lock.unlock() }

        guard settings.autoLens || settings.autoDigital else {
            resetLocked()
            return nil
        }

        let lensZooms = snapshot.lenses.map(\.zoomFactor).sorted()
        guard !lensZooms.isEmpty else { return nil }

        let current = max(snapshot.currentZoom, 0.1)
        let home = max(snapshot.homeZoom, 0.1)

        if let box, box.height > 0.01 {
            lastSeen = now
            // Zoom that would make the subject exactly `targetFill` tall.
            var need = current * settings.targetFill / box.height

            // Never zoom in so far that the subject would leave the frame while the stand is still catching up.
            let extent = max(
                abs(box.minX - 0.5), abs(box.maxX - 0.5),
                abs(box.minY - 0.5), abs(box.maxY - 0.5)
            )
            if extent > 0.05 {
                need = min(need, current * 0.45 / extent)
            }

            let logNeed = log(Double(max(need, 0.01)))
            if let previous = smoothedLogNeed {
                smoothedLogNeed = previous + (logNeed - previous) * 0.12
            } else {
                smoothedLogNeed = logNeed
            }
        } else if now - lastSeen > Self.lostHoldDuration {
            // Target lost for a while: slowly drift back to the main lens so it can be reacquired.
            let homeLog = log(Double(home))
            let previous = smoothedLogNeed ?? homeLog
            smoothedLogNeed = previous + (homeLog - previous) * 0.02
        } else {
            // Short dropout: hold the current zoom.
            return lastOutput
        }

        guard let smoothed = smoothedLogNeed else { return nil }
        let needZoom = CGFloat(exp(smoothed))

        // 1. Lens (base zoom).
        let base: CGFloat
        if settings.autoLens {
            var index = lensIndex ?? Self.nearestLensIndex(lensZooms: lensZooms, zoom: current)
            // Switch up a bit before the next lens' native zoom; switch down only when clearly below
            // the current lens, so the camera doesn't flip-flop around a boundary.
            while index + 1 < lensZooms.count, needZoom >= lensZooms[index + 1] * 0.8 {
                index += 1
            }
            while index > 0, needZoom < lensZooms[index] * 0.7 {
                index -= 1
            }
            lensIndex = index
            base = lensZooms[index]
        } else {
            lensIndex = nil
            base = snapshot.manualBaseZoom
        }

        // 2. Digital zoom on top of the lens.
        var total = base
        if settings.autoDigital {
            let upper = min(snapshot.maxZoom, base * max(settings.maxDigital, 1.0))
            total = min(max(needZoom, base), upper)
        }
        total = min(max(total, snapshot.minZoom), snapshot.maxZoom)

        // 3. Dead band: ignore tiny corrections so the image doesn't constantly breathe.
        if let lastOutput, abs(log(Double(total / lastOutput))) < 0.04 {
            return lastOutput
        }
        lastOutput = total
        return total
    }

    private static func nearestLensIndex(lensZooms: [CGFloat], zoom: CGFloat) -> Int {
        var result = 0
        for (index, lensZoom) in lensZooms.enumerated() where lensZoom <= zoom * 1.05 {
            result = index
        }
        return result
    }
}
