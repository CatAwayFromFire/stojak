import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation
import ImageIO

/// Ultralytics YOLO11 person detector running through Core ML.
///
/// Supports two export flavours (both exported with `nms=False`, raw head output `[1, C, N]`):
/// - **pose** (`C = 56`): box + person score + 17 COCO keypoints. The aim point is placed on the chest
///   (a fraction of the way from the shoulder line towards the hips).
/// - **detect** (`C = 84`): box + 80 class scores. The chest is estimated from the box proportions.
///
/// Frames are letterboxed (gray 114 padding, like Ultralytics) into the model input, so the camera
/// aspect ratio is preserved. All outputs are mapped back to the original camera frame.
final class YOLODetector: PersonDetecting {
    struct Keypoint: Equatable {
        /// Location in source-frame pixels (top-left origin).
        let location: CGPoint
        let confidence: Float
    }

    /// COCO keypoint indices used for the chest estimate.
    enum Joint {
        static let nose = 0
        static let leftShoulder = 5
        static let rightShoulder = 6
        static let leftHip = 11
        static let rightHip = 12
        static let count = 17
    }

    // Tunables (internal so unit tests can reference them).
    static let keypointConfidenceThreshold: Float = 0.30
    static let nmsIoUThreshold: CGFloat = 0.45
    /// Fraction of the shoulder-midpoint -> hip-midpoint distance at which the chest (sternum) sits.
    static let chestRatio: CGFloat = 0.28
    static let lockMemoryDuration: CFAbsoluteTime = 1.0
    private static let maxCandidatesBeforeNMS = 60

    private struct Candidate {
        /// Box in model-input pixels, top-left origin.
        let box: CGRect
        let score: Float
        /// Keypoints in model-input pixels (empty for detect models).
        let keypoints: [Keypoint]
    }

    private struct Letterbox {
        let scale: CGFloat
        let padX: CGFloat
        let padY: CGFloat
        let sourceWidth: CGFloat
        let sourceHeight: CGFloat

        func toSource(_ point: CGPoint) -> CGPoint {
            CGPoint(x: (point.x - padX) / scale, y: (point.y - padY) / scale)
        }

        func toSource(_ rect: CGRect) -> CGRect {
            CGRect(
                x: (rect.minX - padX) / scale,
                y: (rect.minY - padY) / scale,
                width: rect.width / scale,
                height: rect.height / scale
            )
        }
    }

    let loadError: String?

    private let model: MLModel?
    private let inputName: String
    private let inputWidth: Int
    private let inputHeight: Int
    private let inputBuffer: CVPixelBuffer?
    private let label: String
    private let ciContext = CIContext(options: [.cacheIntermediates: false])

    private let stateLock = NSLock()
    private var lastLockedVisionAim: CGPoint?
    private var lastLockTimestamp: CFAbsoluteTime = 0

    init(model detectionModel: DetectionModel) {
        self.label = detectionModel.shortName

        guard let resourceName = detectionModel.resourceName else {
            self.model = nil
            self.inputName = ""
            self.inputWidth = 0
            self.inputHeight = 0
            self.inputBuffer = nil
            self.loadError = "Model \(detectionModel.shortName) nie korzysta z Core ML."
            return
        }

        guard let url = Bundle.main.url(forResource: resourceName, withExtension: "mlmodelc") else {
            self.model = nil
            self.inputName = ""
            self.inputWidth = 0
            self.inputHeight = 0
            self.inputBuffer = nil
            self.loadError = "Nie znaleziono modelu \(resourceName).mlmodelc w paczce aplikacji."
            return
        }

        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            let mlModel = try MLModel(contentsOf: url, configuration: config)

            guard let (name, description) = mlModel.modelDescription.inputDescriptionsByName
                .first(where: { $0.value.type == .image }),
                  let constraint = description.imageConstraint else {
                throw NSError(
                    domain: "YOLODetector",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "Model nie ma wejścia obrazowego."]
                )
            }

            var buffer: CVPixelBuffer?
            let attributes: [CFString: Any] = [
                kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
                kCVPixelBufferMetalCompatibilityKey: true
            ]
            let status = CVPixelBufferCreate(
                kCFAllocatorDefault,
                constraint.pixelsWide,
                constraint.pixelsHigh,
                kCVPixelFormatType_32BGRA,
                attributes as CFDictionary,
                &buffer
            )
            guard status == kCVReturnSuccess, let buffer else {
                throw NSError(
                    domain: "YOLODetector",
                    code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "Nie udało się utworzyć bufora wejściowego."]
                )
            }

            self.model = mlModel
            self.inputName = name
            self.inputWidth = constraint.pixelsWide
            self.inputHeight = constraint.pixelsHigh
            self.inputBuffer = buffer
            self.loadError = nil
        } catch {
            self.model = nil
            self.inputName = ""
            self.inputWidth = 0
            self.inputHeight = 0
            self.inputBuffer = nil
            self.loadError = "Błąd ładowania modelu \(detectionModel.shortName): \(error.localizedDescription)"
        }
    }

    func resetTrackingLock() {
        stateLock.lock()
        lastLockedVisionAim = nil
        lastLockTimestamp = 0
        stateLock.unlock()
    }

    /// Runs synchronous inference on the caller's serial vision queue.
    /// Frames are expected upright (`orientation == .up`), which `CameraManager` guarantees.
    func detectPerson(
        in pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation = .up,
        confidenceThreshold: Float = 0.50
    ) -> PersonDetector.DetectionOutput? {
        guard let model, let inputBuffer else { return nil }

        let start = CFAbsoluteTimeGetCurrent()
        let letterbox = render(pixelBuffer, into: inputBuffer)

        guard let provider = try? MLDictionaryFeatureProvider(
                dictionary: [inputName: MLFeatureValue(pixelBuffer: inputBuffer)]
              ),
              let output = try? model.prediction(from: provider),
              let array = Self.firstMultiArray(in: output) else {
            return nil
        }

        let candidates = Self.nonMaxSuppression(
            Self.decode(array, confidenceThreshold: confidenceThreshold)
        )

        let now = CFAbsoluteTimeGetCurrent()
        let previousAim = activePreviousAim(now: now)

        var best: PersonDetector.DetectionOutput?
        var bestScore: Float = -.greatestFiniteMagnitude
        var bestAim: CGPoint?

        for candidate in candidates {
            let sourceBox = letterbox.toSource(candidate.box)
            let sourceKeypoints = candidate.keypoints.map {
                Keypoint(location: letterbox.toSource($0.location), confidence: $0.confidence)
            }

            let chestSource: CGPoint
            let usedKeypoints: Bool
            if let chest = Self.chestPoint(keypoints: sourceKeypoints) {
                chestSource = chest
                usedKeypoints = true
            } else {
                chestSource = Self.boxChestPoint(in: sourceBox)
                usedKeypoints = false
            }

            // Normalize to [0, 1] (top-left origin) then flip Y into Vision's bottom-left space.
            let width = letterbox.sourceWidth
            let height = letterbox.sourceHeight
            let aimX = min(max(chestSource.x / width, 0.005), 0.995)
            let aimYTop = min(max(chestSource.y / height, 0.005), 0.995)
            let visionAim = CGPoint(x: aimX, y: 1.0 - aimYTop)

            let normBox = Self.clampUnit(
                CGRect(
                    x: sourceBox.minX / width,
                    y: sourceBox.minY / height,
                    width: sourceBox.width / width,
                    height: sourceBox.height / height
                )
            )
            let visionBox = CGRect(
                x: normBox.minX,
                y: 1.0 - normBox.maxY,
                width: normBox.width,
                height: normBox.height
            )

            let area = Float(normBox.width * normBox.height)
            var score = candidate.score + 0.10 * min(area * 2.0, 1.0)
            if let previousAim {
                let dx = Float(visionAim.x - previousAim.x)
                let dy = Float(visionAim.y - previousAim.y)
                let dist = sqrtf(dx * dx + dy * dy)
                score += 0.35 * max(0.0, 1.0 - dist / 0.35)
            }

            if score > bestScore {
                bestScore = score
                bestAim = visionAim
                best = PersonDetector.DetectionOutput(
                    boundingBox: visionBox,
                    aimPoint: visionAim,
                    verticalAimRatio: 0.30,
                    confidence: candidate.score,
                    sourceLabel: usedKeypoints ? label : "\(label) (box)",
                    procMs: 0
                )
            }
        }

        let elapsedMs = Int(((CFAbsoluteTimeGetCurrent() - start) * 1000.0).rounded())
        let clampedMs = min(255, max(0, elapsedMs))

        if let best, let bestAim {
            recordLock(visionAim: bestAim, timestamp: now)
            return PersonDetector.DetectionOutput(
                boundingBox: best.boundingBox,
                aimPoint: best.aimPoint,
                verticalAimRatio: best.verticalAimRatio,
                confidence: best.confidence,
                sourceLabel: best.sourceLabel,
                procMs: clampedMs
            )
        }

        return PersonDetector.DetectionOutput(
            boundingBox: .zero,
            aimPoint: nil,
            verticalAimRatio: 0.30,
            confidence: 0.0,
            sourceLabel: label,
            procMs: clampedMs
        )
    }

    // MARK: - Temporal lock

    private func activePreviousAim(now: CFAbsoluteTime) -> CGPoint? {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard let aim = lastLockedVisionAim, (now - lastLockTimestamp) <= Self.lockMemoryDuration else {
            return nil
        }
        return aim
    }

    private func recordLock(visionAim: CGPoint, timestamp: CFAbsoluteTime) {
        stateLock.lock()
        lastLockedVisionAim = visionAim
        lastLockTimestamp = timestamp
        stateLock.unlock()
    }

    // MARK: - Preprocessing

    /// Letterboxes the camera frame into the (reused) model input buffer with gray padding.
    private func render(_ source: CVPixelBuffer, into target: CVPixelBuffer) -> Letterbox {
        let sourceWidth = CGFloat(CVPixelBufferGetWidth(source))
        let sourceHeight = CGFloat(CVPixelBufferGetHeight(source))
        let inWidth = CGFloat(inputWidth)
        let inHeight = CGFloat(inputHeight)

        let scale = min(inWidth / sourceWidth, inHeight / sourceHeight)
        let padX = (inWidth - sourceWidth * scale) / 2.0
        let padY = (inHeight - sourceHeight * scale) / 2.0

        let bounds = CGRect(x: 0, y: 0, width: inWidth, height: inHeight)
        let background = CIImage(color: CIColor(red: 114.0 / 255.0, green: 114.0 / 255.0, blue: 114.0 / 255.0))
            .cropped(to: bounds)
        let frame = CIImage(cvPixelBuffer: source)
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            .transformed(by: CGAffineTransform(translationX: padX, y: padY))

        ciContext.render(
            frame.composited(over: background),
            to: target,
            bounds: bounds,
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB)
        )

        return Letterbox(
            scale: scale,
            padX: padX,
            padY: padY,
            sourceWidth: sourceWidth,
            sourceHeight: sourceHeight
        )
    }

    // MARK: - Output decoding

    private static func firstMultiArray(in provider: MLFeatureProvider) -> MLMultiArray? {
        for name in provider.featureNames.sorted() {
            if let array = provider.featureValue(for: name)?.multiArrayValue {
                return array
            }
        }
        return nil
    }

    /// Decodes the raw YOLO head output (`[1, C, N]` or `[1, N, C]`) into person candidates.
    /// Channel layout: `cx, cy, w, h, person_score, [17 x (x, y, conf)]` for pose models,
    /// `cx, cy, w, h, class_scores...` (person = class 0) for detect models.
    private static func decode(_ array: MLMultiArray, confidenceThreshold: Float) -> [Candidate] {
        let shape = array.shape.map { $0.intValue }
        let strides = array.strides.map { $0.intValue }
        guard shape.count == 3 else { return [] }

        let channelsFirst = shape[1] < shape[2]
        let channels = channelsFirst ? shape[1] : shape[2]
        let anchors = channelsFirst ? shape[2] : shape[1]
        let channelStride = channelsFirst ? strides[1] : strides[2]
        let anchorStride = channelsFirst ? strides[2] : strides[1]
        guard channels >= 5 else { return [] }

        func value(_ channel: Int, _ anchor: Int) -> Float {
            array[channel * channelStride + anchor * anchorStride].floatValue
        }

        let hasKeypoints = channels >= 5 + Joint.count * 3

        var hits: [(anchor: Int, score: Float)] = []
        for anchor in 0..<anchors {
            let score = value(4, anchor)
            if score >= confidenceThreshold {
                hits.append((anchor, score))
            }
        }
        hits.sort { $0.score > $1.score }
        if hits.count > maxCandidatesBeforeNMS {
            hits.removeSubrange(maxCandidatesBeforeNMS...)
        }

        return hits.map { hit in
            let cx = CGFloat(value(0, hit.anchor))
            let cy = CGFloat(value(1, hit.anchor))
            let w = CGFloat(value(2, hit.anchor))
            let h = CGFloat(value(3, hit.anchor))
            let box = CGRect(x: cx - w / 2.0, y: cy - h / 2.0, width: w, height: h)

            var keypoints: [Keypoint] = []
            if hasKeypoints {
                keypoints.reserveCapacity(Joint.count)
                for k in 0..<Joint.count {
                    let base = 5 + k * 3
                    keypoints.append(
                        Keypoint(
                            location: CGPoint(
                                x: CGFloat(value(base, hit.anchor)),
                                y: CGFloat(value(base + 1, hit.anchor))
                            ),
                            confidence: value(base + 2, hit.anchor)
                        )
                    )
                }
            }
            return Candidate(box: box, score: hit.score, keypoints: keypoints)
        }
    }

    private static func nonMaxSuppression(_ candidates: [Candidate]) -> [Candidate] {
        var kept: [Candidate] = []
        for candidate in candidates.sorted(by: { $0.score > $1.score }) {
            let overlaps = kept.contains { iou($0.box, candidate.box) > nmsIoUThreshold }
            if !overlaps { kept.append(candidate) }
        }
        return kept
    }

    static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        guard !inter.isNull, !inter.isEmpty else { return 0 }
        let interArea = inter.width * inter.height
        let union = a.width * a.height + b.width * b.height - interArea
        return union > 0 ? interArea / union : 0
    }

    // MARK: - Chest geometry

    /// Estimates the chest (sternum) from COCO keypoints, in the same coordinate space as the input.
    /// - Both shoulders + at least one hip: `chestRatio` of the way from the shoulders towards the hips.
    /// - Only shoulders (hips hidden, e.g. desk): a point below the shoulder line scaled by shoulder width.
    /// - Otherwise `nil` (caller falls back to box proportions).
    static func chestPoint(
        keypoints: [Keypoint],
        minConfidence: Float = keypointConfidenceThreshold
    ) -> CGPoint? {
        guard keypoints.count >= Joint.count else { return nil }

        func point(_ index: Int) -> CGPoint? {
            keypoints[index].confidence >= minConfidence ? keypoints[index].location : nil
        }

        guard let leftShoulder = point(Joint.leftShoulder),
              let rightShoulder = point(Joint.rightShoulder) else {
            return nil
        }

        let shoulderMid = CGPoint(
            x: (leftShoulder.x + rightShoulder.x) / 2.0,
            y: (leftShoulder.y + rightShoulder.y) / 2.0
        )
        let shoulderVector = CGVector(
            dx: rightShoulder.x - leftShoulder.x,
            dy: rightShoulder.y - leftShoulder.y
        )
        let shoulderWidth = hypot(shoulderVector.dx, shoulderVector.dy)
        guard shoulderWidth > 1.0 else { return nil }

        let leftHip = point(Joint.leftHip)
        let rightHip = point(Joint.rightHip)

        var torso: CGVector?
        if let leftHip, let rightHip {
            torso = CGVector(
                dx: (leftHip.x + rightHip.x) / 2.0 - shoulderMid.x,
                dy: (leftHip.y + rightHip.y) / 2.0 - shoulderMid.y
            )
        } else if let leftHip {
            torso = CGVector(dx: leftHip.x - leftShoulder.x, dy: leftHip.y - leftShoulder.y)
        } else if let rightHip {
            torso = CGVector(dx: rightHip.x - rightShoulder.x, dy: rightHip.y - rightShoulder.y)
        }

        if let torso, hypot(torso.dx, torso.dy) >= 0.5 * shoulderWidth {
            return CGPoint(
                x: shoulderMid.x + chestRatio * torso.dx,
                y: shoulderMid.y + chestRatio * torso.dy
            )
        }

        // Hips hidden: go "down" perpendicular to the shoulder line, away from the head.
        var down = CGVector(dx: -shoulderVector.dy, dy: shoulderVector.dx)
        if let nose = point(Joint.nose) {
            let awayFromHead = down.dx * (shoulderMid.x - nose.x) + down.dy * (shoulderMid.y - nose.y)
            if awayFromHead < 0 { down = CGVector(dx: -down.dx, dy: -down.dy) }
        } else if down.dy < 0 {
            down = CGVector(dx: -down.dx, dy: -down.dy)
        }
        let length = hypot(down.dx, down.dy)
        guard length > 0 else { return nil }

        // Shoulder-to-hip distance is roughly 1.3x the shoulder width.
        let offset = chestRatio * 1.3 * shoulderWidth
        return CGPoint(
            x: shoulderMid.x + down.dx / length * offset,
            y: shoulderMid.y + down.dy / length * offset
        )
    }

    /// Chest estimate from a person box alone. Standing full-body boxes are tall (chest ~25% from the top);
    /// seated / upper-body boxes are squarer (chest ~40% from the top).
    static func boxChestRatio(aspect: CGFloat) -> CGFloat {
        let tall: CGFloat = 2.2
        let square: CGFloat = 1.2
        let t = min(max((aspect - square) / (tall - square), 0.0), 1.0)
        return 0.40 + (0.25 - 0.40) * t
    }

    static func boxChestPoint(in box: CGRect) -> CGPoint {
        let aspect = box.width > 0 ? box.height / box.width : 2.0
        return CGPoint(x: box.midX, y: box.minY + boxChestRatio(aspect: aspect) * box.height)
    }

    private static func clampUnit(_ rect: CGRect) -> CGRect {
        let minX = min(max(rect.minX, 0.0), 1.0)
        let minY = min(max(rect.minY, 0.0), 1.0)
        let maxX = min(max(rect.maxX, minX), 1.0)
        let maxY = min(max(rect.maxY, minY), 1.0)
        return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
    }
}
