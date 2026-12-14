import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Vision

/// Common interface for all person-detection back-ends (Apple Vision, YOLO Core ML models).
/// Implementations are called synchronously from the camera's serial vision queue.
protocol PersonDetecting: AnyObject {
    /// Non-nil when the back-end could not be initialised (e.g. missing Core ML model).
    var loadError: String? { get }

    func detectPerson(
        in pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation,
        confidenceThreshold: Float
    ) -> PersonDetector.DetectionOutput?

    func resetTrackingLock()
}

/// Native Apple Vision person detector combining:
/// 1. `VNDetectHumanRectanglesRequest` (full-body & upper-body silhouettes for long range, back views, and desk/partial occlusion)
/// 2. `VNDetectHumanBodyPoseRequest` (2D skeleton joints to lock aim directly onto the chest/sternum instead of waving arms)
/// 3. `VNDetectFaceRectanglesRequest` (close-up fallback when standing right in front of the camera)
final class PersonDetector: PersonDetecting {
    /// Apple Vision needs no model files, so initialisation cannot fail.
    let loadError: String? = nil

    struct DetectionOutput: Equatable {
        /// Normalized bounding box in Vision's bottom-left `[0, 1]` coordinate space.
        let boundingBox: CGRect
        /// Optional anatomical chest/torso aim point in Vision's bottom-left `[0, 1]` coordinate space.
        let aimPoint: CGPoint?
        /// Fallback vertical aim ratio from top of box when `aimPoint` is nil.
        let verticalAimRatio: CGFloat
        /// Detection confidence `[0, 1]`.
        let confidence: Float
        /// Active Vision signal label (`"pose"`, `"body"`, `"upper"`, `"face"`).
        let sourceLabel: String
        /// Total Vision processing latency in milliseconds (`0...255`).
        let procMs: Int
    }

    struct HumanBoxInput: Equatable {
        let boundingBox: CGRect
        let confidence: Float
        let upperBodyOnly: Bool
    }

    struct JointSample: Equatable {
        let location: CGPoint
        let confidence: Float
    }

    struct PoseSummary: Equatable {
        let boundingBox: CGRect
        let aimPoint: CGPoint
        let confidence: Float
        let coreJointCount: Int
    }

    struct SelectedTarget: Equatable {
        let boundingBox: CGRect
        let aimPoint: CGPoint?
        let effectiveVisionAim: CGPoint
        let verticalAimRatio: CGFloat
        let confidence: Float
        let sourceLabel: String
    }

    /// Maximum age (seconds) of the previous target lock used to keep tracking on the same person.
    private static let lockMemoryDuration: CFAbsoluteTime = 1.0
    /// Minimum confidence for individual body-pose joints.
    private static let minJointConfidence: Float = 0.20

    private let fullBodyRequest: VNDetectHumanRectanglesRequest = {
        let request = VNDetectHumanRectanglesRequest()
        request.revision = VNDetectHumanRectanglesRequestRevision2
        request.upperBodyOnly = false
        return request
    }()

    private let upperBodyRequest: VNDetectHumanRectanglesRequest = {
        let request = VNDetectHumanRectanglesRequest()
        request.revision = VNDetectHumanRectanglesRequestRevision2
        request.upperBodyOnly = true
        return request
    }()

    private let bodyPoseRequest: VNDetectHumanBodyPoseRequest = {
        let request = VNDetectHumanBodyPoseRequest()
        request.revision = VNDetectHumanBodyPoseRequestRevision1
        return request
    }()

    private let faceRequest = VNDetectFaceRectanglesRequest()

    private let stateLock = NSLock()
    private var lastLockedVisionAim: CGPoint?
    private var lastLockTimestamp: CFAbsoluteTime = 0

    func resetTrackingLock() {
        stateLock.lock()
        lastLockedVisionAim = nil
        lastLockTimestamp = 0
        stateLock.unlock()
    }

    /// Runs synchronous Apple Vision inference on the caller's serial `visionQueue`.
    func detectPerson(
        in pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation = .up,
        confidenceThreshold: Float = 0.50
    ) -> DetectionOutput? {
        let start = CFAbsoluteTimeGetCurrent()
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])

        var anyRequestSucceeded = false
        if (try? handler.perform([upperBodyRequest, bodyPoseRequest])) != nil {
            anyRequestSucceeded = true
        } else {
            if (try? handler.perform([upperBodyRequest])) != nil { anyRequestSucceeded = true }
            if (try? handler.perform([bodyPoseRequest])) != nil { anyRequestSucceeded = true }
        }
        if (try? handler.perform([fullBodyRequest])) != nil {
            anyRequestSucceeded = true
        }

        guard anyRequestSucceeded else { return nil }

        let prefilterThreshold = max(0.15, confidenceThreshold * 0.6)
        var humanBoxes: [HumanBoxInput] = []

        if let fullResults = fullBodyRequest.results {
            for obs in fullResults where obs.confidence >= prefilterThreshold {
                humanBoxes.append(
                    HumanBoxInput(
                        boundingBox: obs.boundingBox,
                        confidence: obs.confidence,
                        upperBodyOnly: false
                    )
                )
            }
        }

        if let upperResults = upperBodyRequest.results {
            for obs in upperResults where obs.confidence >= prefilterThreshold {
                humanBoxes.append(
                    HumanBoxInput(
                        boundingBox: obs.boundingBox,
                        confidence: obs.confidence,
                        upperBodyOnly: true
                    )
                )
            }
        }

        var poses: [PoseSummary] = []
        if let poseResults = bodyPoseRequest.results {
            for obs in poseResults {
                if let summary = Self.extractPoseSummary(from: obs, minJointConfidence: Self.minJointConfidence) {
                    poses.append(summary)
                }
            }
        }

        let now = CFAbsoluteTimeGetCurrent()
        let previousAim = activePreviousAim(now: now)

        var selected = Self.selectBestCandidate(
            humanBoxes: humanBoxes,
            poses: poses,
            confidenceThreshold: confidenceThreshold,
            previousAimPoint: previousAim
        )

        // Close-up fallback when user stands very close to the camera and shoulders leave the frame.
        if selected == nil, (try? handler.perform([faceRequest])) != nil, let faces = faceRequest.results {
            selected = Self.selectCloseUpFaceFallback(
                faces: faces.map { ($0.boundingBox, $0.confidence) },
                confidenceThreshold: confidenceThreshold,
                previousAimPoint: previousAim
            )
        }

        let elapsedMs = Int(((CFAbsoluteTimeGetCurrent() - start) * 1000.0).rounded())
        let clampedMs = min(255, max(0, elapsedMs))

        if let selected {
            recordLock(visionAim: selected.effectiveVisionAim, timestamp: now)
            return DetectionOutput(
                boundingBox: selected.boundingBox,
                aimPoint: selected.aimPoint,
                verticalAimRatio: selected.verticalAimRatio,
                confidence: selected.confidence,
                sourceLabel: selected.sourceLabel,
                procMs: clampedMs
            )
        }

        return DetectionOutput(
            boundingBox: .zero,
            aimPoint: nil,
            verticalAimRatio: 0.30,
            confidence: 0.0,
            sourceLabel: "person",
            procMs: clampedMs
        )
    }

    // MARK: - Temporal Lock State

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

    // MARK: - Pose Keypoint Geometry

    private static func extractPoseSummary(
        from observation: VNHumanBodyPoseObservation,
        minJointConfidence: Float
    ) -> PoseSummary? {
        guard let rawPoints = try? observation.recognizedPoints(.all) else { return nil }
        var joints: [VNHumanBodyPoseObservation.JointName: JointSample] = [:]
        joints.reserveCapacity(rawPoints.count)
        for (name, point) in rawPoints where point.confidence >= minJointConfidence {
            joints[name] = JointSample(location: point.location, confidence: point.confidence)
        }
        return summarizePose(joints: joints, minJointConfidence: minJointConfidence)
    }

    /// Computes an anatomical chest/upper-torso aim point and padded bounding box from Vision 2D body joints.
    static func summarizePose(
        joints: [VNHumanBodyPoseObservation.JointName: JointSample],
        minJointConfidence: Float = 0.20
    ) -> PoseSummary? {
        let valid = joints.filter { _, sample in
            sample.confidence >= minJointConfidence &&
            sample.location.x.isFinite && sample.location.y.isFinite &&
            sample.location.x >= 0.0 && sample.location.x <= 1.0 &&
            sample.location.y >= 0.0 && sample.location.y <= 1.0
        }

        let coreJointNames: [VNHumanBodyPoseObservation.JointName] = [
            .neck, .leftShoulder, .rightShoulder,
            .root, .leftHip, .rightHip,
            .nose, .leftEye, .rightEye, .leftEar, .rightEar
        ]
        let validCore = coreJointNames.compactMap { valid[$0] }
        guard validCore.count >= 2 else { return nil }

        let topConfidences = validCore.map(\.confidence).sorted(by: >).prefix(4)
        let poseConfidence = topConfidences.reduce(0.0, +) / Float(topConfidences.count)

        let upperTorso = weightedLocation(
            in: valid,
            weights: [(.neck, 1.2), (.leftShoulder, 1.0), (.rightShoulder, 1.0)]
        )
        let lowerTorso = weightedLocation(
            in: valid,
            weights: [(.root, 1.2), (.leftHip, 1.0), (.rightHip, 1.0)]
        )
        let headCenter = weightedLocation(
            in: valid,
            weights: [(.nose, 1.2), (.leftEye, 1.0), (.rightEye, 1.0), (.leftEar, 0.8), (.rightEar, 0.8)]
        )

        let rawAim: CGPoint
        if let upperTorso, let lowerTorso {
            // 28% down from shoulders/neck toward hips -> center of chest (sternum), immune to waving arms.
            rawAim = CGPoint(
                x: 0.72 * upperTorso.x + 0.28 * lowerTorso.x,
                y: 0.72 * upperTorso.y + 0.28 * lowerTorso.y
            )
        } else if let upperTorso, let headCenter {
            // Hips occluded (desk/close-up): shift below shoulders by ~55% of head-to-shoulder height.
            let headToShoulder = max(0.02, headCenter.y - upperTorso.y)
            rawAim = CGPoint(
                x: upperTorso.x,
                y: upperTorso.y - 0.55 * headToShoulder
            )
        } else if let upperTorso {
            rawAim = CGPoint(x: upperTorso.x, y: upperTorso.y - 0.04)
        } else if let headCenter, let lowerTorso {
            rawAim = CGPoint(
                x: 0.62 * headCenter.x + 0.38 * lowerTorso.x,
                y: 0.62 * headCenter.y + 0.38 * lowerTorso.y
            )
        } else if let headCenter {
            rawAim = headCenter
        } else if let lowerTorso {
            rawAim = lowerTorso
        } else {
            return nil
        }

        let clampedAim = CGPoint(
            x: min(max(rawAim.x, 0.01), 0.99),
            y: min(max(rawAim.y, 0.01), 0.99)
        )

        var minX = clampedAim.x
        var maxX = clampedAim.x
        var minY = clampedAim.y
        var maxY = clampedAim.y

        for sample in valid.values {
            minX = min(minX, sample.location.x)
            maxX = max(maxX, sample.location.x)
            minY = min(minY, sample.location.y)
            maxY = max(maxY, sample.location.y)
        }

        let spanX = max(maxX - minX, 0.08)
        let spanY = max(maxY - minY, 0.12)
        let padX = max(0.03, spanX * 0.20)
        let padTop = max(0.04, spanY * 0.18)
        let padBottom = max(0.03, spanY * 0.12)

        let boxMinX = max(0.0, minX - padX)
        let boxMaxX = min(1.0, maxX + padX)
        let boxMinY = max(0.0, minY - padBottom)
        let boxMaxY = min(1.0, maxY + padTop)

        let paddedBox = CGRect(
            x: boxMinX,
            y: boxMinY,
            width: max(0.02, boxMaxX - boxMinX),
            height: max(0.02, boxMaxY - boxMinY)
        )

        return PoseSummary(
            boundingBox: paddedBox,
            aimPoint: clampedAim,
            confidence: poseConfidence,
            coreJointCount: validCore.count
        )
    }

    private static func weightedLocation(
        in joints: [VNHumanBodyPoseObservation.JointName: JointSample],
        weights: [(VNHumanBodyPoseObservation.JointName, CGFloat)]
    ) -> CGPoint? {
        var sumX: CGFloat = 0
        var sumY: CGFloat = 0
        var totalWeight: CGFloat = 0

        for (name, multiplier) in weights {
            guard let sample = joints[name] else { continue }
            let w = CGFloat(sample.confidence) * multiplier
            sumX += sample.location.x * w
            sumY += sample.location.y * w
            totalWeight += w
        }

        guard totalWeight > 0 else { return nil }
        return CGPoint(x: sumX / totalWeight, y: sumY / totalWeight)
    }

    // MARK: - Multi-Signal Candidate Fusion & Target Selection

    private struct WorkingCandidate {
        var boundingBox: CGRect
        var aimPoint: CGPoint?
        var verticalAimRatio: CGFloat
        var confidence: Float
        var isFullBody: Bool
        var sourceLabel: String
    }

    static func selectBestCandidate(
        humanBoxes: [HumanBoxInput],
        poses: [PoseSummary],
        confidenceThreshold: Float,
        previousAimPoint: CGPoint?
    ) -> SelectedTarget? {
        var candidates: [WorkingCandidate] = []

        let fullBodies = humanBoxes.filter { !$0.upperBodyOnly }
        let upperBodies = humanBoxes.filter { $0.upperBodyOnly }

        for full in fullBodies {
            candidates.append(
                WorkingCandidate(
                    boundingBox: clampUnitRect(full.boundingBox),
                    aimPoint: nil,
                    verticalAimRatio: 0.30,
                    confidence: full.confidence,
                    isFullBody: true,
                    sourceLabel: "body"
                )
            )
        }

        // Merge upper-body boxes into matching full-body boxes, or add standalone upper-body detections.
        for upper in upperBodies {
            let uBox = clampUnitRect(upper.boundingBox)
            var bestMatchIndex: Int?
            var bestContainment: CGFloat = 0.0

            for idx in candidates.indices where candidates[idx].isFullBody {
                let fBox = candidates[idx].boundingBox
                let containment = containmentRatio(inner: uBox, outer: fBox)
                let centerDeltaX = abs(uBox.midX - fBox.midX)
                let maxW = max(uBox.width, fBox.width)
                if containment >= 0.60 && centerDeltaX <= 0.30 * maxW && containment > bestContainment {
                    bestContainment = containment
                    bestMatchIndex = idx
                }
            }

            if let idx = bestMatchIndex {
                candidates[idx].confidence = max(candidates[idx].confidence, upper.confidence)
                candidates[idx].boundingBox = clampUnitRect(candidates[idx].boundingBox.union(uBox))
                // Average full-body chest line (30% from top) with upper-body chest line (55% from top) as box aim fallback.
                let fullBox = candidates[idx].boundingBox
                let fullChest = CGPoint(x: fullBox.midX, y: fullBox.maxY - 0.30 * fullBox.height)
                let upperChest = CGPoint(x: uBox.midX, y: uBox.maxY - 0.55 * uBox.height)
                candidates[idx].aimPoint = CGPoint(
                    x: 0.5 * (fullChest.x + upperChest.x),
                    y: 0.5 * (fullChest.y + upperChest.y)
                )
            } else {
                candidates.append(
                    WorkingCandidate(
                        boundingBox: uBox,
                        aimPoint: nil,
                        verticalAimRatio: 0.55,
                        confidence: upper.confidence,
                        isFullBody: false,
                        sourceLabel: "upper"
                    )
                )
            }
        }

        // Fuse 2D body-pose skeletons into overlapping human boxes (replacing box aim with exact chest keypoints).
        for pose in poses {
            var bestMatchIndex: Int?
            var bestOverlapScore: CGFloat = 0.0

            for idx in candidates.indices {
                let cBox = candidates[idx].boundingBox
                let expandedBox = cBox.insetBy(dx: -0.08 * cBox.width, dy: -0.08 * cBox.height)
                let containsChest = expandedBox.contains(pose.aimPoint)
                let overlap = overlapMinAreaRatio(pose.boundingBox, cBox)

                if containsChest || overlap >= 0.45 {
                    let score = overlap + (containsChest ? 0.50 : 0.0)
                    if score > bestOverlapScore {
                        bestOverlapScore = score
                        bestMatchIndex = idx
                    }
                }
            }

            if let idx = bestMatchIndex {
                candidates[idx].aimPoint = pose.aimPoint
                candidates[idx].confidence = max(candidates[idx].confidence, pose.confidence)
                candidates[idx].sourceLabel = "pose"
                if !candidates[idx].isFullBody && pose.boundingBox.height > candidates[idx].boundingBox.height * 1.25 {
                    candidates[idx].boundingBox = clampUnitRect(candidates[idx].boundingBox.union(pose.boundingBox))
                }
            } else {
                candidates.append(
                    WorkingCandidate(
                        boundingBox: clampUnitRect(pose.boundingBox),
                        aimPoint: pose.aimPoint,
                        verticalAimRatio: 0.30,
                        confidence: pose.confidence,
                        isFullBody: false,
                        sourceLabel: "pose"
                    )
                )
            }
        }

        let qualified = candidates.filter { $0.confidence >= confidenceThreshold }
        guard !qualified.isEmpty else { return nil }

        var bestTarget: SelectedTarget?
        var bestScore: Float = -.greatestFiniteMagnitude

        for candidate in qualified {
            let effectiveAim = candidate.aimPoint ?? CGPoint(
                x: candidate.boundingBox.midX,
                y: candidate.boundingBox.maxY - candidate.verticalAimRatio * candidate.boundingBox.height
            )

            let area = Float(candidate.boundingBox.width * candidate.boundingBox.height)
            var score = candidate.confidence + 0.10 * min(area * 2.0, 1.0)
            if candidate.sourceLabel == "pose" {
                score += 0.05
            }

            if let prev = previousAimPoint {
                let dx = Float(effectiveAim.x - prev.x)
                let dy = Float(effectiveAim.y - prev.y)
                let dist = sqrtf(dx * dx + dy * dy)
                let proximityBonus: Float = 0.35 * max(0.0, 1.0 - dist / 0.35)
                score += proximityBonus
            }

            if score > bestScore {
                bestScore = score
                bestTarget = SelectedTarget(
                    boundingBox: candidate.boundingBox,
                    aimPoint: candidate.aimPoint,
                    effectiveVisionAim: effectiveAim,
                    verticalAimRatio: candidate.verticalAimRatio,
                    confidence: candidate.confidence,
                    sourceLabel: candidate.sourceLabel
                )
            }
        }

        return bestTarget
    }

    static func selectCloseUpFaceFallback(
        faces: [(boundingBox: CGRect, confidence: Float)],
        confidenceThreshold: Float,
        previousAimPoint: CGPoint?
    ) -> SelectedTarget? {
        // Ignore tiny background faces (< 7% frame height); close-up users easily exceed this size.
        let validFaces = faces.filter { $0.confidence >= confidenceThreshold && $0.boundingBox.height >= 0.07 }
        guard !validFaces.isEmpty else { return nil }

        var bestTarget: SelectedTarget?
        var bestScore: Float = -.greatestFiniteMagnitude

        for face in validFaces {
            let box = clampUnitRect(face.boundingBox)
            let aim = CGPoint(x: box.midX, y: box.midY)
            var score = face.confidence + 0.15 * Float(min(box.width * box.height * 4.0, 1.0))

            if let prev = previousAimPoint {
                let dx = Float(aim.x - prev.x)
                let dy = Float(aim.y - prev.y)
                let dist = sqrtf(dx * dx + dy * dy)
                score += 0.30 * max(0.0, 1.0 - dist / 0.35)
            }

            if score > bestScore {
                bestScore = score
                bestTarget = SelectedTarget(
                    boundingBox: box,
                    aimPoint: aim,
                    effectiveVisionAim: aim,
                    verticalAimRatio: 0.50,
                    confidence: face.confidence,
                    sourceLabel: "face"
                )
            }
        }

        return bestTarget
    }

    // MARK: - Box Helpers

    private static func clampUnitRect(_ rect: CGRect) -> CGRect {
        let minX = min(max(rect.minX, 0.0), 1.0)
        let minY = min(max(rect.minY, 0.0), 1.0)
        let maxX = min(max(rect.maxX, minX), 1.0)
        let maxY = min(max(rect.maxY, minY), 1.0)
        return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
    }

    private static func containmentRatio(inner: CGRect, outer: CGRect) -> CGFloat {
        let inter = inner.intersection(outer)
        guard !inter.isNull, !inter.isEmpty else { return 0.0 }
        let innerArea = inner.width * inner.height
        guard innerArea > 1e-6 else { return 0.0 }
        return (inter.width * inter.height) / innerArea
    }

    private static func overlapMinAreaRatio(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        guard !inter.isNull, !inter.isEmpty else { return 0.0 }
        let minArea = min(a.width * a.height, b.width * b.height)
        guard minArea > 1e-6 else { return 0.0 }
        return (inter.width * inter.height) / minArea
    }
}
