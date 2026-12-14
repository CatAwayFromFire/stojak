import Foundation

/// Person-detection back-ends selectable at runtime (Settings or the HUD menu).
enum DetectionModel: String, CaseIterable, Identifiable {
    case appleVision
    case yolo11xPose
    case yolo11mPose
    case yolo11xDetect

    enum Kind {
        /// Native Apple Vision pipeline (`PersonDetector`).
        case appleVision
        /// Ultralytics YOLO pose model (17 COCO keypoints -> chest from shoulders + hips).
        case yoloPose
        /// Ultralytics YOLO detection model (person box -> chest estimated from box proportions).
        case yoloDetect
    }

    var id: String { rawValue }

    static let `default`: DetectionModel = .appleVision

    var kind: Kind {
        switch self {
        case .appleVision: return .appleVision
        case .yolo11xPose, .yolo11mPose: return .yoloPose
        case .yolo11xDetect: return .yoloDetect
        }
    }

    /// Name of the compiled Core ML model (`.mlmodelc`) inside the app bundle, if any.
    var resourceName: String? {
        switch self {
        case .appleVision: return nil
        case .yolo11xPose: return "yolo11x-pose"
        case .yolo11mPose: return "yolo11m-pose"
        case .yolo11xDetect: return "yolo11x"
        }
    }

    var displayName: String {
        switch self {
        case .appleVision: return "Apple Vision (sylwetka + poza)"
        case .yolo11xPose: return "YOLO11x-Pose (najdokładniejszy)"
        case .yolo11mPose: return "YOLO11m-Pose (zbalansowany)"
        case .yolo11xDetect: return "YOLO11x Detect (ramka osoby)"
        }
    }

    /// Compact label used in the HUD and the detection badge.
    var shortName: String {
        switch self {
        case .appleVision: return "Vision"
        case .yolo11xPose: return "YOLO11x-pose"
        case .yolo11mPose: return "YOLO11m-pose"
        case .yolo11xDetect: return "YOLO11x"
        }
    }

    var details: String {
        switch self {
        case .appleVision:
            return "Natywny Apple Vision: szkielet 2D + sylwetka + twarz. Najszybszy; punkt na klatce piersiowej z barków i bioder."
        case .yolo11xPose:
            return "Największy model pozy YOLO11 (17 punktów ciała). Punkt na klatce piersiowej z barków i bioder. Wolniejszy, ale bardzo dokładny."
        case .yolo11mPose:
            return "Średni model pozy YOLO11. Punkt na klatce piersiowej z barków i bioder. Dobry kompromis dokładność / szybkość."
        case .yolo11xDetect:
            return "Największy detektor YOLO11 (tylko ramka osoby). Punkt na klatce piersiowej szacowany z proporcji ramki."
        }
    }
}
