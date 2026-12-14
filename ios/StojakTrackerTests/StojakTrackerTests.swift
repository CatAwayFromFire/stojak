import CoreVideo
import Vision
import XCTest
@testable import StojakTracker

final class StojakTrackerTests: XCTestCase {
    func testYOLOCommandPacketVisibleTargetMatchesPythonStruct() {
        let angleX: Float = 12.5
        let angleY: Float = -4.25
        let packet = YOLOCommandPacket(angleX: angleX, angleY: angleY, targetFound: true, procMs: 27)
        let data = packet.encode()

        XCTAssertEqual(data.count, 10)
        XCTAssertEqual(readLittleEndianFloat(data, offset: 0), angleX, accuracy: 1e-6)
        XCTAssertEqual(readLittleEndianFloat(data, offset: 4), angleY, accuracy: 1e-6)
        XCTAssertEqual(data[8], 0x00)
        XCTAssertEqual(data[9], 27)
    }

    func testYOLOCommandPacketLostTargetAndProcMsClamping() {
        let packetHigh = YOLOCommandPacket(angleX: 15.0, angleY: 8.0, targetFound: false, procMs: 999)
        let dataHigh = packetHigh.encode()

        XCTAssertEqual(dataHigh.count, 10)
        XCTAssertEqual(readLittleEndianFloat(dataHigh, offset: 0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(readLittleEndianFloat(dataHigh, offset: 4), 0.0, accuracy: 1e-6)
        XCTAssertEqual(dataHigh[8], 0x80)
        XCTAssertEqual(dataHigh[9], 255)

        let packetLow = YOLOCommandPacket(angleX: 1.0, angleY: 1.0, targetFound: true, procMs: -12)
        let dataLow = packetLow.encode()
        XCTAssertEqual(dataLow[8], 0x00)
        XCTAssertEqual(dataLow[9], 0)
    }

    func testHomeGPSPacketMatchesFirmwareStruct() {
        let lat: Float = 50.0600
        let lon: Float = 19.9400
        let az: Float = 45.0

        let packetTrue = HomeGPSPacket(latitude: lat, longitude: lon, azimuth: az, homing: true)
        let dataTrue = packetTrue.encode()
        XCTAssertEqual(dataTrue.count, 13)
        XCTAssertEqual(readLittleEndianFloat(dataTrue, offset: 0), lat, accuracy: 1e-5)
        XCTAssertEqual(readLittleEndianFloat(dataTrue, offset: 4), lon, accuracy: 1e-5)
        XCTAssertEqual(readLittleEndianFloat(dataTrue, offset: 8), az, accuracy: 1e-5)
        XCTAssertEqual(dataTrue[12], 1)

        let packetFalse = HomeGPSPacket(latitude: lat, longitude: lon, azimuth: az, homing: false)
        XCTAssertEqual(packetFalse.encode()[12], 0)
    }

    func testComputeAimCenterBoxAndUpperTorsoOffset() {
        // Box centered in frame: x in [0.4, 0.6], Vision y in [0.25, 0.75] (height = 0.5, top-left minY = 0.25).
        // Aim cy = 0.25 + 0.3 * 0.5 = 0.40 => offset from 0.5 is -0.10 => angleY = -0.10 * 46 = -4.6 deg.
        let visionBox = CGRect(x: 0.4, y: 0.25, width: 0.2, height: 0.5)
        let aim = TrackingGeometry.computeAim(
            visionBoundingBox: visionBox,
            confidence: 0.85,
            fovX: 57.0,
            fovY: 46.0
        )

        XCTAssertEqual(aim.topLeftBox.minX, 0.4, accuracy: 1e-6)
        XCTAssertEqual(aim.topLeftBox.minY, 0.25, accuracy: 1e-6)
        XCTAssertEqual(aim.aimPoint.x, 0.5, accuracy: 1e-6)
        XCTAssertEqual(aim.aimPoint.y, 0.4, accuracy: 1e-6)
        XCTAssertEqual(aim.angleX, 0.0, accuracy: 1e-4)
        XCTAssertEqual(aim.angleY, -4.6, accuracy: 1e-4)
    }

    func testComputeAimTopRightVisionBoxAndInversion() {
        // Top-right in Vision bottom-left coords: minX=0.6, minY=0.6, width=0.2, height=0.2
        // Top-left box: minY = 1.0 - 0.8 = 0.2, cx = 0.7, cy = 0.2 + 0.3*0.2 = 0.26
        let visionBox = CGRect(x: 0.6, y: 0.6, width: 0.2, height: 0.2)
        let aim = TrackingGeometry.computeAim(
            visionBoundingBox: visionBox,
            confidence: 0.9,
            fovX: 60.0,
            fovY: 40.0
        )

        XCTAssertEqual(aim.angleX, (0.7 - 0.5) * 60.0, accuracy: 1e-4) // +12 deg (right)
        XCTAssertEqual(aim.angleY, (0.26 - 0.5) * 40.0, accuracy: 1e-4) // -9.6 deg (above center)

        let inverted = TrackingGeometry.computeAim(
            visionBoundingBox: visionBox,
            confidence: 0.9,
            fovX: 60.0,
            fovY: 40.0,
            invertX: true,
            invertY: true
        )
        XCTAssertEqual(inverted.angleX, -aim.angleX, accuracy: 1e-4)
        XCTAssertEqual(inverted.angleY, -aim.angleY, accuracy: 1e-4)
    }

    func testComputeAimUsesExplicitVisionChestPoint() {
        let visionBox = CGRect(x: 0.30, y: 0.20, width: 0.50, height: 0.60)
        // Torso centered at x=0.50, Vision y=0.60 (top-left y = 0.40) even though box extends right due to arm.
        let chestVisionPoint = CGPoint(x: 0.50, y: 0.60)
        let aim = TrackingGeometry.computeAim(
            visionBoundingBox: visionBox,
            visionAimPoint: chestVisionPoint,
            confidence: 0.92,
            fovX: 60.0,
            fovY: 40.0,
            sourceLabel: "pose"
        )

        XCTAssertEqual(aim.aimPoint.x, 0.50, accuracy: 1e-6)
        XCTAssertEqual(aim.aimPoint.y, 0.40, accuracy: 1e-6)
        XCTAssertEqual(aim.angleX, 0.0, accuracy: 1e-4)
        XCTAssertEqual(aim.angleY, -4.0, accuracy: 1e-4)
        XCTAssertEqual(aim.sourceLabel, "pose")
    }

    func testPoseSummaryLocksOntoChestIgnoringOutstretchedArm() throws {
        let joints: [VNHumanBodyPoseObservation.JointName: PersonDetector.JointSample] = [
            .nose: .init(location: CGPoint(x: 0.50, y: 0.82), confidence: 0.90),
            .neck: .init(location: CGPoint(x: 0.50, y: 0.72), confidence: 0.88),
            .leftShoulder: .init(location: CGPoint(x: 0.44, y: 0.71), confidence: 0.85),
            .rightShoulder: .init(location: CGPoint(x: 0.56, y: 0.71), confidence: 0.85),
            .rightWrist: .init(location: CGPoint(x: 0.88, y: 0.78), confidence: 0.90), // waving arm far right
            .root: .init(location: CGPoint(x: 0.50, y: 0.46), confidence: 0.80),
            .leftHip: .init(location: CGPoint(x: 0.46, y: 0.46), confidence: 0.78),
            .rightHip: .init(location: CGPoint(x: 0.54, y: 0.46), confidence: 0.78)
        ]

        let pose = try XCTUnwrap(PersonDetector.summarizePose(joints: joints))
        // Aim X stays on the torso center (0.50), unaffected by rightWrist at x=0.88.
        XCTAssertEqual(pose.aimPoint.x, 0.50, accuracy: 0.01)
        // Aim Y sits between shoulders (~0.714) and hips (0.46), around ~0.64.
        XCTAssertGreaterThan(pose.aimPoint.y, 0.58)
        XCTAssertLessThan(pose.aimPoint.y, 0.70)
        // Display bounding box still encompasses the outstretched arm.
        XCTAssertGreaterThan(pose.boundingBox.maxX, 0.88)
    }

    func testCandidateFusionAndTemporalLockContinuity() throws {
        // Person A on left (currently tracked) and Person B on right (slightly higher confidence bystander).
        let boxes: [PersonDetector.HumanBoxInput] = [
            .init(boundingBox: CGRect(x: 0.18, y: 0.20, width: 0.20, height: 0.60), confidence: 0.78, upperBodyOnly: false),
            .init(boundingBox: CGRect(x: 0.20, y: 0.48, width: 0.16, height: 0.30), confidence: 0.82, upperBodyOnly: true),
            .init(boundingBox: CGRect(x: 0.65, y: 0.20, width: 0.20, height: 0.60), confidence: 0.86, upperBodyOnly: false)
        ]

        // Previous lock was near Person A (x=0.28, y=0.62).
        let selected = try XCTUnwrap(
            PersonDetector.selectBestCandidate(
                humanBoxes: boxes,
                poses: [],
                confidenceThreshold: 0.50,
                previousAimPoint: CGPoint(x: 0.28, y: 0.62)
            )
        )

        // Temporal lock keeps tracking Person A instead of jumping to Person B, and merges upper-body confidence (0.82).
        XCTAssertLessThan(selected.effectiveVisionAim.x, 0.40)
        XCTAssertEqual(selected.confidence, 0.82, accuracy: 1e-5)
    }

    func testPersonDetectorRunsCleanlyOnBlankPixelBuffer() throws {
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            320,
            240,
            kCVPixelFormatType_32BGRA,
            nil,
            &pixelBuffer
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pixelBuffer)

        let detector = PersonDetector()
        if let result = detector.detectPerson(in: buffer, confidenceThreshold: 0.50) {
            XCTAssertEqual(result.confidence, 0.0, accuracy: 1e-6)
        }
    }

    func testComputeFOVLandscapePortraitAndZoom() {
        let landscape43 = TrackingGeometry.computeFOV(
            nativeHorizontalFOVDeg: 60.0,
            frameWidth: 640,
            frameHeight: 480,
            zoomFactor: 1.0
        )
        XCTAssertEqual(landscape43.fovX, 60.0, accuracy: 0.01)
        XCTAssertLessThan(landscape43.fovY, landscape43.fovX)
        XCTAssertEqual(landscape43.fovY, 46.83, accuracy: 0.1)

        let portrait = TrackingGeometry.computeFOV(
            nativeHorizontalFOVDeg: 60.0,
            frameWidth: 720,
            frameHeight: 1280,
            zoomFactor: 1.0
        )
        XCTAssertEqual(portrait.fovY, 60.0, accuracy: 0.01)
        XCTAssertLessThan(portrait.fovX, portrait.fovY)

        let zoomed = TrackingGeometry.computeFOV(
            nativeHorizontalFOVDeg: 60.0,
            frameWidth: 1280,
            frameHeight: 720,
            zoomFactor: 2.0
        )
        XCTAssertLessThan(zoomed.fovX, 33.0)
        XCTAssertGreaterThan(zoomed.fovX, 30.0)
    }

    // MARK: - YOLO / model selection

    private func keypoints(_ overrides: [Int: (CGPoint, Float)]) -> [YOLODetector.Keypoint] {
        (0..<YOLODetector.Joint.count).map { index in
            if let (location, confidence) = overrides[index] {
                return YOLODetector.Keypoint(location: location, confidence: confidence)
            }
            return YOLODetector.Keypoint(location: .zero, confidence: 0)
        }
    }

    func testYOLOChestPointFromShouldersAndHips() throws {
        let points = keypoints([
            YOLODetector.Joint.leftShoulder: (CGPoint(x: 100, y: 100), 0.9),
            YOLODetector.Joint.rightShoulder: (CGPoint(x: 200, y: 100), 0.9),
            YOLODetector.Joint.leftHip: (CGPoint(x: 110, y: 300), 0.9),
            YOLODetector.Joint.rightHip: (CGPoint(x: 190, y: 300), 0.9)
        ])
        let chest = try XCTUnwrap(YOLODetector.chestPoint(keypoints: points))
        XCTAssertEqual(chest.x, 150, accuracy: 0.5)
        XCTAssertEqual(chest.y, 100 + YOLODetector.chestRatio * 200, accuracy: 0.5)
    }

    func testYOLOChestPointShouldersOnlyAndMissingShoulder() throws {
        let shouldersOnly = keypoints([
            YOLODetector.Joint.leftShoulder: (CGPoint(x: 100, y: 100), 0.9),
            YOLODetector.Joint.rightShoulder: (CGPoint(x: 200, y: 100), 0.9),
            YOLODetector.Joint.nose: (CGPoint(x: 150, y: 40), 0.9)
        ])
        let chest = try XCTUnwrap(YOLODetector.chestPoint(keypoints: shouldersOnly))
        XCTAssertEqual(chest.x, 150, accuracy: 0.5)
        XCTAssertGreaterThan(chest.y, 100)
        XCTAssertLessThan(chest.y, 160)

        let missing = keypoints([
            YOLODetector.Joint.leftShoulder: (CGPoint(x: 100, y: 100), 0.9),
            YOLODetector.Joint.rightShoulder: (CGPoint(x: 200, y: 100), 0.1)
        ])
        XCTAssertNil(YOLODetector.chestPoint(keypoints: missing))
    }

    func testYOLOBoxChestRatioAndIoU() {
        XCTAssertEqual(YOLODetector.boxChestRatio(aspect: 1.0), 0.40, accuracy: 0.001)
        XCTAssertEqual(YOLODetector.boxChestRatio(aspect: 3.0), 0.25, accuracy: 0.001)

        let box = CGRect(x: 0, y: 0, width: 100, height: 300)
        let chest = YOLODetector.boxChestPoint(in: box)
        XCTAssertEqual(chest.x, 50, accuracy: 0.001)
        XCTAssertEqual(chest.y, 75, accuracy: 0.001)

        let a = CGRect(x: 0, y: 0, width: 10, height: 10)
        XCTAssertEqual(YOLODetector.iou(a, a), 1.0, accuracy: 0.001)
        XCTAssertEqual(YOLODetector.iou(a, CGRect(x: 20, y: 20, width: 10, height: 10)), 0.0, accuracy: 0.001)
        XCTAssertEqual(YOLODetector.iou(a, CGRect(x: 5, y: 0, width: 10, height: 10)), 1.0 / 3.0, accuracy: 0.001)
    }

    func testDetectionModelCatalog() {
        XCTAssertEqual(DetectionModel.default, .appleVision)
        XCTAssertEqual(Set(DetectionModel.allCases.map(\.rawValue)).count, DetectionModel.allCases.count)
        for model in DetectionModel.allCases {
            XCTAssertEqual(DetectionModel(rawValue: model.rawValue), model)
        }
    }

    func testBundledYOLOModelsLoadAndRunOnBlankFrame() throws {
        let host = Bundle(for: PersonDetector.self)
        for model in DetectionModel.allCases where model.resourceName != nil {
            guard let name = model.resourceName,
                  host.url(forResource: name, withExtension: "mlmodelc") != nil else {
                throw XCTSkip("\(model.rawValue) is not bundled in the host app")
            }
            let detector = YOLODetector(model: model)
            XCTAssertNil(detector.loadError, "\(model.rawValue): \(detector.loadError ?? "")")

            var buffer: CVPixelBuffer?
            CVPixelBufferCreate(kCFAllocatorDefault, 640, 480, kCVPixelFormatType_32BGRA, nil, &buffer)
            let frame = try XCTUnwrap(buffer)
            // A blank frame must not crash and must not produce a person.
            let output = try XCTUnwrap(detector.detectPerson(in: frame, orientation: .up, confidenceThreshold: 0.5))
            XCTAssertNil(output.aimPoint)
            XCTAssertEqual(output.confidence, 0.0, accuracy: 0.0001)
        }
    }

    private func readLittleEndianFloat(_ data: Data, offset: Int) -> Float {
        let slice = data.subdata(in: offset..<(offset + 4))
        let pattern = slice.withUnsafeBytes { $0.load(as: UInt32.self) }
        return Float(bitPattern: UInt32(littleEndian: pattern))
    }
}
