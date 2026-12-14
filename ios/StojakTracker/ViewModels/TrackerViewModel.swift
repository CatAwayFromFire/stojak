import Combine
import CoreVideo
import Foundation
import UIKit

@MainActor
final class TrackerViewModel: ObservableObject {
    let bleManager = BLEManager()
    let cameraManager = CameraManager()
    let locationManager = LocationManager()
    let settings = TrackerSettings()

    /// Only the currently selected detector is kept in memory (the YOLO models are large).
    private let detectorLock = NSLock()
    private var cachedDetector: (model: DetectionModel, detector: PersonDetecting)?

    @Published var isTrackingEnabled: Bool = false {
        didSet {
            UIApplication.shared.isIdleTimerDisabled = isTrackingEnabled
        }
    }
    @Published private(set) var isCalibrated: Bool = false
    @Published private(set) var currentAim: AimResult?
    @Published private(set) var targetFound: Bool = false
    @Published private(set) var lastProcMs: Int = 0
    @Published private(set) var fps: Double = 0.0
    @Published private(set) var activeFOVX: Float = 57.0
    @Published private(set) var activeFOVY: Float = 46.0
    @Published private(set) var frameSize: CGSize = CGSize(width: 720, height: 1280)
    /// Detection model currently used for inference (mirrors `settings.detectionModel`).
    @Published private(set) var activeModel: DetectionModel = .default
    @Published var statusBanner: String?

    private struct InferenceConfig {
        var confidenceThreshold: Float
        var detectionModel: DetectionModel
        var useAutoFOV: Bool
        var manualFOVX: Float
        var manualFOVY: Float
        var invertX: Bool
        var invertY: Bool
        var isTrackingEnabled: Bool
    }

    private let configLock = NSLock()
    private var inferenceConfig = InferenceConfig(
        confidenceThreshold: 0.50,
        detectionModel: .default,
        useAutoFOV: true,
        manualFOVX: 57.0,
        manualFOVY: 46.0,
        invertX: false,
        invertY: false,
        isTrackingEnabled: false
    )

    private var cancellables = Set<AnyCancellable>()
    private var lastFrameTimestamp: CFAbsoluteTime = 0
    private var hasStarted = false

    init() {
        activeModel = settings.detectionModel
        syncInferenceConfig()
        bindPublishers()
        setupFramePipeline()
    }

    func startServices() {
        guard !hasStarted else { return }
        hasStarted = true
        cameraManager.requestAccessAndStart()
        locationManager.start()
    }

    func toggleBLEConnection() {
        switch bleManager.connectionState {
        case .connected, .connecting, .scanning:
            isTrackingEnabled = false
            isCalibrated = false
            bleManager.disconnect()
        case .disconnected, .error:
            bleManager.startScan(nameFilter: settings.deviceNameFilter, autoConnect: true)
        }
    }

    func calibrateNow() {
        guard bleManager.isReadyToSend else {
            statusBanner = "Połącz się najpierw ze stojakiem przez BLE."
            return
        }
        let packet = locationManager.makeCalibrationPacket(settings: settings)
        let sent = bleManager.sendCalibration(packet)
        if sent {
            isCalibrated = true
            // Enable tracking immediately so ESP32 receives YOLO packets before its 500 ms timeout.
            isTrackingEnabled = true
            statusBanner = String(
                format: "Skalibrowano (lat %.4f, lon %.4f, az %.0f°)",
                packet.latitude, packet.longitude, packet.azimuth
            )
        } else {
            statusBanner = "Nie udało się wysłać pakietu kalibracji."
        }
    }

    func toggleTracking() {
        isTrackingEnabled.toggle()
    }

    func switchCamera() {
        resetDetectorLock()
        cameraManager.switchCamera()
    }

    func selectModel(_ model: DetectionModel) {
        settings.detectionModel = model
    }

    private func resetDetectorLock() {
        detectorLock.lock()
        let detector = cachedDetector?.detector
        detectorLock.unlock()
        detector?.resetTrackingLock()
    }

    /// Returns the detector for `model`, loading it on first use. Called from the camera's vision queue.
    private func detector(for model: DetectionModel) -> PersonDetecting {
        detectorLock.lock()
        defer { detectorLock.unlock() }

        if let cached = cachedDetector, cached.model == model {
            return cached.detector
        }

        // Release the previous model before loading the next one to keep memory low.
        cachedDetector = nil
        let detector: PersonDetecting
        switch model.kind {
        case .appleVision:
            detector = PersonDetector()
        case .yoloPose, .yoloDetect:
            detector = YOLODetector(model: model)
        }
        cachedDetector = (model, detector)

        if let error = detector.loadError {
            DispatchQueue.main.async { [weak self] in
                self?.statusBanner = error
            }
        }
        return detector
    }

    private func bindPublishers() {
        settings.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                DispatchQueue.main.async {
                    self?.syncInferenceConfig()
                }
            }
            .store(in: &cancellables)

        $isTrackingEnabled
            .sink { [weak self] _ in
                self?.syncInferenceConfig()
            }
            .store(in: &cancellables)

        bleManager.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &cancellables)

        cameraManager.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &cancellables)

        locationManager.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &cancellables)

        bleManager.$isReadyToSend
            .removeDuplicates()
            .receive(on: DispatchQueue.main)
            .sink { [weak self] ready in
                guard let self else { return }
                if ready {
                    if self.settings.autoCalibrateOnConnect && !self.isCalibrated {
                        self.calibrateNow()
                    }
                } else {
                    self.isCalibrated = false
                    self.isTrackingEnabled = false
                }
            }
            .store(in: &cancellables)
    }

    private func syncInferenceConfig() {
        let selectedModel = settings.detectionModel
        if selectedModel != activeModel {
            activeModel = selectedModel
            statusBanner = "Model: \(selectedModel.displayName)"
        }

        configLock.lock()
        inferenceConfig = InferenceConfig(
            confidenceThreshold: Float(settings.confidenceThreshold),
            detectionModel: selectedModel,
            useAutoFOV: settings.useAutoFOV,
            manualFOVX: Float(settings.manualFOVX),
            manualFOVY: Float(settings.manualFOVY),
            invertX: settings.invertX,
            invertY: settings.invertY,
            isTrackingEnabled: isTrackingEnabled
        )
        configLock.unlock()
    }

    private func readInferenceConfig() -> InferenceConfig {
        configLock.lock()
        let copy = inferenceConfig
        configLock.unlock()
        return copy
    }

    private func setupFramePipeline() {
        cameraManager.onFrame = { [weak self] pixelBuffer, size, autoFOVX, autoFOVY in
            guard let self else { return }
            let cfg = self.readInferenceConfig()
            let fovX = cfg.useAutoFOV ? autoFOVX : cfg.manualFOVX
            let fovY = cfg.useAutoFOV ? autoFOVY : cfg.manualFOVY

            let detection = self.detector(for: cfg.detectionModel).detectPerson(
                in: pixelBuffer,
                orientation: .up,
                confidenceThreshold: cfg.confidenceThreshold
            )

            let now = CFAbsoluteTimeGetCurrent()
            let aim: AimResult?
            let found: Bool
            let procMs: Int

            if let detection, detection.confidence > 0 {
                found = true
                procMs = detection.procMs
                aim = TrackingGeometry.computeAim(
                    visionBoundingBox: detection.boundingBox,
                    visionAimPoint: detection.aimPoint,
                    verticalAimRatio: detection.verticalAimRatio,
                    confidence: detection.confidence,
                    fovX: fovX,
                    fovY: fovY,
                    invertX: cfg.invertX,
                    invertY: cfg.invertY,
                    sourceLabel: detection.sourceLabel
                )
            } else {
                found = false
                procMs = detection?.procMs ?? 0
                aim = nil
            }

            let packet = YOLOCommandPacket(
                angleX: aim?.angleX ?? 0.0,
                angleY: aim?.angleY ?? 0.0,
                targetFound: found,
                procMs: procMs
            )

            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                if self.lastFrameTimestamp > 0 {
                    let dt = now - self.lastFrameTimestamp
                    if dt > 0 {
                        let instFps = 1.0 / dt
                        self.fps = self.fps == 0 ? instFps : (self.fps * 0.8 + instFps * 0.2)
                    }
                }
                self.lastFrameTimestamp = now
                self.frameSize = size
                self.activeFOVX = fovX
                self.activeFOVY = fovY
                self.currentAim = aim
                self.targetFound = found
                self.lastProcMs = procMs

                if self.isTrackingEnabled && self.bleManager.isReadyToSend {
                    self.bleManager.sendYOLOCommand(packet)
                }
            }
        }
    }
}
