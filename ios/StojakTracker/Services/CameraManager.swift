import AVFoundation
import CoreVideo
import Foundation
import UIKit

final class CameraManager: NSObject, ObservableObject {
    @Published private(set) var position: AVCaptureDevice.Position = .back
    @Published private(set) var authorizationStatus: AVAuthorizationStatus
    @Published private(set) var currentFOV: (fovX: Float, fovY: Float) = (57.0, 46.0)
    @Published private(set) var frameSize: CGSize = CGSize(width: 720, height: 1280)
    @Published private(set) var cameraUnavailableReason: String?

    let session = AVCaptureSession()

    /// Invoked on `visionQueue` for each non-dropped video frame.
    var onFrame: ((_ pixelBuffer: CVPixelBuffer, _ frameSize: CGSize, _ fovX: Float, _ fovY: Float) -> Void)?

    private let sessionQueue = DispatchQueue(label: "com.stojak.camera.session")
    private let visionQueue = DispatchQueue(label: "com.stojak.camera.vision", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()

    private var currentInput: AVCaptureDeviceInput?
    private var currentDevice: AVCaptureDevice?
    private var isConfigured = false
    private let processingLock = NSLock()
    private var isProcessingFrame = false

    override init() {
        self.authorizationStatus = AVCaptureDevice.authorizationStatus(for: .video)
        super.init()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(orientationDidChange),
            name: UIDevice.orientationDidChangeNotification,
            object: nil
        )
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    func requestAccessAndStart() {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        DispatchQueue.main.async {
            self.authorizationStatus = status
        }

        switch status {
        case .authorized:
            startSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                guard let self else { return }
                let newStatus = AVCaptureDevice.authorizationStatus(for: .video)
                DispatchQueue.main.async {
                    self.authorizationStatus = newStatus
                }
                if granted {
                    self.startSession()
                } else {
                    DispatchQueue.main.async {
                        self.cameraUnavailableReason = "Brak dostępu do kamery. Włącz uprawnienia w Ustawieniach iOS."
                    }
                }
            }
        case .denied, .restricted:
            DispatchQueue.main.async {
                self.cameraUnavailableReason = "Brak dostępu do kamery. Włącz uprawnienia w Ustawieniach iOS."
            }
        @unknown default:
            break
        }
    }

    func switchCamera() {
        let nextPosition: AVCaptureDevice.Position = (position == .back) ? .front : .back
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.configureInput(for: nextPosition)
            self.updateVideoConnectionRotation()
            self.recomputeFOVAndFrameSize()
        }
    }

    func stopSession() {
        sessionQueue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            self.session.stopRunning()
        }
    }

    private func startSession() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if !self.isConfigured {
                self.configureSession()
            }
            if !self.session.isRunning && self.currentInput != nil {
                self.session.startRunning()
            }
        }
    }

    private func configureSession() {
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720

        configureInput(for: position)

        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: visionQueue)

        if session.canAddOutput(videoOutput) {
            session.addOutput(videoOutput)
        }

        session.commitConfiguration()
        isConfigured = currentInput != nil
        updateVideoConnectionRotation()
        recomputeFOVAndFrameSize()
    }

    private func configureInput(for targetPosition: AVCaptureDevice.Position) {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera],
            mediaType: .video,
            position: targetPosition
        )
        guard let device = discovery.devices.first ?? AVCaptureDevice.default(for: .video) else {
            DispatchQueue.main.async {
                self.cameraUnavailableReason = "Brak dostępnej kamery (np. iOS Simulator)."
            }
            return
        }

        do {
            let newInput = try AVCaptureDeviceInput(device: device)
            session.beginConfiguration()
            if let currentInput {
                session.removeInput(currentInput)
            }
            if session.canAddInput(newInput) {
                session.addInput(newInput)
                currentInput = newInput
                currentDevice = device
                DispatchQueue.main.async {
                    self.position = device.position
                    self.cameraUnavailableReason = nil
                }
            } else if let currentInput, session.canAddInput(currentInput) {
                session.addInput(currentInput)
            }
            session.commitConfiguration()
        } catch {
            DispatchQueue.main.async {
                self.cameraUnavailableReason = "Nie udało się uruchomić kamery: \(error.localizedDescription)"
            }
        }
    }

    @objc private func orientationDidChange() {
        sessionQueue.async { [weak self] in
            self?.updateVideoConnectionRotation()
            self?.recomputeFOVAndFrameSize()
        }
    }

    private func currentVideoRotationAngle() -> CGFloat {
        let orientation = DispatchQueue.main.sync { UIDevice.current.orientation }
        switch orientation {
        case .landscapeLeft:
            // Home/charging port on right -> top of device faces left; camera sensor landscape matches 0 deg.
            return position == .front ? 180 : 0
        case .landscapeRight:
            return position == .front ? 0 : 180
        case .portraitUpsideDown:
            return 270
        case .portrait, .faceUp, .faceDown, .unknown:
            return 90
        @unknown default:
            return 90
        }
    }

    private func updateVideoConnectionRotation() {
        guard let connection = videoOutput.connection(with: .video) else { return }
        let angle = currentVideoRotationAngle()
        if connection.isVideoRotationAngleSupported(angle) {
            connection.videoRotationAngle = angle
        }
        // Keep output unmirrored so left/right angular error stays consistent with the stand axis.
        if connection.isVideoMirroringSupported {
            connection.isVideoMirrored = false
        }
    }

    private func recomputeFOVAndFrameSize() {
        guard let device = currentDevice else { return }
        let nativeFOV = device.activeFormat.videoFieldOfView
        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        let angle = currentVideoRotationAngle()
        let isPortrait = (angle == 90 || angle == 270)
        let width = CGFloat(isPortrait ? min(dims.width, dims.height) : max(dims.width, dims.height))
        let height = CGFloat(isPortrait ? max(dims.width, dims.height) : min(dims.width, dims.height))
        let fov = TrackingGeometry.computeFOV(
            nativeHorizontalFOVDeg: nativeFOV,
            frameWidth: width,
            frameHeight: height,
            zoomFactor: device.videoZoomFactor
        )
        DispatchQueue.main.async {
            self.frameSize = CGSize(width: width, height: height)
            self.currentFOV = fov
        }
    }
}

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        processingLock.lock()
        if isProcessingFrame {
            processingLock.unlock()
            return
        }
        isProcessingFrame = true
        processingLock.unlock()

        defer {
            processingLock.lock()
            isProcessingFrame = false
            processingLock.unlock()
        }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let width = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let height = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let size = CGSize(width: width, height: height)

        let nativeFOV = currentDevice?.activeFormat.videoFieldOfView ?? 60.0
        let zoom = currentDevice?.videoZoomFactor ?? 1.0
        let fov = TrackingGeometry.computeFOV(
            nativeHorizontalFOVDeg: nativeFOV,
            frameWidth: width,
            frameHeight: height,
            zoomFactor: zoom
        )

        onFrame?(pixelBuffer, size, fov.fovX, fov.fovY)
    }
}
