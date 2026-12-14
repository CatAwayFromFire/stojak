import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var viewModel = TrackerViewModel()
    @State private var showSettings = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            if viewModel.cameraManager.cameraUnavailableReason == nil {
                CameraPreviewView(session: viewModel.cameraManager.session)
                    .ignoresSafeArea()
            } else {
                VStack(spacing: 12) {
                    Image(systemName: "video.slash.fill")
                        .font(.system(size: 44))
                        .foregroundStyle(.secondary)
                    Text(viewModel.cameraManager.cameraUnavailableReason ?? "Kamera niedostępna")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 32)
                }
            }

            DetectionOverlayView(
                aim: viewModel.currentAim,
                frameSize: viewModel.frameSize,
                targetFound: viewModel.targetFound
            )
            .ignoresSafeArea()

            VStack(spacing: 10) {
                topHUD
                Spacer()
                if let banner = viewModel.statusBanner {
                    Text(banner)
                        .font(.caption.weight(.medium))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                        .foregroundStyle(.white)
                }
                bottomControls
            }
            .padding()
        }
        .preferredColorScheme(.dark)
        .onAppear {
            viewModel.startServices()
        }
        .sheet(isPresented: $showSettings) {
            SettingsView(
                settings: viewModel.settings,
                locationManager: viewModel.locationManager,
                bleManager: viewModel.bleManager,
                activeFOVX: viewModel.activeFOVX,
                activeFOVY: viewModel.activeFOVY
            )
        }
    }

    private var topHUD: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                statusPill(
                    icon: bleIconName,
                    text: viewModel.bleManager.connectionState.label,
                    color: bleColor
                )

                statusPill(
                    icon: viewModel.isCalibrated ? "checkmark.circle.fill" : "location.slash",
                    text: viewModel.isCalibrated ? "Homed" : "Brak kalibracji",
                    color: viewModel.isCalibrated ? .green : .orange
                )

                Spacer()

                Button {
                    showSettings = true
                } label: {
                    Image(systemName: "gearshape.fill")
                        .font(.title3)
                        .padding(10)
                        .background(.ultraThinMaterial, in: Circle())
                }
            }

            HStack(spacing: 12) {
                if viewModel.targetFound, let aim = viewModel.currentAim {
                    Text(String(format: "LOCKED  X:%+.1f°  Y:%+.1f°", aim.angleX, aim.angleY))
                        .foregroundStyle(.green)
                } else {
                    Text("LOST TARGET (0x80)")
                        .foregroundStyle(.red)
                }

                Spacer()

                Text("\(viewModel.lastProcMs) ms · \(Int(viewModel.fps.rounded())) fps")
                    .foregroundStyle(.white.opacity(0.9))
            }
            .font(.caption.monospaced().bold())
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
        }
    }

    /// Quick model switcher for A/B testing detectors without opening Settings.
    private var modelMenu: some View {
        Menu {
            Picker("Model", selection: Binding(
                get: { viewModel.activeModel.rawValue },
                set: { raw in
                    if let model = DetectionModel(rawValue: raw) {
                        viewModel.selectModel(model)
                    }
                }
            )) {
                ForEach(DetectionModel.allCases) { model in
                    Text(model.displayName).tag(model.rawValue)
                }
            }
        } label: {
            statusPill(icon: "cpu", text: viewModel.activeModel.shortName, color: .purple)
        }
    }

    private var bottomControls: some View {
        HStack(spacing: 12) {
            Button {
                viewModel.toggleBLEConnection()
            } label: {
                VStack(spacing: 4) {
                    Image(systemName: viewModel.bleManager.connectionState.isConnected ? "antenna.radiowaves.left.and.right.slash" : "antenna.radiowaves.left.and.right")
                    Text(viewModel.bleManager.connectionState.isConnected ? "Rozłącz" : "Połącz BLE")
                        .font(.caption2.bold())
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 10)
                .background(viewModel.bleManager.connectionState.isConnected ? Color.red.opacity(0.75) : Color.blue.opacity(0.85))
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            }

            Button {
                viewModel.calibrateNow()
            } label: {
                VStack(spacing: 4) {
                    Image(systemName: "scope")
                    Text("Kalibruj")
                        .font(.caption2.bold())
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 10)
                .background(viewModel.bleManager.isReadyToSend ? Color.orange.opacity(0.9) : Color.gray.opacity(0.45))
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            }
            .disabled(!viewModel.bleManager.isReadyToSend)

            Button {
                viewModel.toggleTracking()
            } label: {
                VStack(spacing: 4) {
                    Image(systemName: viewModel.isTrackingEnabled ? "pause.fill" : "play.fill")
                    Text(viewModel.isTrackingEnabled ? "Pauza" : "Śledź")
                        .font(.caption2.bold())
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 10)
                .background(viewModel.isTrackingEnabled ? Color.green.opacity(0.85) : Color.secondary.opacity(0.6))
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            }

            Button {
                viewModel.switchCamera()
            } label: {
                VStack(spacing: 4) {
                    Image(systemName: "arrow.triangle.2.circlepath.camera")
                    Text(viewModel.cameraManager.position == .back ? "Tył" : "Przód")
                        .font(.caption2.bold())
                }
                .frame(width: 68)
                .padding(.vertical, 10)
                .background(.ultraThinMaterial)
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            }
        }
        .padding(10)
        .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 16))
    }

    private func statusPill(icon: String, text: String, color: Color) -> some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .foregroundStyle(color)
            Text(text)
                .lineLimit(1)
        }
        .font(.caption.weight(.semibold))
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
    }

    private var bleIconName: String {
        switch viewModel.bleManager.connectionState {
        case .connected:
            return "dot.radiowaves.left.and.right"
        case .scanning, .connecting:
            return "magnifyingglass"
        case .disconnected, .error:
            return "bolt.slash"
        }
    }

    private var bleColor: Color {
        switch viewModel.bleManager.connectionState {
        case .connected:
            return viewModel.bleManager.isReadyToSend ? .green : .yellow
        case .scanning, .connecting:
            return .blue
        case .disconnected:
            return .gray
        case .error:
            return .red
        }
    }
}
