// xcode: set sdk=iOS

import SwiftUI

struct SettingsView: View {
    @ObservedObject var settings: TrackerSettings
    @ObservedObject var locationManager: LocationManager
    @ObservedObject var bleManager: BLEManager
    let activeFOVX: Float
    let activeFOVY: Float

    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("Bluetooth (ESP32)") {
                    HStack {
                        Text("Nazwa urządzenia")
                        Spacer()
                        TextField("hihi", text: $settings.deviceNameFilter)
                            .multilineTextAlignment(.trailing)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                    }
                    Toggle("Auto-kalibracja po połączeniu", isOn: $settings.autoCalibrateOnConnect)

                    if !bleManager.discoveredDevices.isEmpty {
                        ForEach(bleManager.discoveredDevices) { device in
                            Button {
                                bleManager.connect(to: device.id)
                            } label: {
                                HStack {
                                    Text(device.name)
                                    Spacer()
                                    Text("\(device.rssi) dBm")
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }

                Section {
                    Picker("Model", selection: $settings.detectionModelRaw) {
                        ForEach(DetectionModel.allCases) { model in
                            Text(model.displayName).tag(model.rawValue)
                        }
                    }
                    .pickerStyle(.inline)
                    .labelsHidden()
                } header: {
                    Text("Model detekcji")
                } footer: {
                    Text(settings.detectionModel.details)
                }

                Section {
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Próg pewności (confidence)")
                            Spacer()
                            Text(String(format: "%.2f", settings.confidenceThreshold))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                        Slider(value: $settings.confidenceThreshold, in: 0.20...0.85, step: 0.05)
                    }
                } header: {
                    Text("Detekcja osoby")
                } footer: {
                    Text("Działa dla wszystkich modeli. Modele YOLO zwykle wymagają niższego progu (0.30–0.50) niż Apple Vision.")
                }

                Section("Pole widzenia (FOV) i osie") {
                    Toggle("Automatyczne FOV z kamery iPhone", isOn: $settings.useAutoFOV)

                    if settings.useAutoFOV {
                        HStack {
                            Text("Aktywne FOV")
                            Spacer()
                            Text(String(format: "%.1f° × %.1f°", activeFOVX, activeFOVY))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    } else {
                        VStack(alignment: .leading) {
                            HStack {
                                Text("Ręczne FOV X")
                                Spacer()
                                Text(String(format: "%.1f°", settings.manualFOVX))
                                    .monospacedDigit()
                            }
                            Slider(value: $settings.manualFOVX, in: 25...120, step: 1)
                        }
                        VStack(alignment: .leading) {
                            HStack {
                                Text("Ręczne FOV Y")
                                Spacer()
                                Text(String(format: "%.1f°", settings.manualFOVY))
                                    .monospacedDigit()
                            }
                            Slider(value: $settings.manualFOVY, in: 20...100, step: 1)
                        }
                    }

                    Toggle("Odwróć oś X (poziom)", isOn: $settings.invertX)
                    Toggle("Odwróć oś Y (pion)", isOn: $settings.invertY)
                }

                Section("Kalibracja GPS i Kompas (0x4A03)") {
                    Toggle("Użyj GPS i kompasu iPhone'a", isOn: $settings.useLiveLocationForCalib)

                    if settings.useLiveLocationForCalib {
                        LabeledContent("Szerokość (lat)") {
                            Text(locationManager.latitude.map { String(format: "%.5f", $0) } ?? "brak fixa")
                                .monospacedDigit()
                        }
                        LabeledContent("Długość (lon)") {
                            Text(locationManager.longitude.map { String(format: "%.5f", $0) } ?? "brak fixa")
                                .monospacedDigit()
                        }
                        LabeledContent("Azymut kompasu") {
                            Text(locationManager.azimuth.map { String(format: "%.1f°", $0) } ?? "brak")
                                .monospacedDigit()
                        }
                    }

                    Group {
                        HStack {
                            Text("Fallback Lat")
                            Spacer()
                            TextField("50.0600", value: $settings.manualLatitude, format: .number)
                                .keyboardType(.decimalPad)
                                .multilineTextAlignment(.trailing)
                        }
                        HStack {
                            Text("Fallback Lon")
                            Spacer()
                            TextField("19.9400", value: $settings.manualLongitude, format: .number)
                                .keyboardType(.decimalPad)
                                .multilineTextAlignment(.trailing)
                        }
                        HStack {
                            Text("Fallback Azymut (°)")
                            Spacer()
                            TextField("45.0", value: $settings.manualAzimuth, format: .number)
                                .keyboardType(.decimalPad)
                                .multilineTextAlignment(.trailing)
                        }
                    }
                }
            }
            .navigationTitle("Ustawienia")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Gotowe") { dismiss() }
                }
            }
        }
    }
}
