import Foundation
import SwiftUI

final class TrackerSettings: ObservableObject {
    @AppStorage("deviceNameFilter") var deviceNameFilter: String = BLEConstants.defaultDeviceName
    @AppStorage("confidenceThreshold") var confidenceThreshold: Double = 0.50
    @AppStorage("detectionModel") var detectionModelRaw: String = DetectionModel.default.rawValue
    /// Currently selected person-detection model (persisted as its raw value).
    var detectionModel: DetectionModel {
        get { DetectionModel(rawValue: detectionModelRaw) ?? .default }
        set { detectionModelRaw = newValue.rawValue }
    }
    @AppStorage("useAutoFOV") var useAutoFOV: Bool = true
    @AppStorage("manualFOVX") var manualFOVX: Double = 57.0
    @AppStorage("manualFOVY") var manualFOVY: Double = 46.0
    @AppStorage("invertX") var invertX: Bool = false
    @AppStorage("invertY") var invertY: Bool = false
    @AppStorage("useLiveLocationForCalib") var useLiveLocationForCalib: Bool = true
    @AppStorage("manualLatitude") var manualLatitude: Double = 50.0600
    @AppStorage("manualLongitude") var manualLongitude: Double = 19.9400
    @AppStorage("manualAzimuth") var manualAzimuth: Double = 45.0
    @AppStorage("autoCalibrateOnConnect") var autoCalibrateOnConnect: Bool = false
}
