import CoreLocation
import Foundation

final class LocationManager: NSObject, ObservableObject {
    @Published private(set) var latitude: Double?
    @Published private(set) var longitude: Double?
    @Published private(set) var azimuth: Double?
    @Published private(set) var authorizationStatus: CLAuthorizationStatus = .notDetermined

    var hasValidFix: Bool {
        latitude != nil && longitude != nil && azimuth != nil
    }

    private let manager = CLLocationManager()

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBest
        manager.headingFilter = 1.0
        authorizationStatus = manager.authorizationStatus
    }

    func start() {
        switch manager.authorizationStatus {
        case .notDetermined:
            manager.requestWhenInUseAuthorization()
        case .authorizedWhenInUse, .authorizedAlways:
            manager.startUpdatingLocation()
            if CLLocationManager.headingAvailable() {
                manager.startUpdatingHeading()
            }
        default:
            break
        }
    }

    func stop() {
        manager.stopUpdatingLocation()
        manager.stopUpdatingHeading()
    }

    func makeCalibrationPacket(settings: TrackerSettings) -> HomeGPSPacket {
        let lat: Double
        let lon: Double
        let az: Double

        if settings.useLiveLocationForCalib {
            lat = latitude ?? settings.manualLatitude
            lon = longitude ?? settings.manualLongitude
            az = azimuth ?? settings.manualAzimuth
        } else {
            lat = settings.manualLatitude
            lon = settings.manualLongitude
            az = settings.manualAzimuth
        }

        return HomeGPSPacket(
            latitude: Float(lat),
            longitude: Float(lon),
            azimuth: Float(az),
            homing: true
        )
    }
}

extension LocationManager: CLLocationManagerDelegate {
    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        authorizationStatus = manager.authorizationStatus
        if authorizationStatus == .authorizedWhenInUse || authorizationStatus == .authorizedAlways {
            manager.startUpdatingLocation()
            if CLLocationManager.headingAvailable() {
                manager.startUpdatingHeading()
            }
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let latest = locations.last else { return }
        latitude = latest.coordinate.latitude
        longitude = latest.coordinate.longitude
    }

    func locationManager(_ manager: CLLocationManager, didUpdateHeading newHeading: CLHeading) {
        if newHeading.trueHeading >= 0 {
            azimuth = newHeading.trueHeading
        } else if newHeading.magneticHeading >= 0 {
            azimuth = newHeading.magneticHeading
        }
    }
}
