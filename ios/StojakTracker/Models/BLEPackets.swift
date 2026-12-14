import CoreBluetooth
import Foundation

enum BLEConstants {
    static let serviceUUID = CBUUID(string: "4A00")
    static let notifyCharUUID = CBUUID(string: "4A01")
    static let yoloCharUUID = CBUUID(string: "4A02")
    static let homeGPSCharUUID = CBUUID(string: "4A03")
    static let defaultDeviceName = "hihi"
}

/// 10-byte BLE packet matching firmware `main/inc/ble.hpp` (`0x4A02`)
/// and Python `struct.pack('<ffBB', angle_x, angle_y, flags, proc_ms)`.
struct YOLOCommandPacket: Equatable {
    let angleX: Float
    let angleY: Float
    let targetFound: Bool
    let procMs: Int

    var flags: UInt8 {
        targetFound ? 0x00 : 0x80
    }

    var clampedProcMs: UInt8 {
        UInt8(min(255, max(0, procMs)))
    }

    func encode() -> Data {
        var data = Data(capacity: 10)
        let tx = targetFound ? angleX : 0.0
        let ty = targetFound ? angleY : 0.0
        data.appendLittleEndian(tx)
        data.appendLittleEndian(ty)
        data.append(flags)
        data.append(clampedProcMs)
        return data
    }
}

/// 13-byte BLE packet matching firmware `components/tracker_core/include/gps.hpp` (`0x4A03`)
/// and Python `struct.pack('<fff?', lat, lon, azimuth, homing)`.
struct HomeGPSPacket: Equatable {
    let latitude: Float
    let longitude: Float
    let azimuth: Float
    let homing: Bool

    func encode() -> Data {
        var data = Data(capacity: 13)
        data.appendLittleEndian(latitude)
        data.appendLittleEndian(longitude)
        data.appendLittleEndian(azimuth)
        data.append(homing ? 1 : 0)
        return data
    }
}

private extension Data {
    mutating func appendLittleEndian(_ value: Float) {
        var bits = value.bitPattern.littleEndian
        Swift.withUnsafeBytes(of: &bits) { bytes in
            append(contentsOf: bytes)
        }
    }
}
