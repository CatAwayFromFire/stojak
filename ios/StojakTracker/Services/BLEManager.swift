import CoreBluetooth
import Foundation

final class BLEManager: NSObject, ObservableObject {
    enum ConnectionState: Equatable {
        case disconnected
        case scanning
        case connecting
        case connected(name: String)
        case error(String)

        var label: String {
            switch self {
            case .disconnected:
                return "Rozłączono"
            case .scanning:
                return "Szukam stojaka..."
            case .connecting:
                return "Łączenie..."
            case .connected(let name):
                return "Połączono (\(name))"
            case .error(let message):
                return "Błąd: \(message)"
            }
        }

        var isConnected: Bool {
            if case .connected = self { return true }
            return false
        }
    }

    struct DiscoveredDevice: Identifiable, Equatable {
        let id: UUID
        let name: String
        let rssi: Int
    }

    @Published private(set) var bluetoothState: CBManagerState = .unknown
    @Published private(set) var connectionState: ConnectionState = .disconnected
    @Published private(set) var isReadyToSend: Bool = false
    @Published private(set) var discoveredDevices: [DiscoveredDevice] = []
    @Published private(set) var lastNotifyData: Data?
    @Published private(set) var packetsSentCount: Int = 0

    private var centralManager: CBCentralManager!
    private var activePeripheral: CBPeripheral?
    private var peripheralById: [UUID: CBPeripheral] = [:]

    private var notifyCharacteristic: CBCharacteristic?
    private var yoloCharacteristic: CBCharacteristic?
    private var homeGPSCharacteristic: CBCharacteristic?

    private var pendingNameFilter: String = BLEConstants.defaultDeviceName
    private var pendingAutoConnect: Bool = false

    override init() {
        super.init()
        centralManager = CBCentralManager(delegate: self, queue: .main)
    }

    func startScan(nameFilter: String = BLEConstants.defaultDeviceName, autoConnect: Bool = true) {
        pendingNameFilter = nameFilter.trimmingCharacters(in: .whitespacesAndNewlines)
        pendingAutoConnect = autoConnect

        guard centralManager.state == .poweredOn else {
            connectionState = .error(bluetoothStateDescription(centralManager.state))
            return
        }

        if let peripheral = activePeripheral {
            centralManager.cancelPeripheralConnection(peripheral)
            resetPeripheralState()
        }

        discoveredDevices.removeAll()
        peripheralById.removeAll()
        connectionState = .scanning
        centralManager.scanForPeripherals(
            withServices: [BLEConstants.serviceUUID],
            options: [CBCentralManagerScanOptionAllowDuplicatesKey: false]
        )
    }

    func stopScan() {
        centralManager.stopScan()
        if case .scanning = connectionState {
            connectionState = .disconnected
        }
    }

    func connect(to deviceId: UUID) {
        guard let peripheral = peripheralById[deviceId] else { return }
        centralManager.stopScan()
        activePeripheral = peripheral
        peripheral.delegate = self
        connectionState = .connecting
        centralManager.connect(peripheral, options: nil)
    }

    func disconnect() {
        centralManager.stopScan()
        if let peripheral = activePeripheral {
            centralManager.cancelPeripheralConnection(peripheral)
        }
        resetPeripheralState()
        connectionState = .disconnected
    }

    @discardableResult
    func sendCalibration(_ packet: HomeGPSPacket) -> Bool {
        guard let peripheral = activePeripheral,
              peripheral.state == .connected,
              let char = homeGPSCharacteristic else {
            return false
        }
        let data = packet.encode()
        peripheral.writeValue(data, for: char, type: .withResponse)
        return true
    }

    @discardableResult
    func sendYOLOCommand(_ packet: YOLOCommandPacket) -> Bool {
        guard let peripheral = activePeripheral,
              peripheral.state == .connected,
              let char = yoloCharacteristic,
              peripheral.canSendWriteWithoutResponse else {
            return false
        }
        let data = packet.encode()
        peripheral.writeValue(data, for: char, type: .withoutResponse)
        packetsSentCount += 1
        return true
    }

    private func resetPeripheralState() {
        activePeripheral = nil
        notifyCharacteristic = nil
        yoloCharacteristic = nil
        homeGPSCharacteristic = nil
        isReadyToSend = false
    }

    private func updateReadiness() {
        isReadyToSend = (yoloCharacteristic != nil && homeGPSCharacteristic != nil)
    }

    private func bluetoothStateDescription(_ state: CBManagerState) -> String {
        switch state {
        case .poweredOn: return "Bluetooth aktywny"
        case .poweredOff: return "Bluetooth wyłączony"
        case .unauthorized: return "Brak zgody na Bluetooth"
        case .unsupported: return "Brak wsparcia BLE"
        case .resetting: return "Restart Bluetooth..."
        case .unknown: return "Inicjalizacja Bluetooth..."
        @unknown default: return "Nieznany stan Bluetooth"
        }
    }
}

extension BLEManager: CBCentralManagerDelegate {
    func centralManagerDidUpdateState(_ central: CBCentralManager) {
        bluetoothState = central.state
        if central.state != .poweredOn {
            resetPeripheralState()
            if case .scanning = connectionState {
                connectionState = .error(bluetoothStateDescription(central.state))
            } else if case .connecting = connectionState {
                connectionState = .error(bluetoothStateDescription(central.state))
            } else if case .connected = connectionState {
                connectionState = .disconnected
            }
        } else if case .error = connectionState {
            connectionState = .disconnected
        }
    }

    func centralManager(
        _ central: CBCentralManager,
        didDiscover peripheral: CBPeripheral,
        advertisementData: [String: Any],
        rssi RSSI: NSNumber
    ) {
        let advertisedName = advertisementData[CBAdvertisementDataLocalNameKey] as? String
        let name = peripheral.name ?? advertisedName ?? "ESP32"

        peripheralById[peripheral.identifier] = peripheral
        let entry = DiscoveredDevice(id: peripheral.identifier, name: name, rssi: RSSI.intValue)
        if let idx = discoveredDevices.firstIndex(where: { $0.id == entry.id }) {
            discoveredDevices[idx] = entry
        } else {
            discoveredDevices.append(entry)
        }

        let matchesFilter = pendingNameFilter.isEmpty
            || name.localizedCaseInsensitiveContains(pendingNameFilter)

        if pendingAutoConnect && matchesFilter {
            connect(to: peripheral.identifier)
        }
    }

    func centralManager(_ central: CBCentralManager, didConnect peripheral: CBPeripheral) {
        let displayName = peripheral.name ?? pendingNameFilter
        connectionState = .connected(name: displayName.isEmpty ? "Stojak" : displayName)
        peripheral.delegate = self
        peripheral.discoverServices([BLEConstants.serviceUUID])
    }

    func centralManager(_ central: CBCentralManager, didFailToConnect peripheral: CBPeripheral, error: Error?) {
        resetPeripheralState()
        connectionState = .error(error?.localizedDescription ?? "Nie udało się połączyć")
    }

    func centralManager(_ central: CBCentralManager, didDisconnectPeripheral peripheral: CBPeripheral, error: Error?) {
        resetPeripheralState()
        if let error {
            connectionState = .error("Rozłączono: \(error.localizedDescription)")
        } else {
            connectionState = .disconnected
        }
    }
}

extension BLEManager: CBPeripheralDelegate {
    func peripheral(_ peripheral: CBPeripheral, didDiscoverServices error: Error?) {
        if let error {
            connectionState = .error(error.localizedDescription)
            return
        }
        guard let services = peripheral.services else { return }
        for service in services where service.uuid == BLEConstants.serviceUUID {
            peripheral.discoverCharacteristics(
                [BLEConstants.notifyCharUUID, BLEConstants.yoloCharUUID, BLEConstants.homeGPSCharUUID],
                for: service
            )
        }
    }

    func peripheral(_ peripheral: CBPeripheral, didDiscoverCharacteristicsFor service: CBService, error: Error?) {
        if let error {
            connectionState = .error(error.localizedDescription)
            return
        }
        guard let characteristics = service.characteristics else { return }
        for char in characteristics {
            switch char.uuid {
            case BLEConstants.notifyCharUUID:
                notifyCharacteristic = char
                peripheral.setNotifyValue(true, for: char)
            case BLEConstants.yoloCharUUID:
                yoloCharacteristic = char
            case BLEConstants.homeGPSCharUUID:
                homeGPSCharacteristic = char
            default:
                break
            }
        }
        updateReadiness()
    }

    func peripheral(_ peripheral: CBPeripheral, didUpdateValueFor characteristic: CBCharacteristic, error: Error?) {
        guard error == nil, characteristic.uuid == BLEConstants.notifyCharUUID else { return }
        lastNotifyData = characteristic.value
    }
}
