import SwiftUI
import AVFoundation
import MediaPipeTasksVision
import Network
import simd
import Darwin

@main
struct PoseTestApp: App {
    var body: some Scene { WindowGroup { CameraScreen().ignoresSafeArea() } }
}

struct CameraScreen: UIViewControllerRepresentable {
    func makeUIViewController(context: Context) -> CameraController { CameraController() }
    func updateUIViewController(_ controller: CameraController, context: Context) {}
}

final class CameraController: UIViewController, AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureDataOutputSynchronizerDelegate {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "pose")
    private var rotation: AVCaptureDevice.RotationCoordinator?
    private lazy var preview = AVCaptureVideoPreviewLayer(session: session)
    private let dots = CAShapeLayer()
    private let stats = UILabel()
    private let lens = UISegmentedControl(items: ["0.5x", "1x", "LiDAR"])
    private let model = UISegmentedControl(items: ["Accurate", "Fast"])
    private let outline = UISegmentedControl(items: ["Detailed", "Smooth", "No body"])
    private let bar = UIStackView()
    private var link: NWConnection?
    private var ip = ""
    private var lastReply = 0.0
    private var lastTouch = CACurrentMediaTime()
    private var savedBrightness: CGFloat?
    private var asked = false
    private var landmarker: PoseLandmarker?
    private var depth: CVPixelBuffer?
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private var videoOutput: AVCaptureVideoDataOutput?
    private var depthOutput: AVCaptureDepthDataOutput?
    private var style = 0 // 0 detailed, 1 smooth, 2 off
    private var mirror = true
    private let body = CAShapeLayer(), bones = CAShapeLayer()
    private var usbServer: NWListener?
    private var usb: NWConnection?
    private var usbBusy = false
    private var fov: Float = 70
    private var measured = 0
    private var hipM: Float?
    private var depthSize = "NO DEPTH"
    private var log = ["time,fps,ms,dist_m,depth,lidar_joints,heat,link"]
    private var frames = 0
    private var totalMs = 0.0
    private var lastReport = CACurrentMediaTime()

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        preview.videoGravity = .resizeAspect
        view.layer.addSublayer(preview)
        dots.fillColor = UIColor.green.cgColor
        body.fillColor = UIColor.cyan.withAlphaComponent(0.35).cgColor
        bones.strokeColor = UIColor.yellow.cgColor
        bones.lineWidth = 3
        view.layer.addSublayer(body)
        view.layer.addSublayer(bones)
        view.layer.addSublayer(dots)
        stats.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        stats.numberOfLines = 0
        stats.textColor = .white
        stats.backgroundColor = UIColor.black.withAlphaComponent(0.6)
        view.addSubview(stats)
        // First launch: 1x, Accurate, Simple. After that: your last choices
        UserDefaults.standard.register(defaults: ["v2set0": 0, "v2set1": 0, "v2set2": 0, "mirror": true])
        for (n, control) in [lens, model, outline].enumerated() {
            control.selectedSegmentIndex = UserDefaults.standard.integer(forKey: "v2set\(n)")
            control.backgroundColor = .lightGray
            control.addTarget(self, action: #selector(picked), for: .valueChanged)
            bar.addArrangedSubview(control)
        }
        bar.axis = .vertical
        bar.alignment = .center
        bar.spacing = 8
        mirror = UserDefaults.standard.bool(forKey: "mirror")
        let buttons = UIStackView()
        buttons.spacing = 12
        func button(_ title: String, _ run: @escaping (UIButton) -> Void) {
            var look = UIButton.Configuration.filled()
            look.title = title
            buttons.addArrangedSubview(UIButton(configuration: look, primaryAction: UIAction { a in run(a.sender as! UIButton) }))
        }
        button(mirror ? "Mirror ON" : "Mirror OFF") { b in
            let on = !UserDefaults.standard.bool(forKey: "mirror")
            UserDefaults.standard.set(on, forKey: "mirror")
            b.configuration?.title = on ? "Mirror ON" : "Mirror OFF"
            self.changed()
        }
        button("Find laptop") { _ in self.find() }
        button("Type IP") { _ in self.askIP(self.ip, "") }
        button("Share log") { _ in
            self.wake()
            self.present(UIActivityViewController(activityItems: [self.log.joined(separator: "\n")], applicationActivities: nil), animated: true)
        }
        bar.addArrangedSubview(buttons)
        view.addSubview(bar)
        view.addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(wake)))
        UIApplication.shared.isIdleTimerDisabled = true
        listenUSB()
        Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in self?.dim() }
        NotificationCenter.default.addObserver(self, selector: #selector(reconnect), name: UIApplication.didBecomeActiveNotification, object: nil)
        AVCaptureDevice.requestAccess(for: .video) { ok in
            if ok { DispatchQueue.main.async { self.changed() } }
        }
    }

    @objc private func picked() {
        for (n, control) in [lens, model, outline].enumerated() {
            UserDefaults.standard.set(control.selectedSegmentIndex, forKey: "v2set\(n)")
        }
        changed()
    }

    @objc private func changed() {
        lastTouch = CACurrentMediaTime()
        let l = lens.selectedSegmentIndex, fast = model.selectedSegmentIndex == 1, look = outline.selectedSegmentIndex, flip = UserDefaults.standard.bool(forKey: "mirror")
        queue.async { self.mirror = flip; self.configure(l, fast, look) }
    }

    private func configure(_ lensIndex: Int, _ fast: Bool, _ look: Int) {
        session.stopRunning()
        depth = nil
        synchronizer = nil
        depthOutput = nil
        style = look
        depthSize = "NO DEPTH"
        let options = PoseLandmarkerOptions()
        options.baseOptions.modelAssetPath = Bundle.main.path(forResource: fast ? "pose_landmarker_lite" : "pose_landmarker_full", ofType: "task") ?? ""
        options.baseOptions.delegate = .GPU
        options.runningMode = .video
        options.numPoses = 1
        options.shouldOutputSegmentationMasks = look == 0
        landmarker = try? PoseLandmarker(options: options)

        session.beginConfiguration()
        session.inputs.forEach { session.removeInput($0) }
        session.outputs.forEach { session.removeOutput($0) }
        session.sessionPreset = .hd1280x720
        let types: [AVCaptureDevice.DeviceType] = [.builtInUltraWideCamera, .builtInWideAngleCamera, .builtInLiDARDepthCamera]
        guard let cam = AVCaptureDevice.default(types[lensIndex], for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: cam), session.canAddInput(input) else {
            session.commitConfiguration()
            return
        }
        session.addInput(input)
        rotation = AVCaptureDevice.RotationCoordinator(device: cam, previewLayer: nil)
        let video = AVCaptureVideoDataOutput()
        video.alwaysDiscardsLateVideoFrames = true
        video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        video.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(video) { session.addOutput(video) }
        videoOutput = video
        if lensIndex == 2 {
            let output = AVCaptureDepthDataOutput()
            output.isFilteringEnabled = true
            if session.canAddOutput(output) {
                session.addOutput(output)
                depthOutput = output
                // Deliver each picture together with its own depth reading
                synchronizer = AVCaptureDataOutputSynchronizer(dataOutputs: [video, output])
                synchronizer?.setDelegate(self, queue: queue)
            }
        }
        session.commitConfiguration()
        if (try? cam.lockForConfiguration()) != nil {
            fov = cam.activeFormat.videoFieldOfView
            let formats = cam.activeFormat.supportedDepthDataFormats
            if lensIndex == 2, let f = formats.last(where: { CMFormatDescriptionGetMediaSubType($0.formatDescription) == kCVPixelFormatType_DepthFloat32 }) ?? formats.last {
                cam.activeDepthDataFormat = f
            }
            cam.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            cam.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
            cam.unlockForConfiguration()
        }
        session.startRunning()
    }

    func dataOutputSynchronizer(_ sync: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        guard let video = videoOutput, let depthSource = depthOutput, let connection = video.connection(with: .video),
              let frame = collection.synchronizedData(for: video) as? AVCaptureSynchronizedSampleBufferData,
              !frame.sampleBufferWasDropped else { return }
        depth = nil
        if let reading = collection.synchronizedData(for: depthSource) as? AVCaptureSynchronizedDepthData,
           !reading.depthDataWasDropped {
            depth = reading.depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32).depthDataMap
        }
        captureOutput(video, didOutput: frame.sampleBuffer, from: connection)
    }

    // LiDAR distance in metres near a point of the upright picture (middle of 25 readings)
    private func metres(_ x: Float, _ y: Float) -> Float? {
        guard let map = depth, x >= 0, x < 1, y >= 0, y < 1 else { return nil }
        // The depth picture stays in the sensor's own direction, so turn the point back
        var u = x, v = y
        switch Int(rotation?.videoRotationAngleForHorizonLevelCapture ?? 0) {
        case 90: u = y; v = 1 - x
        case 180: u = 1 - x; v = 1 - y
        case 270: u = 1 - y; v = x
        default: break
        }
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return nil }
        let width = CVPixelBufferGetWidth(map), height = CVPixelBufferGetHeight(map)
        let stride = CVPixelBufferGetBytesPerRow(map)
        var found: [Float] = []
        for dy in -2...2 {
            for dx in -2...2 {
                let column = Int(u * Float(width)) + dx, row = Int(v * Float(height)) + dy
                if column < 0 || column >= width || row < 0 || row >= height { continue }
                let value = base.advanced(by: row * stride).assumingMemoryBound(to: Float32.self)[column]
                if value.isFinite && value > 0.2 && value < 6 { found.append(value) }
            }
        }
        if found.count < 9 { return nil }
        found.sort()
        return found[found.count / 2]
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        if !asked { asked = true; askIP(UserDefaults.standard.string(forKey: "ip") ?? "", "") }
    }

    private func askIP(_ old: String, _ note: String) {
        let box = UIAlertController(title: "Laptop IP address", message: note + "Example: 192.168.1.5", preferredStyle: .alert)
        box.addTextField { $0.text = old; $0.keyboardType = .decimalPad }
        box.addAction(UIAlertAction(title: "Connect", style: .default) { _ in
            let text = (box.textFields?.first?.text ?? "").replacingOccurrences(of: ",", with: ".").trimmingCharacters(in: .whitespaces)
            let parts = text.split(separator: ".", omittingEmptySubsequences: false)
            guard parts.count == 4, parts.allSatisfy({ UInt8($0) != nil }) else {
                self.askIP(text, "Not a valid IP address. ")
                return
            }
            UserDefaults.standard.set(text, forKey: "ip")
            self.ip = text
            self.reconnect()
        })
        box.addAction(UIAlertAction(title: "Use cable", style: .cancel) { _ in self.listenUSB() })
        present(box, animated: true)
    }

    @objc private func reconnect() {
        let address = ip
        listenUSB()
        if address.isEmpty { return }
        queue.async {
            self.link?.cancel()
            let connection = NWConnection(host: NWEndpoint.Host(address), port: 5055, using: .udp)
            connection.start(queue: self.queue)
            self.link = connection
            self.listen(connection)
        }
    }

    // The laptop answers every packet, which proves the address is right
    private func listen(_ connection: NWConnection) {
        connection.receiveMessage { [weak self] data, _, _, error in
            if data != nil { self?.lastReply = CACurrentMediaTime() }
            if error == nil { self?.listen(connection) }
        }
    }

    @objc private func wake() {
        lastTouch = CACurrentMediaTime()
        if let level = savedBrightness { UIScreen.main.brightness = level; savedBrightness = nil }
    }

    private func dim() {
        if savedBrightness == nil, presentedViewController == nil, CACurrentMediaTime() - lastTouch > 10 {
            savedBrightness = UIScreen.main.brightness
            UIScreen.main.brightness = 0.01
        }
    }

    // USB: the laptop script connects to this port through the cable
    private func listenUSB() {
        queue.async {
            if self.usbServer?.state == .ready { return }
            self.usbServer?.cancel()
            let tcp = NWProtocolTCP.Options()
            tcp.noDelay = true
            self.usbServer = try? NWListener(using: NWParameters(tls: nil, tcp: tcp), on: 5056)
            self.usbServer?.newConnectionHandler = { c in
                self.usb?.cancel()
                self.usb = c
                self.usbBusy = false
                c.start(queue: self.queue)
            }
            self.usbServer?.start(queue: self.queue)
        }
    }

    private func transmit(_ message: String) {
        guard let cable = usb else {
            link?.send(content: Data(message.utf8), completion: .idempotent)
            return
        }
        if usbBusy { return } // drop a frame rather than build up lag
        usbBusy = true
        cable.send(content: Data((message + "\n").utf8), completion: .contentProcessed { error in
            guard cable === self.usb else { return }
            self.usbBusy = false
            if error == nil { self.lastReply = CACurrentMediaTime() } else { cable.cancel(); self.usb = nil }
        })
    }

    // Asks every address on the local network; only the laptop program answers
    private func find() {
        stats.text = " Searching for laptop..."
        DispatchQueue.global().async {
            var list: UnsafeMutablePointer<ifaddrs>?
            var bases: [String] = []
            if getifaddrs(&list) == 0 {
                var item = list
                while let i = item?.pointee {
                    item = i.ifa_next
                    let name = String(cString: i.ifa_name)
                    guard name.hasPrefix("en") || name.hasPrefix("bridge"), let a = i.ifa_addr, a.pointee.sa_family == UInt8(AF_INET) else { continue }
                    let ip4 = a.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { String(cString: inet_ntoa($0.pointee.sin_addr)) }
                    bases.append(ip4.split(separator: ".").dropLast().joined(separator: "."))
                }
                freeifaddrs(list)
            }
            let sock = socket(AF_INET, SOCK_DGRAM, 0)
            defer { close(sock) }
            var wait = timeval(tv_sec: 2, tv_usec: 0)
            setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &wait, socklen_t(MemoryLayout<timeval>.size))
            let hello = Array("M2;1.7778;".utf8)
            for base in bases {
                for host in 1...254 {
                    var to = sockaddr_in()
                    to.sin_family = sa_family_t(AF_INET)
                    to.sin_port = UInt16(5055).bigEndian
                    to.sin_addr.s_addr = inet_addr("\(base).\(host)")
                    _ = withUnsafePointer(to: &to) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                        sendto(sock, hello, hello.count, 0, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
                    usleep(1000)
                }
            }
            var from = sockaddr_in()
            var size = socklen_t(MemoryLayout<sockaddr_in>.size)
            var answer = [UInt8](repeating: 0, count: 16)
            let got = withUnsafeMutablePointer(to: &from) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                recvfrom(sock, &answer, 16, 0, $0, &size) } }
            let found = got > 0 ? String(cString: inet_ntoa(from.sin_addr)) : nil
            DispatchQueue.main.async {
                if let found = found {
                    UserDefaults.standard.set(found, forKey: "ip")
                    self.ip = found
                    self.reconnect()
                    self.stats.text = " Laptop found: " + found
                } else {
                    self.stats.text = " Laptop not found. Is tracking started?"
                }
            }
        }
    }

    // Mirroring also swaps left and right joints, like a real Kinect view
    private func twin(_ i: Int) -> Int {
        if !mirror || i == 0 { return i }
        if i <= 6 { return i <= 3 ? i + 3 : i - 3 }
        return i % 2 == 1 ? i + 1 : i - 1
    }

    // 96 x 54 body picture: the camera's outline, or a smooth body drawn from the joints
    private func cells(_ result: PoseLandmarkerResult, _ pts: [SIMD2<Float>]) -> [Bool] {
        var grid = [Bool](repeating: false, count: 5184)
        if style == 0, let mask = result.segmentationMasks.first {
            let source = mask.float32Data
            for y in 0..<54 {
                for x in 0..<96 {
                    let sx = (mirror ? 95 - x : x) * mask.width / 96
                    grid[y * 96 + x] = source[(y * mask.height / 54) * mask.width + sx] > 0.5
                }
            }
        } else if style == 1, pts.count == 33 {
            let p = pts.map { $0 * SIMD2<Float>(96, 54) }
            let chest = (p[11] + p[12]) / 2, hips = (p[23] + p[24]) / 2
            let size = max(simd_distance(chest, hips), 6)
            var parts: [(SIMD2<Float>, SIMD2<Float>, Float)] = [(p[0], p[0], 0.28), (p[0], chest, 0.12), (chest, hips, 0.3),
                (p[11], p[23], 0.18), (p[12], p[24], 0.18), (p[11], p[12], 0.16), (p[23], p[24], 0.18)]
            for (a, b) in [(11, 13), (13, 15), (12, 14), (14, 16), (15, 19), (16, 20)] { parts.append((p[a], p[b], 0.11)) }
            for (a, b) in [(23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)] { parts.append((p[a], p[b], 0.14)) }
            for i in 0..<5184 {
                let c = SIMD2<Float>(Float(i % 96) + 0.5, Float(i / 96) + 0.5)
                grid[i] = parts.contains { part in
                    let (a, b, r) = part
                    let ab = b - a
                    let t = max(0, min(1, simd_dot(c - a, ab) / max(simd_length_squared(ab), 0.001)))
                    return simd_distance(c, a + ab * t) < r * size
                }
            }
        }
        return grid
    }

    // Sends every frame, even with nobody in view, so the link never drops
    private func send(_ result: PoseLandmarkerResult, _ w: Double, _ h: Double) -> ([SIMD2<Float>], [Float], [Bool]) {
        var message = String(format: "M2;%.4f;", w / h)
        measured = 0
        hipM = nil
        guard let flat = result.landmarks.first, let world = result.worldLandmarks.first, flat.count == 33, world.count == 33 else {
            transmit(message)
            return ([], [], [])
        }
        let hip = metres((flat[23].x + flat[24].x) / 2, (flat[23].y + flat[24].y) / 2)
        hipM = hip
        var first: [String] = [], second: [String] = []
        var points: [SIMD2<Float>] = [], seen: [Float] = []
        for i in 0..<33 {
            let p = flat[twin(i)], q = world[twin(i)]
            let x = mirror ? 1 - p.x : p.x, v = p.visibility?.floatValue ?? 0
            var z = q.z
            if let hip = hip, v > 0.6, let d = metres(p.x, p.y), abs((d - hip) - q.z) < 0.4 {
                z = 0.3 * q.z + 0.7 * (d - hip)
                measured += 1
            }
            first += [x, p.y, p.z, v].map { String(format: "%.4f", $0) }
            second += [mirror ? -q.x : q.x, q.y, z, v].map { String(format: "%.3f", $0) }
            points.append(SIMD2<Float>(x, p.y))
            seen.append(v)
        }
        let grid = cells(result, points)
        message += (first + second).joined(separator: ",")
        if style != 2 {
            var bytes = [UInt8](repeating: 0, count: 648)
            for i in 0..<5184 where grid[i] { bytes[i / 8] |= UInt8(128 >> (i % 8)) }
            message += "~" + Data(bytes).base64EncodedString()
        }
        transmit(message)
        return (points, seen, grid)
    }

    // Distance from LiDAR, otherwise estimated from how big the torso looks
    private func distance(_ result: PoseLandmarkerResult, _ w: Float, _ h: Float) -> Float? {
        if let hip = hipM { return hip }
        guard let f = result.landmarks.first, let m = result.worldLandmarks.first, f.count == 33, m.count == 33 else { return nil }
        let real = simd_length(SIMD2<Float>(m[11].x + m[12].x - m[23].x - m[24].x, m[11].y + m[12].y - m[23].y - m[24].y)) / 2
        let pixels = simd_length(SIMD2<Float>((f[11].x + f[12].x - f[23].x - f[24].x) * w, (f[11].y + f[12].y - f[23].y - f[24].y) * h)) / 2
        return pixels > 1 ? max(w, h) / 2 / tan(fov * .pi / 360) * real / pixels : nil
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        preview.frame = view.bounds
        dots.frame = view.bounds
        body.frame = view.bounds
        bones.frame = view.bounds
        stats.frame = CGRect(x: 60, y: 16, width: 320, height: 150)
        let size = bar.systemLayoutSizeFitting(UIView.layoutFittingCompressedSize)
        bar.frame = CGRect(x: (view.bounds.width - size.width) / 2, y: view.bounds.height - size.height - 24, width: size.width, height: size.height)
    }

    private func heat() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "normal"
        case .fair: return "warm"
        case .serious: return "hot"
        case .critical: return "very hot"
        @unknown default: return "unknown"
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        let angle = rotation?.videoRotationAngleForHorizonLevelCapture ?? 90
        if connection.videoRotationAngle != angle, connection.isVideoRotationAngleSupported(angle) {
            connection.videoRotationAngle = angle
            return
        }
        let flip = mirror
        DispatchQueue.main.async {
            guard let p = self.preview.connection else { return }
            if p.videoRotationAngle != angle { p.videoRotationAngle = angle }
            if p.isVideoMirroringSupported {
                p.automaticallyAdjustsVideoMirroring = false
                p.isVideoMirrored = flip
            }
        }
        let begin = CACurrentMediaTime()
        let time = Int(CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds * 1000)
        guard let landmarker = landmarker, let picture = CMSampleBufferGetImageBuffer(sampleBuffer),
              let image = try? MPImage(sampleBuffer: sampleBuffer),
              let result = try? landmarker.detect(videoFrame: image, timestampInMilliseconds: time) else { return }
        totalMs += (CACurrentMediaTime() - begin) * 1000
        frames += 1
        let w = CVPixelBufferGetWidth(picture), h = CVPixelBufferGetHeight(picture)
        let (points, seen, grid) = send(result, Double(w), Double(h))
        if let map = depth { depthSize = "\(CVPixelBufferGetWidth(map))x\(CVPixelBufferGetHeight(map))" } else { depthSize = "NO DEPTH" }

        var warning = "Nobody in view"
        if points.count == 33 {
            func gone(_ i: Int) -> Bool { seen[i] < 0.5 || points[i].x < 0.02 || points[i].x > 0.98 || points[i].y < 0.02 || points[i].y > 0.98 }
            var missing: [String] = []
            if gone(0) { missing.append("head") }
            if gone(15) || gone(16) { missing.append("hands") }
            if gone(27) || gone(28) { missing.append("feet") }
            warning = missing.isEmpty ? "Whole body in view" : "CHECK: " + missing.joined(separator: ", ") + " not visible"
        }

        var report: String?
        let elapsed = begin - lastReport
        if elapsed >= 1 {
            let fps = Double(frames) / elapsed, ms = totalMs / Double(frames)
            let far = distance(result, Float(w), Float(h)).map { String(format: "%.2f", $0) } ?? "-"
            let linked = CACurrentMediaTime() - lastReply < 2 ? (usb != nil ? "USB" : "Wi-Fi") : "NOT connected"
            var lines = [String(format: " FPS %.0f   Detection %.1f ms", fps, ms),
                         " Distance \(far) m " + (hipM != nil ? "(LiDAR)" : "(estimate)"),
                         " Heat " + heat() + "   Laptop: " + linked]
            if depthOutput != nil { lines.append(" LiDAR \(depthSize), joints \(measured)/33") }
            lines.append(" " + warning)
            report = lines.joined(separator: "\n")
            if log.count < 3600 {
                log.append(String(format: "%.0f,%.0f,%.1f,", begin, fps, ms) + "\(far),\(depthSize),\(measured),\(heat()),\(linked)")
            }
            // Too slow: switch to the smooth body
            if style == 0, ms > 30 {
                DispatchQueue.main.async { self.outline.selectedSegmentIndex = 1; self.changed() }
            }
            frames = 0
            totalMs = 0
            lastReport = begin
        }

        DispatchQueue.main.async {
            let area = AVMakeRect(aspectRatio: CGSize(width: w, height: h), insideRect: self.view.bounds)
            func spot(_ x: Float, _ y: Float) -> CGPoint {
                CGPoint(x: area.minX + CGFloat(x) * area.width, y: area.minY + CGFloat(y) * area.height)
            }
            let joints = UIBezierPath(), lines = UIBezierPath(), shape = UIBezierPath()
            if points.count == 33 {
                for i in 0..<33 where seen[i] > 0.5 {
                    let s = spot(points[i].x, points[i].y)
                    joints.append(UIBezierPath(ovalIn: CGRect(x: s.x - 4, y: s.y - 4, width: 8, height: 8)))
                }
                for (a, b) in [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)] where seen[a] > 0.5 && seen[b] > 0.5 {
                    lines.move(to: spot(points[a].x, points[a].y))
                    lines.addLine(to: spot(points[b].x, points[b].y))
                }
            }
            for i in grid.indices where grid[i] {
                let s = spot(Float(i % 96) / 96, Float(i / 96) / 54)
                shape.append(UIBezierPath(rect: CGRect(x: s.x, y: s.y, width: area.width / 96, height: area.height / 54)))
            }
            self.dots.path = joints.cgPath
            self.bones.path = lines.cgPath
            self.body.path = shape.cgPath
            if let report = report { self.stats.text = report }
        }
    }
}
