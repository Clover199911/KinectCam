import SwiftUI
import AVFoundation
import MediaPipeTasksVision
import Network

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
    private let outline = UISegmentedControl(items: ["Real outline", "Simple"])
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
    private var useOutline = true
    private var frames = 0
    private var totalMs = 0.0
    private var lastReport = CACurrentMediaTime()

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        preview.videoGravity = .resizeAspect
        view.layer.addSublayer(preview)
        dots.fillColor = UIColor.green.cgColor
        view.layer.addSublayer(dots)
        stats.numberOfLines = 0
        stats.textColor = .white
        stats.backgroundColor = UIColor.black.withAlphaComponent(0.6)
        view.addSubview(stats)
        // First launch: 1x, Accurate, Simple. After that: your last choices
        UserDefaults.standard.register(defaults: ["set0": 1, "set1": 0, "set2": 1])
        for (n, control) in [lens, model, outline].enumerated() {
            control.selectedSegmentIndex = UserDefaults.standard.integer(forKey: "set\(n)")
            control.backgroundColor = .lightGray
            control.addTarget(self, action: #selector(picked), for: .valueChanged)
            bar.addArrangedSubview(control)
        }
        bar.spacing = 12
        view.addSubview(bar)
        view.addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(wake)))
        UIApplication.shared.isIdleTimerDisabled = true
        Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in self?.dim() }
        NotificationCenter.default.addObserver(self, selector: #selector(reconnect), name: UIApplication.didBecomeActiveNotification, object: nil)
        AVCaptureDevice.requestAccess(for: .video) { ok in
            if ok { DispatchQueue.main.async { self.changed() } }
        }
    }

    @objc private func picked() {
        for (n, control) in [lens, model, outline].enumerated() {
            UserDefaults.standard.set(control.selectedSegmentIndex, forKey: "set\(n)")
        }
        changed()
    }

    @objc private func changed() {
        lastTouch = CACurrentMediaTime()
        let l = lens.selectedSegmentIndex, fast = model.selectedSegmentIndex == 1, real = outline.selectedSegmentIndex == 0
        queue.async { self.configure(l, fast, real) }
    }

    private func configure(_ lensIndex: Int, _ fast: Bool, _ real: Bool) {
        session.stopRunning()
        depth = nil
        synchronizer = nil
        depthOutput = nil
        useOutline = real
        let options = PoseLandmarkerOptions()
        options.baseOptions.modelAssetPath = Bundle.main.path(forResource: fast ? "pose_landmarker_lite" : "pose_landmarker_full", ofType: "task") ?? ""
        options.baseOptions.delegate = .GPU
        options.runningMode = .video
        options.numPoses = 2
        options.shouldOutputSegmentationMasks = real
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
        present(box, animated: true)
    }

    @objc private func reconnect() {
        let address = ip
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

    // Shrinks a person's outline to 96 x 54 black/white dots
    private func pack(_ mask: Mask) -> String {
        let source = mask.float32Data
        var bytes = [UInt8](repeating: 0, count: 648)
        for y in 0..<54 {
            for x in 0..<96 where source[(y * mask.height / 54) * mask.width + x * mask.width / 96] > 0.5 {
                let i = y * 96 + x
                bytes[i / 8] |= UInt8(128 >> (i % 8))
            }
        }
        return Data(bytes).base64EncodedString()
    }

    // Sends every frame, even with nobody in view, so the link never drops
    private func send(_ result: PoseLandmarkerResult, _ aspect: Double) {
        var people: [String] = []
        for (n, flat) in result.landmarks.enumerated() where n < result.worldLandmarks.count {
            var values: [String] = []
            for p in flat {
                values += [p.x, p.y, p.z, p.visibility?.floatValue ?? 0].map { String(format: "%.4f", $0) }
            }
            let hipDepth = flat.count > 24 ? metres((flat[23].x + flat[24].x) / 2, (flat[23].y + flat[24].y) / 2) : nil
            for (i, p) in result.worldLandmarks[n].enumerated() {
                var z = p.z
                // With LiDAR, use the measured depth when it is believable
                // Hidden joints and odd readings keep the camera's own estimate
                if let hip = hipDepth, (p.visibility?.floatValue ?? 0) > 0.6,
                   let d = metres(flat[i].x, flat[i].y), abs((d - hip) - p.z) < 0.4 {
                    z = 0.3 * p.z + 0.7 * (d - hip)
                }
                values += [p.x, p.y, z, p.visibility?.floatValue ?? 0].map { String(format: "%.3f", $0) }
            }
            var text = values.joined(separator: ",")
            if useOutline, let masks = result.segmentationMasks, n < masks.count { text += "~" + pack(masks[n]) }
            people.append(text)
        }
        let message = String(format: "M2;%.4f;", aspect) + people.joined(separator: "|")
        link?.send(content: Data(message.utf8), completion: .idempotent)
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        preview.frame = view.bounds
        dots.frame = view.bounds
        stats.frame = CGRect(x: 60, y: 16, width: 230, height: 110)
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
        // Turn the picture upright before detection (phone upright or on its side)
        let angle = rotation?.videoRotationAngleForHorizonLevelCapture ?? 90
        if connection.videoRotationAngle != angle, connection.isVideoRotationAngleSupported(angle) {
            connection.videoRotationAngle = angle
            return
        }
        if preview.connection?.videoRotationAngle != angle {
            DispatchQueue.main.async { self.preview.connection?.videoRotationAngle = angle }
        }
        let begin = CACurrentMediaTime()
        let time = Int(CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds * 1000)
        guard let landmarker = landmarker, let picture = CMSampleBufferGetImageBuffer(sampleBuffer),
              let image = try? MPImage(sampleBuffer: sampleBuffer),
              let result = try? landmarker.detect(videoFrame: image, timestampInMilliseconds: time) else { return }
        totalMs += (CACurrentMediaTime() - begin) * 1000
        frames += 1
        send(result, Double(CVPixelBufferGetWidth(picture)) / Double(CVPixelBufferGetHeight(picture)))

        let people = result.landmarks
        var points: [CGPoint] = []
        for p in people.flatMap({ $0 }) where (p.visibility?.floatValue ?? 0) > 0.5 {
            let x = CGFloat(p.x), y = CGFloat(p.y)
            switch Int(angle) {
            case 0: points.append(CGPoint(x: x, y: y))
            case 180: points.append(CGPoint(x: 1 - x, y: 1 - y))
            case 270: points.append(CGPoint(x: 1 - y, y: x))
            default: points.append(CGPoint(x: y, y: 1 - x))
            }
        }

        var report: String?
        let elapsed = begin - lastReport
        if elapsed >= 1 {
            report = String(format: " FPS: %.0f\n Detection: %.1f ms\n People: %d\n Heat: ",
                            Double(frames) / elapsed, totalMs / Double(frames), people.count) + heat() + (CACurrentMediaTime() - lastReply < 2 ? "\n Laptop: connected" : "\n Laptop: NOT connected")
            // Too slow: drop the real outline first, which does not affect scores
            if useOutline, totalMs / Double(frames) > 30 {
                DispatchQueue.main.async { self.outline.selectedSegmentIndex = 1; self.changed() }
            }
            frames = 0
            totalMs = 0
            lastReport = begin
        }

        DispatchQueue.main.async {
            let path = UIBezierPath()
            for p in points {
                let s = self.preview.layerPointConverted(fromCaptureDevicePoint: p)
                path.append(UIBezierPath(ovalIn: CGRect(x: s.x - 4, y: s.y - 4, width: 8, height: 8)))
            }
            self.dots.path = path.cgPath
            if let report = report { self.stats.text = report }
        }
    }
}
