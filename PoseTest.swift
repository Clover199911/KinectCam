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

final class CameraController: UIViewController, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "pose")
    private var device: AVCaptureDevice?
    private var rotation: AVCaptureDevice.RotationCoordinator?
    private lazy var preview = AVCaptureVideoPreviewLayer(session: session)
    private let dots = CAShapeLayer()
    private let stats = UILabel()
    private let picker = UISegmentedControl(items: ["30 FPS", "60 FPS"])
    private var link: NWConnection?
    private var asked = false
    private var landmarker: PoseLandmarker?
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
        stats.text = "Starting..."
        view.addSubview(stats)
        picker.selectedSegmentIndex = 0
        picker.backgroundColor = .lightGray
        picker.addTarget(self, action: #selector(fpsChanged), for: .valueChanged)
        view.addSubview(picker)
        UIApplication.shared.isIdleTimerDisabled = true
        AVCaptureDevice.requestAccess(for: .video) { ok in
            if ok {
                self.queue.async { self.start() }
            } else {
                DispatchQueue.main.async { self.stats.text = "Allow camera in Settings" }
            }
        }
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        if asked { return }
        asked = true
        let box = UIAlertController(title: "Laptop IP address", message: "Example: 192.168.1.5", preferredStyle: .alert)
        box.addTextField { field in
            field.text = UserDefaults.standard.string(forKey: "ip")
            field.keyboardType = .decimalPad
        }
        box.addAction(UIAlertAction(title: "Connect", style: .default) { _ in
            let ip = (box.textFields?.first?.text ?? "")
                .replacingOccurrences(of: ",", with: ".")
                .trimmingCharacters(in: .whitespaces)
            if ip.isEmpty { return }
            UserDefaults.standard.set(ip, forKey: "ip")
            let connection = NWConnection(host: NWEndpoint.Host(ip), port: 5055, using: .udp)
            connection.start(queue: self.queue)
            self.queue.async { self.link = connection }
        })
        present(box, animated: true)
    }

    // Send all 33 landmarks, flat (screen) then 3D (metres)
    private func send(_ result: PoseLandmarkerResult, _ buffer: CMSampleBuffer) {
        guard let link = link, let image = CMSampleBufferGetImageBuffer(buffer),
              let flat = result.landmarks.first, let world = result.worldLandmarks.first else { return }
        var values: [String] = []
        for p in flat {
            values += [p.x, p.y, p.z, p.visibility?.floatValue ?? 0].map { String(format: "%.4f", $0) }
        }
        for p in world {
            values += [p.x, p.y, p.z, p.visibility?.floatValue ?? 0].map { String(format: "%.3f", $0) }
        }
        let aspect = Double(CVPixelBufferGetWidth(image)) / Double(CVPixelBufferGetHeight(image))
        let message = String(format: "M;%.4f;", aspect) + values.joined(separator: ",")
        link.send(content: Data(message.utf8), completion: .idempotent)
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        preview.frame = view.bounds
        dots.frame = view.bounds
        stats.frame = CGRect(x: 16, y: 70, width: 220, height: 100)
        picker.frame = CGRect(x: 40, y: view.bounds.height - 90, width: view.bounds.width - 80, height: 40)
    }

    private func start() {
        // 0.5x lens first, normal lens as a backup
        guard let cam = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back)
                ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: cam) else { return }
        device = cam
        let options = PoseLandmarkerOptions()
        options.baseOptions.modelAssetPath = Bundle.main.path(forResource: "pose_landmarker_full", ofType: "task") ?? ""
        options.baseOptions.delegate = .GPU
        options.runningMode = .video
        options.numPoses = 1
        do { landmarker = try PoseLandmarker(options: options) } catch {
            DispatchQueue.main.async { self.stats.text = "Model error: \(error.localizedDescription)" }
            return
        }
        rotation = AVCaptureDevice.RotationCoordinator(device: cam, previewLayer: nil)
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720
        if session.canAddInput(input) { session.addInput(input) }
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(output) { session.addOutput(output) }
        session.commitConfiguration()
        setFPS(30)
        session.startRunning()
    }

    private func setFPS(_ fps: Int32) {
        guard let d = device,
              d.activeFormat.videoSupportedFrameRateRanges.contains(where: { $0.maxFrameRate >= Double(fps) }),
              (try? d.lockForConfiguration()) != nil else { return }
        d.activeVideoMinFrameDuration = CMTime(value: 1, timescale: fps)
        d.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: fps)
        d.unlockForConfiguration()
    }

    @objc private func fpsChanged() {
        let fps: Int32 = picker.selectedSegmentIndex == 1 ? 60 : 30
        queue.async { self.setFPS(fps) }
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
        let begin = CACurrentMediaTime()
        let time = Int(CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds * 1000)
        guard let landmarker = landmarker,
              let image = try? MPImage(sampleBuffer: sampleBuffer),
              let result = try? landmarker.detect(videoFrame: image, timestampInMilliseconds: time) else { return }
        totalMs += (CACurrentMediaTime() - begin) * 1000
        frames += 1
        send(result, sampleBuffer)

        let people = result.landmarks
        var points: [CGPoint] = []
        for p in people.first ?? [] where (p.visibility?.floatValue ?? 0) > 0.5 {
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
                            Double(frames) / elapsed, totalMs / Double(frames), people.count) + heat()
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
