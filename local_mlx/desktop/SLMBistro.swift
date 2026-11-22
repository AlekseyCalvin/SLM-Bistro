// SLM Bistro desktop shell: starts the local Bistro server (Python, `bistro_local.app`, the lean host) and shows it
// in a native window. AppKit + WebKit only, no other dependencies. The page reaches the shell through
// webkit.messageHandlers.bistro: {op: "pick"} opens the open panel, {op: "reveal"} shows a path in Finder, and files
// dropped on the window arrive with their real paths (window.__nxDrop).
//
// Settings come from Contents/Resources/launcher.json (written by build_app.sh), overridden key by key by
// ~/Library/Application Support/SLM Bistro/launcher.json:
//   python   existing interpreter that runs the server (default: <envDir>/bin/python)
//   source   folder holding bistro/, assets/ and bistro_local/ (or local_mlx/bistro_local/)   (default: the bundle's)
//   envDir   existing runtime location (default: Application Support/SLM Bistro/env)
//   port     first port to try (default 7862; 7863 is kept free for the Hugging Face sign-in redirect)
//   env      extra environment variables for the server, e.g. {"BISTRO_LOCAL_ROOT": "/Volumes/Fast/bistro"}
//   devtools true enables Inspect Element
import AppKit
import WebKit

let fm = FileManager.default
let home = fm.homeDirectoryForCurrentUser
let supportDir = home.appendingPathComponent("Library/Application Support/SLM Bistro")
let logURL = ProcessInfo.processInfo.environment["BISTRO_LOG_DIR"].map {
    URL(fileURLWithPath: $0).appendingPathComponent("server.log")
} ?? home.appendingPathComponent("Library/Logs/SLM Bistro/server.log")
let resources = Bundle.main.resourceURL!
let oauthPort = 7863

struct Config {
    var python: String
    var source: String
    var envDir: String
    var port: Int
    var env: [String: String]
    var devtools: Bool

    static func load() -> Config {
        var d: [String: Any] = [:]
        let override = ProcessInfo.processInfo.environment["BISTRO_LAUNCHER_CONFIG"].map { URL(fileURLWithPath: $0) }
            ?? supportDir.appendingPathComponent("launcher.json")
        for url in [resources.appendingPathComponent("launcher.json"), override] {
            if let data = try? Data(contentsOf: url),
               let j = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
                d.merge(j) { _, new in new }
            }
        }
        func path(_ k: String) -> String? { (d[k] as? String).map { ($0 as NSString).expandingTildeInPath } }
        let envDir = path("envDir") ?? supportDir.appendingPathComponent("env").path
        var layerRoot = resources.appendingPathComponent("layers")
        let settings = ((d["env"] as? [String: String])?["BISTRO_SETTINGS_DIR"]
            ?? ProcessInfo.processInfo.environment["BISTRO_SETTINGS_DIR"]).map { URL(fileURLWithPath: $0) }
            ?? home.appendingPathComponent(".bistro_local")
        if d["python"] == nil,
           let data = try? Data(contentsOf: settings.appendingPathComponent("runtime-selection.json")),
           let selection = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
           let root = selection["root"] as? String,
           fm.isExecutableFile(atPath: root + "/app-ui/bin/python"),
           fm.isExecutableFile(atPath: root + "/app-native/bin/python") {
            layerRoot = URL(fileURLWithPath: root)
        }
        let bundledUI = layerRoot.appendingPathComponent("app-ui/bin/python").path
        var environment = d["env"] as? [String: String] ?? [:]
        if fm.fileExists(atPath: layerRoot.appendingPathComponent("app-native").path), environment["BISTRO_LAYER_ROOT"] == nil {
            environment["BISTRO_LAYER_ROOT"] = layerRoot.path
        }
        return Config(python: path("python") ?? (fm.isExecutableFile(atPath: bundledUI) ? bundledUI : envDir + "/bin/python"),
                      source: path("source") ?? resources.appendingPathComponent("app").path,
                      envDir: envDir,
                      port: d["port"] as? Int ?? 7862,
                      env: environment,
                      devtools: d["devtools"] as? Bool ?? false)
    }
}

func portIsFree(_ port: Int) -> Bool {
    let s = socket(AF_INET, SOCK_STREAM, 0)
    guard s >= 0 else { return false }
    defer { close(s) }
    var on: Int32 = 1   // as uvicorn binds: a port in TIME_WAIT after a quit counts as free
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, socklen_t(MemoryLayout<Int32>.size))
    var addr = sockaddr_in()
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = in_port_t(UInt16(port).bigEndian)
    addr.sin_addr.s_addr = inet_addr("127.0.0.1")
    return withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(s, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0 }
    }
}

func uvPath() -> String? {
    let bundled = resources.appendingPathComponent("uv").path
    if fm.isExecutableFile(atPath: bundled) { return bundled }
    return ["/opt/homebrew/bin/uv", "/usr/local/bin/uv", home.appendingPathComponent(".local/bin/uv").path]
        .first { fm.isExecutableFile(atPath: $0) }
}

func jsString(_ s: String) -> String {
    let data = try! JSONSerialization.data(withJSONObject: [s])
    return String(String(data: data, encoding: .utf8)!.dropFirst().dropLast())
}

func tail(_ url: URL, bytes: Int = 6000) -> String {
    guard let h = try? FileHandle(forReadingFrom: url) else { return "" }
    defer { try? h.close() }
    let end = (try? h.seekToEnd()) ?? 0
    try? h.seek(toOffset: end > UInt64(bytes) ? end - UInt64(bytes) : 0)
    return String(decoding: h.readDataToEndOfFile(), as: UTF8.self)
}

func layerEnvironment(_ python: String, _ original: [String: String], _ liveSource: [String]) -> ([String: String], Bool) {
    let layer = URL(fileURLWithPath: python).deletingLastPathComponent().deletingLastPathComponent()
    let metadata = layer.appendingPathComponent("share/venv/metadata/venvstacks_layer.json")
    guard let bytes = try? Data(contentsOf: metadata),
          let config = (try? JSONSerialization.jsonObject(with: bytes)) as? [String: Any],
          let base = config["base_python"] as? String, let site = config["site_dir"] as? String else {
        return (original, false)
    }
    func path(_ name: String) -> String { layer.appendingPathComponent(name).standardizedFileURL.path }
    let runtime = URL(fileURLWithPath: path(base)).deletingLastPathComponent().deletingLastPathComponent()
    let sites = [path(site)] + (config["pylib_dirs"] as? [String] ?? []).map(path)
    let libs = [path("share/venv/dynlib")] + (config["dynlib_dirs"] as? [String] ?? []).map(path)
    var env = original
    env["PYTHONHOME"] = runtime.path
    env["PYTHONPATH"] = (liveSource + sites).joined(separator: ":")
    env["PYTHONNOUSERSITE"] = "1"
    env["DYLD_LIBRARY_PATH"] = libs.joined(separator: ":")
    env["BISTRO_LAYER_ROOT"] = layer.deletingLastPathComponent().path
    return (env, true)
}

/// Files dropped anywhere on the window reach the page with their real paths (a browser hands over only names and
/// bytes). Other drags, such as text into a field, keep WebKit's own handling.
final class DropWebView: WKWebView {
    var dragging = false

    func fileURLs(_ info: NSDraggingInfo) -> [URL] {
        let opts: [NSPasteboard.ReadingOptionKey: Any] = [.urlReadingFileURLsOnly: true]
        return info.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: opts) as? [URL] ?? []
    }

    func veil(_ on: Bool) {
        guard on != dragging else { return }
        dragging = on
        evaluateJavaScript("window.__nxDragging && __nxDragging(\(on))")
    }

    override func draggingEntered(_ info: NSDraggingInfo) -> NSDragOperation {
        if fileURLs(info).isEmpty { return super.draggingEntered(info) }
        veil(true)
        return .copy
    }

    override func draggingUpdated(_ info: NSDraggingInfo) -> NSDragOperation {
        fileURLs(info).isEmpty ? super.draggingUpdated(info) : .copy
    }

    override func draggingExited(_ info: NSDraggingInfo?) {
        if dragging { veil(false) } else { super.draggingExited(info) }
    }

    override func prepareForDragOperation(_ info: NSDraggingInfo) -> Bool {
        fileURLs(info).isEmpty ? super.prepareForDragOperation(info) : true
    }

    override func performDragOperation(_ info: NSDraggingInfo) -> Bool {
        let urls = fileURLs(info)
        if urls.isEmpty { return super.performDragOperation(info) }
        dragging = false
        // page coordinates: CSS pixels from the top left, at the page's zoom
        let p = convert(info.draggingLocation, from: nil)
        let x = p.x / pageZoom, y = (isFlipped ? p.y : bounds.height - p.y) / pageZoom
        let data = (try? JSONSerialization.data(withJSONObject: urls.map { $0.path })) ?? Data("[]".utf8)
        evaluateJavaScript("window.__nxDrop && __nxDrop(\(String(decoding: data, as: UTF8.self)), \(x), \(y))")
        return true
    }

    override func concludeDragOperation(_ info: NSDraggingInfo?) {
        if let info, !fileURLs(info).isEmpty { return }
        super.concludeDragOperation(info)
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate,
                         WKScriptMessageHandler {
    var window: NSWindow!
    var web: WKWebView!
    var cfg = Config.load()
    var port = 7862
    var proc: Process?
    var phase = "starting"        // starting · up · down (restarting) · failed · setup
    var stopping = false
    var timer: Timer?
    var saveTargets: [ObjectIdentifier: URL] = [:]
    var logSize: UInt64 = 0
    var logQuietSince = Date()

    var appURL: URL { URL(string: "http://127.0.0.1:\(port)/")! }

    // MARK: start-up
    func applicationDidFinishLaunching(_ n: Notification) {
        buildMenu()
        buildWindow()
        prepareLayers()
    }

    /// Signed resources stay immutable: derive deployment paths in the child process environment.
    func prepareLayers() {
        if fm.isExecutableFile(atPath: cfg.python) { launch() } else { setUp() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ n: Notification) { stopServer() }

    func buildWindow() {
        let conf = WKWebViewConfiguration()
        conf.userContentController.add(self, name: "bistro")
        // tells the page this shell answers {op: "pick" | "reveal"} and delivers dropped paths
        conf.userContentController.addUserScript(WKUserScript(source: "window.__nxShell = 2;",
                                                              injectionTime: .atDocumentStart, forMainFrameOnly: true))
        conf.websiteDataStore = .default()
        if cfg.devtools { conf.preferences.setValue(true, forKey: "developerExtrasEnabled") }
        web = DropWebView(frame: .zero, configuration: conf)
        web.navigationDelegate = self
        web.uiDelegate = self
        web.underPageBackgroundColor = NSColor(red: 0x12 / 255, green: 0x13 / 255, blue: 0x15 / 255, alpha: 1)
        web.isInspectable = cfg.devtools
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1440, height: 920),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "SLM Bistro"
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = web.underPageBackgroundColor
        window.contentView = web
        window.minSize = NSSize(width: 980, height: 640)   // the one-screen layout: module bar, rail, panel, stage
        window.center()
        window.setFrameAutosaveName("SLMBistroMain")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    /// Runtime selection is explicit: launching a thin shell never creates another environment.
    func setUp() {
        fail("Python runtime missing", "Select an existing compatible Python in \(supportDir.path)/launcher.json " +
             "using the \"python\" setting. Expected: \(cfg.python). " +
             "Launching the app does not download or install libraries automatically.")
    }

    func launch() {
        port = ([cfg.port] + Array(cfg.port + 1...cfg.port + 40)).first { $0 != oauthPort && portIsFree($0) } ?? cfg.port
        try? fm.createDirectory(at: logURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        fm.createFile(atPath: logURL.path, contents: nil)   // a fresh log per launch
        guard let log = try? FileHandle(forWritingTo: logURL) else { return fail("Cannot write the log", logURL.path) }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: cfg.python)
        var env = ProcessInfo.processInfo.environment
        var pypath = [cfg.source]
        if fm.fileExists(atPath: cfg.source + "/local_mlx/bistro_local") { pypath.append(cfg.source + "/local_mlx") }
        env["PYTHONPATH"] = pypath.joined(separator: ":")
        env["PATH"] = (cfg.python as NSString).deletingLastPathComponent + ":" + (env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin")
        env["PORT"] = String(port)
        env["BISTRO_OPEN_BROWSER"] = "0"
        env["BISTRO_PARENT_PID"] = String(getpid())
        env["GRADIO_ANALYTICS_ENABLED"] = "False"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if let uv = uvPath() { env["BISTRO_UV"] = uv }
        env.merge(cfg.env) { _, new in new }
        let source = cfg.source == resources.appendingPathComponent("app").path ? [] : pypath
        let layered = layerEnvironment(cfg.python, env, source)
        env = layered.0
        p.arguments = layered.1 ? ["-S", "-P", "-m", "bistro_local.app"] : ["-m", "bistro_local.app"]
        p.environment = env
        p.currentDirectoryURL = URL(fileURLWithPath: cfg.source)
        p.standardOutput = log
        p.standardError = log
        p.terminationHandler = { pr in
            let code = pr.terminationStatus
            DispatchQueue.main.async { self.serverExited(code) }
        }
        do { try p.run() } catch { return fail("Could not start the server", "\(cfg.python): \(error.localizedDescription)") }
        proc = p
        stopping = false
        phase = "starting"
        logSize = 0
        logQuietSince = Date()
        splash("Starting", "Loading the libraries and building the interface…")
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { _ in
            DispatchQueue.main.async { self.tick() }
        }
    }

    // MARK: health: show the app once it answers; a restart from ◉ SETTINGS (same process, os.execv) reloads it
    func tick() {
        if phase == "starting" || phase == "down" {
            showLog(tail(logURL))
            // a first touch of an external drive or a protected folder waits on a macOS consent dialog
            let size = (try? fm.attributesOfItem(atPath: logURL.path)[.size] as? UInt64) ?? 0
            if size != logSize { logSize = size; logQuietSince = Date() }
            let quiet = Date().timeIntervalSince(logQuietSince) > 20
            web.evaluateJavaScript("window.setHint && setHint(\(quiet))")
        }
        // The root page embeds the full UI configuration (megabytes). A liveness
        // check must not rebuild/download it every second while the app is idle.
        let healthURL = appURL.appendingPathComponent("gradio_api").appendingPathComponent("app_id")
        var req = URLRequest(url: healthURL, timeoutInterval: 2)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        URLSession.shared.dataTask(with: req) { _, resp, _ in
            let ok = (resp as? HTTPURLResponse)?.statusCode == 200
            DispatchQueue.main.async { self.health(ok) }
        }.resume()
    }

    func health(_ ok: Bool) {
        switch (phase, ok) {
        case ("starting", true), ("down", true):
            phase = "up"
            web.load(URLRequest(url: appURL))
        case ("up", false):
            phase = "down"
            splash("Restarting", "The server is restarting (new libraries load on the way back).")
        default:
            break
        }
    }

    func serverExited(_ code: Int32) {
        proc = nil
        guard !stopping else { return }
        timer?.invalidate()
        phase = "failed"
        fail("The server stopped (exit \(code))", "The log is below and in \(logURL.path).", log: tail(logURL, bytes: 12000))
    }

    func stopServer() {
        stopping = true
        timer?.invalidate()
        guard let p = proc, p.isRunning else { return }
        p.terminate()
        let deadline = Date().addingTimeInterval(4)
        while p.isRunning && Date() < deadline { usleep(100_000) }
        if p.isRunning { kill(p.processIdentifier, SIGKILL) }
    }

    @objc func restartServer(_ sender: Any?) {
        stopServer()
        cfg = Config.load()
        fm.isExecutableFile(atPath: cfg.python) ? launch() : setUp()
    }

    // MARK: splash page (start-up, restarts, errors)
    func splash(_ title: String, _ sub: String, log: String = "", buttons: Bool = false) {
        let esc = { (s: String) in s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;") }
        let fonts = URL(fileURLWithPath: cfg.source).appendingPathComponent("assets/fonts")
        let html = """
        <!doctype html><meta charset=utf-8><style>
        @font-face{font-family:Bebas;src:url('BebasNeue-Regular.ttf')}
        @font-face{font-family:Plex;src:url('IBMPlexMono-Regular.ttf')}
        :root{color-scheme:dark}
        body{margin:0;background:#121315;color:#e9e6dd;font:14px Plex,Menlo,monospace;height:100vh;display:flex;
             flex-direction:column;justify-content:center;padding:0 9vw;box-sizing:border-box}
        h1{font:64px/1 Bebas,Impact,sans-serif;letter-spacing:.04em;margin:0 0 6px;border-left:10px solid #c1272d;
           padding-left:18px}
        h1 b{color:#c9a227;font-weight:normal}
        p{color:#cac6ba;max-width:70ch;margin:8px 0 18px 28px}
        pre{background:#17181b;border:1px solid #36373c;color:#94917f;padding:12px 14px;height:38vh;overflow:auto;
            white-space:pre-wrap;margin:0 0 0 28px;font:12px/1.45 Plex,Menlo,monospace}
        button{font:20px Bebas,Impact,sans-serif;letter-spacing:.06em;background:#c1272d;color:#e9e6dd;border:0;
               padding:8px 22px;margin:16px 0 0 28px;cursor:pointer}
        button.alt{background:transparent;border:1px solid #c9a227;color:#c9a227;margin-left:10px}
        </style>
        <h1>SLM <b>/</b> BISTRO · \(esc(title))</h1><p>\(esc(sub))</p>
        <p id=hint style="display:none;color:#c9a227">Waiting… If macOS asks whether SLM Bistro may access a drive or
        folder (the dialog can be behind this window), allow it: the models and outputs live there. System Settings →
        Privacy &amp; Security → Files and Folders changes it later.</p><pre id=log>\(esc(log))</pre>
        \(buttons ? "<div><button onclick=\"webkit.messageHandlers.bistro.postMessage('restart')\">Start Again</button>" +
                    "<button class=alt onclick=\"webkit.messageHandlers.bistro.postMessage('log')\">Open Log</button></div>" : "")
        <script>function setLog(t){const e=document.getElementById('log');e.textContent=t;e.scrollTop=e.scrollHeight}
        function setHint(on){document.getElementById('hint').style.display=on?'block':'none'}</script>
        """
        web.loadHTMLString(html, baseURL: fonts.appendingPathComponent("/"))
    }

    func showLog(_ text: String) {
        web.evaluateJavaScript("window.setLog && setLog(\(jsString(text)))")
    }

    func fail(_ title: String, _ sub: String, log: String = "") {
        phase = "failed"
        splash(title, sub, log: log, buttons: true)
    }

    nonisolated func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) {
        MainActor.assumeIsolated {
            if let d = m.body as? [String: Any], let op = d["op"] as? String {
                switch op {
                case "pick": self.pick(d)
                case "reveal":
                    if let p = d["path"] as? String, fm.fileExists(atPath: p) {
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: p)])
                    }
                default: break
                }
                return
            }
            switch m.body as? String {
            case "restart": self.restartServer(nil)
            case "log": NSWorkspace.shared.open(logURL)
            default: break
            }
        }
    }

    /// The page's 📎 and path fields: one open panel for files, folders or both, answered through __nxReply.
    func pick(_ d: [String: Any]) {
        let id = d["id"] as? Int ?? 0
        let mode = d["mode"] as? String ?? "any"   // any · file · folder
        let panel = NSOpenPanel()
        panel.canChooseFiles = mode != "folder"
        panel.canChooseDirectories = mode != "file"
        panel.allowsMultipleSelection = d["multiple"] as? Bool ?? false
        panel.canCreateDirectories = true
        panel.resolvesAliases = true
        panel.treatsFilePackagesAsDirectories = mode == "folder"
        if let msg = d["message"] as? String, !msg.isEmpty { panel.message = msg }
        if let start = d["start"] as? String, !start.isEmpty {
            var u = URL(fileURLWithPath: (start as NSString).expandingTildeInPath)
            var dir: ObjCBool = false
            if fm.fileExists(atPath: u.path, isDirectory: &dir) {
                if !dir.boolValue { u.deleteLastPathComponent() }
                panel.directoryURL = u
            }
        }
        panel.beginSheetModal(for: window) { resp in
            let paths = resp == .OK ? panel.urls.map { $0.path } : []
            let data = (try? JSONSerialization.data(withJSONObject: paths)) ?? Data("[]".utf8)
            self.web.evaluateJavaScript("window.__nxReply && __nxReply(\(id), \(String(decoding: data, as: UTF8.self)))")
        }
    }

    // MARK: navigation: the app stays in the window, other sites open in the browser, files download
    func isApp(_ u: URL) -> Bool { (u.host == "127.0.0.1" || u.host == "localhost") && u.port == port }

    func webView(_ w: WKWebView, decidePolicyFor a: WKNavigationAction,
                 decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void) {
        if a.shouldPerformDownload { return decisionHandler(.download) }
        guard let u = a.request.url, let scheme = u.scheme else { return decisionHandler(.allow) }
        if isApp(u) || ["about", "blob", "data", "file"].contains(scheme) || a.targetFrame?.isMainFrame == false {
            return decisionHandler(.allow)
        }
        NSWorkspace.shared.open(u)
        decisionHandler(.cancel)
    }

    func webView(_ w: WKWebView, decidePolicyFor r: WKNavigationResponse,
                 decisionHandler: @escaping @MainActor (WKNavigationResponsePolicy) -> Void) {
        let disp = (r.response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Disposition") ?? ""
        decisionHandler(!r.canShowMIMEType || disp.lowercased().hasPrefix("attachment") ? .download : .allow)
    }

    func webView(_ w: WKWebView, navigationAction a: WKNavigationAction, didBecome d: WKDownload) { d.delegate = self }
    func webView(_ w: WKWebView, navigationResponse r: WKNavigationResponse, didBecome d: WKDownload) { d.delegate = self }

    func download(_ d: WKDownload, decideDestinationUsing r: URLResponse, suggestedFilename: String,
                  completionHandler: @escaping @MainActor (URL?) -> Void) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.directoryURL = fm.urls(for: .downloadsDirectory, in: .userDomainMask).first
        panel.beginSheetModal(for: window) { resp in
            guard resp == .OK, let u = panel.url else { return completionHandler(nil) }
            try? fm.removeItem(at: u)   // the panel already asked before replacing
            self.saveTargets[ObjectIdentifier(d)] = u
            completionHandler(u)
        }
    }

    func downloadDidFinish(_ d: WKDownload) {
        if let u = saveTargets.removeValue(forKey: ObjectIdentifier(d)) { NSWorkspace.shared.activateFileViewerSelecting([u]) }
    }

    func download(_ d: WKDownload, didFailWithError e: Error, resumeData: Data?) {
        saveTargets.removeValue(forKey: ObjectIdentifier(d))
        alert("Download failed", e.localizedDescription)
    }

    func webView(_ w: WKWebView, createWebViewWith c: WKWebViewConfiguration, for a: WKNavigationAction,
                 windowFeatures f: WKWindowFeatures) -> WKWebView? {
        if let u = a.request.url {
            if isApp(u) { w.load(a.request) } else { NSWorkspace.shared.open(u) }
        }
        return nil
    }

    func webView(_ w: WKWebView, runOpenPanelWith p: WKOpenPanelParameters, initiatedByFrame f: WKFrameInfo,
                 completionHandler: @escaping @MainActor ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = p.allowsMultipleSelection
        panel.canChooseDirectories = p.allowsDirectories
        panel.canChooseFiles = true
        panel.beginSheetModal(for: window) { completionHandler($0 == .OK ? panel.urls : nil) }
    }

    func webView(_ w: WKWebView, runJavaScriptAlertPanelWithMessage m: String, initiatedByFrame f: WKFrameInfo,
                 completionHandler: @escaping @MainActor () -> Void) {
        alert("SLM Bistro", m)
        completionHandler()
    }

    func webView(_ w: WKWebView, runJavaScriptConfirmPanelWithMessage m: String, initiatedByFrame f: WKFrameInfo,
                 completionHandler: @escaping @MainActor (Bool) -> Void) {
        let a = NSAlert()
        a.messageText = m
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Cancel")
        completionHandler(a.runModal() == .alertFirstButtonReturn)
    }

    func webView(_ w: WKWebView, runJavaScriptTextInputPanelWithPrompt p: String, defaultText: String?,
                 initiatedByFrame f: WKFrameInfo, completionHandler: @escaping @MainActor (String?) -> Void) {
        let a = NSAlert()
        a.messageText = p
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        field.stringValue = defaultText ?? ""
        a.accessoryView = field
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Cancel")
        completionHandler(a.runModal() == .alertFirstButtonReturn ? field.stringValue : nil)
    }

    func alert(_ title: String, _ text: String) {
        let a = NSAlert()
        a.messageText = title
        a.informativeText = text
        a.runModal()
    }

    // MARK: menus
    @objc func reloadPage(_ s: Any?) {
        if phase == "up" { web.reload() } else { tick() }
    }
    @objc func zoomIn(_ s: Any?) { web.pageZoom = min(web.pageZoom + 0.1, 2.5) }
    @objc func zoomOut(_ s: Any?) { web.pageZoom = max(web.pageZoom - 0.1, 0.5) }
    @objc func zoomReset(_ s: Any?) { web.pageZoom = 1 }
    @objc func openLog(_ s: Any?) { NSWorkspace.shared.open(logURL) }
    @objc func openSettingsFolder(_ s: Any?) {
        let dir = home.appendingPathComponent(".bistro_local")
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(dir)
    }
    @objc func openLauncherConfig(_ s: Any?) {
        try? fm.createDirectory(at: supportDir, withIntermediateDirectories: true)
        let f = supportDir.appendingPathComponent("launcher.json")
        if !fm.fileExists(atPath: f.path) { fm.createFile(atPath: f.path, contents: Data("{\n}\n".utf8)) }
        NSWorkspace.shared.activateFileViewerSelecting([f])
    }
    @objc func openSpace(_ s: Any?) { NSWorkspace.shared.open(URL(string: "https://huggingface.co/spaces/AlekseyCalvin/SLM_Bistro")!) }

    func buildMenu() {
        let main = NSMenu()
        func menu(_ title: String, _ items: [NSMenuItem]) -> NSMenu {
            let m = NSMenu(title: title)
            items.forEach(m.addItem)
            let host = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            host.submenu = m
            main.addItem(host)
            return m
        }
        func item(_ t: String, _ a: Selector?, _ k: String = "", _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let i = NSMenuItem(title: t, action: a, keyEquivalent: k)
            i.keyEquivalentModifierMask = mods
            return i
        }
        _ = menu("SLM Bistro", [
            item("About SLM Bistro", #selector(NSApplication.orderFrontStandardAboutPanel(_:))), .separator(),
            item("Hide SLM Bistro", #selector(NSApplication.hide(_:)), "h"),
            item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            item("Show All", #selector(NSApplication.unhideAllApplications(_:))), .separator(),
            item("Quit SLM Bistro", #selector(NSApplication.terminate(_:)), "q")])
        _ = menu("File", [
            item("Restart Server", #selector(restartServer(_:)), "r", [.command, .shift]),
            item("Show Server Log", #selector(openLog(_:)), "l", [.command, .shift]),
            item("Open Settings Folder", #selector(openSettingsFolder(_:))),
            item("Show Launcher Settings File", #selector(openLauncherConfig(_:))), .separator(),
            item("Close Window", #selector(NSWindow.performClose(_:)), "w")])
        _ = menu("Edit", [
            item("Undo", Selector(("undo:")), "z"), item("Redo", Selector(("redo:")), "z", [.command, .shift]), .separator(),
            item("Cut", #selector(NSText.cut(_:)), "x"), item("Copy", #selector(NSText.copy(_:)), "c"),
            item("Paste", #selector(NSText.paste(_:)), "v"), item("Select All", #selector(NSText.selectAll(_:)), "a")])
        _ = menu("View", [
            item("Reload", #selector(reloadPage(_:)), "r"), .separator(),
            item("Actual Size", #selector(zoomReset(_:)), "0"), item("Zoom In", #selector(zoomIn(_:)), "+"),
            item("Zoom Out", #selector(zoomOut(_:)), "-"), .separator(),
            item("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control])])
        let win = menu("Window", [
            item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            item("Zoom", #selector(NSWindow.performZoom(_:)))])
        _ = menu("Help", [item("SLM Bistro on Hugging Face", #selector(openSpace(_:)))])
        NSApp.mainMenu = main
        NSApp.windowsMenu = win
    }
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    let delegate = AppDelegate()
    app.delegate = delegate
    app.setActivationPolicy(.regular)
    app.run()
}
