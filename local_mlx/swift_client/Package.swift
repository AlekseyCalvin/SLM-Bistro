// swift-tools-version: 6.3
import PackageDescription
import Foundation

let local = ProcessInfo.processInfo.environment["BISTRO_ANYLANGUAGEMODEL_PATH"]
let dependency: Package.Dependency = local.map { .package(path: $0) }
    ?? .package(url: "https://github.com/huggingface/AnyLanguageModel", branch: "main")

let package = Package(
    name: "BistroSwiftClient",
    platforms: [.macOS(.v26)],
    products: [.executable(name: "bistro-swift-client", targets: ["BistroSwiftClient"])],
    dependencies: [dependency],
    targets: [.executableTarget(name: "BistroSwiftClient", dependencies: [
        .product(name: "AnyLanguageModel", package: "AnyLanguageModel")
    ])]
)
