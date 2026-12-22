// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "moss-on-iphone",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "MossCoreAI",
            targets: ["MossCoreAI"]
        ),
        .executable(
            name: "moss-cli",
            targets: ["moss-cli"]
        ),
    ],
    targets: [
        .target(
            name: "MossCoreAI",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
            ],
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("AVFoundation"),
            ]
        ),
        .executableTarget(
            name: "moss-cli",
            dependencies: ["MossCoreAI"]
        ),
        .testTarget(
            name: "MossCoreAITests",
            dependencies: ["MossCoreAI"]
        ),
    ]
)
