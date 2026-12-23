import Foundation
import CoreML
import CoreImage
import CoreVideo
import UIKit

enum UpscaleError: LocalizedError {
    case invalidImage
    case modelMissing(String)
    case tooLarge(width: Int, height: Int)
    case renderFailed
    case inferenceFailed(String)
    case cancelled

    var errorDescription: String? {
        switch self {
        case .invalidImage:
            return "无法读取这张图片。"
        case .modelMissing(let name):
            return "未找到模型 \(name)。请用构建工作流重新生成并嵌入模型。"
        case .tooLarge(let width, let height):
            return "输出尺寸 \(width)×\(height) 过大。本版本输出上限约 6400 万像素，请先缩小图片或选择较小倍率。"
        case .renderFailed:
            return "图像渲染失败。"
        case .inferenceFailed(let message):
            return "模型推理失败：\(message)"
        case .cancelled:
            return "已停止。"
        }
    }
}

private struct UpscaleTile {
    let x: Int
    let y: Int
    let width: Int
    let height: Int
}

/// Real-ESRGAN x4plus Core ML 推理与分块合成。
///
/// - 模型固定输入 256×256（ImageType，RGB，0...1），输出 4 倍图像。
/// - 大图按 256 像素分块、32 像素重叠，逐块推理后在目标画布上做左/上边缘羽化叠加。
/// - 输出倍率 2x/3x/4x；2x/3x 在每块拼接到画布时缩小，避免先生成整张 4 倍图导致内存爆掉。
enum Upscaler {
    static let modelName = "RealESRGAN"
    static let tileSize = 256
    static let nativeScale = 4
    static let overlap = 32
    static let maxOutputPixels = 64_000_000

    typealias ProgressHandler = (Double, String) -> Void

    static func upscale(
        image: UIImage,
        targetScale: Int,
        isCancelled: @escaping () -> Bool = { false },
        progress: @escaping ProgressHandler = { _, _ in }
    ) throws -> UIImage {
        guard targetScale >= 2 && targetScale <= 4 else {
            throw UpscaleError.invalidImage
        }
        guard let normalized = normalizedCGImage(from: image) else {
            throw UpscaleError.invalidImage
        }

        let base = try flattenOnWhiteIfNeeded(normalized)
        let inputWidth = base.width
        let inputHeight = base.height
        guard inputWidth > 0, inputHeight > 0 else {
            throw UpscaleError.invalidImage
        }

        let outputWidth = inputWidth * targetScale
        let outputHeight = inputHeight * targetScale
        guard Double(outputWidth) * Double(outputHeight) <= Double(maxOutputPixels) else {
            throw UpscaleError.tooLarge(width: outputWidth, height: outputHeight)
        }
        if isCancelled() { throw UpscaleError.cancelled }

        progress(0.02, "加载模型…")

        guard let modelURL = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc") else {
            throw UpscaleError.modelMissing("\(modelName).mlmodelc")
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all

        let model: MLModel
        do {
            model = try MLModel(contentsOf: modelURL, configuration: configuration)
        } catch {
            throw UpscaleError.inferenceFailed(error.localizedDescription)
        }
        if isCancelled() { throw UpscaleError.cancelled }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard let outputContext = CGContext(
            data: nil,
            width: outputWidth,
            height: outputHeight,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            throw UpscaleError.renderFailed
        }
        outputContext.interpolationQuality = (targetScale == nativeScale) ? .none : .high
        outputContext.setFillColor(CGColor(gray: 0, alpha: 1))
        outputContext.fill(CGRect(x: 0, y: 0, width: outputWidth, height: outputHeight))

        let tiles = makeTiles(width: inputWidth, height: inputHeight)
        guard !tiles.isEmpty else { throw UpscaleError.invalidImage }

        let ciContext = CIContext(options: nil)

        for (index, tile) in tiles.enumerated() {
            if isCancelled() { throw UpscaleError.cancelled }

            let fraction = Double(index + 1) / Double(tiles.count)
            progress(0.05 + fraction * 0.94, "超分中 \(index + 1)/\(tiles.count)")

            try autoreleasepool {
                guard let cropped = base.cropping(to: CGRect(
                    x: tile.x,
                    y: tile.y,
                    width: tile.width,
                    height: tile.height
                )) else {
                    throw UpscaleError.renderFailed
                }

                let inputBuffer = try makeInputPixelBuffer(
                    from: cropped,
                    ciContext: ciContext,
                    colorSpace: colorSpace
                )
                let provider = try MLDictionaryFeatureProvider(
                    dictionary: ["input": MLFeatureValue(pixelBuffer: inputBuffer)]
                )

                let result: MLFeatureProvider
                do {
                    result = try model.prediction(from: provider)
                } catch {
                    throw UpscaleError.inferenceFailed(error.localizedDescription)
                }
                guard let outputBuffer = result.featureValue(for: "output")?.imageBufferValue else {
                    throw UpscaleError.inferenceFailed("模型没有返回 output 图像")
                }

                let upscaled = try extractUsefulTile(
                    from: outputBuffer,
                    tile: tile,
                    ciContext: ciContext,
                    colorSpace: colorSpace
                )
                draw(
                    tile: tile,
                    upscaled: upscaled,
                    targetScale: targetScale,
                    canvasHeight: outputHeight,
                    in: outputContext
                )
            }
        }

        if isCancelled() { throw UpscaleError.cancelled }
        guard let outImage = outputContext.makeImage() else {
            throw UpscaleError.renderFailed
        }
        progress(1.0, "完成")
        return UIImage(cgImage: outImage)
    }

    // MARK: - Input normalization

    private static func normalizedCGImage(from image: UIImage) -> CGImage? {
        guard let cgImage = image.cgImage else { return nil }
        if image.imageOrientation == .up { return cgImage }

        let swap = swapsDimensions(image.imageOrientation)
        let size = swap
            ? CGSize(width: cgImage.height, height: cgImage.width)
            : CGSize(width: cgImage.width, height: cgImage.height)

        let source = UIImage(cgImage: cgImage, scale: 1, orientation: image.imageOrientation)
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        format.opaque = false
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        let rendered = renderer.image { _ in
            source.draw(in: CGRect(origin: .zero, size: size))
        }
        return rendered.cgImage
    }

    private static func swapsDimensions(_ orientation: UIImage.Orientation) -> Bool {
        switch orientation {
        case .left, .leftMirrored, .right, .rightMirrored:
            return true
        default:
            return false
        }
    }

    /// P0 版本把带透明通道的图压到白底上；保留 alpha 留到后续版本。
    private static func flattenOnWhiteIfNeeded(_ cgImage: CGImage) throws -> CGImage {
        switch cgImage.alphaInfo {
        case .none, .noneSkipFirst, .noneSkipLast:
            return cgImage
        default:
            break
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(
            data: nil,
            width: cgImage.width,
            height: cgImage.height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            throw UpscaleError.renderFailed
        }
        let rect = CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height)
        context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        context.fill(rect)
        context.draw(cgImage, in: rect)
        guard let flat = context.makeImage() else {
            throw UpscaleError.renderFailed
        }
        return flat
    }

    // MARK: - Tiling

    private static func makeTiles(width: Int, height: Int) -> [UpscaleTile] {
        let step = max(1, tileSize - overlap)
        var tiles: [UpscaleTile] = []
        var y = 0
        while true {
            let tileHeight = min(tileSize, height - y)
            var x = 0
            while true {
                let tileWidth = min(tileSize, width - x)
                tiles.append(UpscaleTile(x: x, y: y, width: tileWidth, height: tileHeight))
                if x + tileWidth >= width { break }
                x += step
            }
            if y + tileHeight >= height { break }
            y += step
        }
        return tiles
    }

    /// 把一块裁出来的图像垫成 256×256：右侧和底部用最边缘像素复制，不拉伸原图。
    private static func makeInputPixelBuffer(
        from cropped: CGImage,
        ciContext: CIContext,
        colorSpace: CGColorSpace
    ) throws -> CVPixelBuffer {
        let attributes: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            tileSize,
            tileSize,
            kCVPixelFormatType_32BGRA,
            attributes as CFDictionary,
            &pixelBuffer
        )
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
            throw UpscaleError.renderFailed
        }

        // 图像贴到 Input 画布的左上角，右侧/底部由 clampedToExtent 复制边缘。
        let image = CIImage(cgImage: cropped)
            .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(tileSize - cropped.height)))
            .clampedToExtent()
            .cropped(to: CGRect(x: 0, y: 0, width: tileSize, height: tileSize))

        ciContext.render(
            image,
            to: buffer,
            bounds: CGRect(x: 0, y: 0, width: tileSize, height: tileSize),
            colorSpace: colorSpace
        )
        return buffer
    }

    /// 模型输出 1024×1024，但只有左上角 `tile * 4` 区域是真实像素；其余是边缘补出来的。
    private static func extractUsefulTile(
        from pixelBuffer: CVPixelBuffer,
        tile: UpscaleTile,
        ciContext: CIContext,
        colorSpace: CGColorSpace
    ) throws -> CGImage {
        let usefulWidth = CGFloat(tile.width * nativeScale)
        let usefulHeight = CGFloat(tile.height * nativeScale)
        let full = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = full.extent
        let usefulRect = CGRect(
            x: extent.minX,
            y: extent.maxY - usefulHeight,
            width: usefulWidth,
            height: usefulHeight
        )
        let cropped = full.cropped(to: usefulRect)
        guard let output = ciContext.createCGImage(
            cropped,
            from: cropped.extent,
            format: .RGBA8,
            colorSpace: colorSpace
        ) else {
            throw UpscaleError.renderFailed
        }
        return output
    }

    // MARK: - Blending

    private static func draw(
        tile: UpscaleTile,
        upscaled: CGImage,
        targetScale: Int,
        canvasHeight: Int,
        in context: CGContext
    ) {
        let destWidth = tile.width * targetScale
        let destHeight = tile.height * targetScale
        let destX = tile.x * targetScale
        // CGContext 原点在左下角；tile.y 从图像顶部算起。
        let destY = canvasHeight - (tile.y + tile.height) * targetScale
        let dest = CGRect(x: destX, y: destY, width: destWidth, height: destHeight)

        context.saveGState()
        if tile.x > 0 || tile.y > 0,
           let mask = makeFadeMask(
               width: destWidth,
               height: destHeight,
               ramp: overlap * targetScale,
               fadeLeft: tile.x > 0,
               fadeTop: tile.y > 0
           ) {
            context.clip(to: dest, mask: mask)
        } else {
            context.clip(to: dest)
        }
        context.draw(upscaled, in: dest)
        context.restoreGState()
    }

    /// 只在新块的左侧/上侧做淡入；先前已经画的块是完整不透明的。
    /// 这样重叠区域就是「新块 alpha * 新块 + (1-alpha) * 旧块」，不会出现双重羽化发暗。
    private static func makeFadeMask(
        width: Int,
        height: Int,
        ramp: Int,
        fadeLeft: Bool,
        fadeTop: Bool
    ) -> CGImage? {
        guard width > 0, height > 0, fadeLeft || fadeTop else { return nil }
        let radius = max(1, min(ramp, min(width, height) / 2))

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ), let rawData = context.data else {
            return nil
        }

        let pixels = rawData.assumingMemoryBound(to: UInt8.self)
        let rowStep = CGBitmapContextGetBytesPerRow(context)
        let denominator = Double(radius)

        // CGBitmapContext 的内存第 0 行对应图像顶部。
        for y in 0..<height {
            let fy = fadeTop ? smoothstep(Double(y) / denominator) : 1.0
            for x in 0..<width {
                let fx = fadeLeft ? smoothstep(Double(x) / denominator) : 1.0
                let value = UInt8(max(0, min(255, (fx * fy * 255.0).rounded())))
                pixels[y * rowStep + x] = value
            }
        }
        return context.makeImage()
    }

    private static func smoothstep(_ value: Double) -> Double {
        let t = max(0, min(1, value))
        return t * t * (3 - 2 * t)
    }
}
