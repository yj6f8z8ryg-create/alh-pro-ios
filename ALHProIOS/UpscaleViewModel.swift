import Combine
import Photos
import PhotosUI
import SwiftUI
import UIKit

final class UpscaleJob {
    private let lock = NSLock()
    private var cancelled = false

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }
}

final class UpscaleViewModel: ObservableObject {
    @Published var sourceImage: UIImage?
    @Published var resultImage: UIImage?
    @Published var scale: Int = 2
    @Published var isProcessing = false
    @Published var progress: Double = 0
    @Published var statusText = ""
    @Published var alertMessage: String?

    private var job: UpscaleJob?

    var inputPixelSize: CGSize {
        guard let image = sourceImage else { return .zero }
        if let cgImage = image.cgImage {
            switch image.imageOrientation {
            case .left, .leftMirrored, .right, .rightMirrored:
                return CGSize(width: cgImage.height, height: cgImage.width)
            default:
                return CGSize(width: cgImage.width, height: cgImage.height)
            }
        }
        return CGSize(width: image.size.width * image.scale, height: image.size.height * image.scale)
    }

    var outputPixelSize: CGSize {
        let input = inputPixelSize
        return CGSize(width: input.width * CGFloat(scale), height: input.height * CGFloat(scale))
    }

    var outputIsTooLarge: Bool {
        let output = outputPixelSize
        return Double(output.width) * Double(output.height) > Double(Upscaler.maxOutputPixels)
    }

    var sourceInfoText: String {
        guard sourceImage != nil else { return "" }
        let input = inputPixelSize
        return "原图 \(Int(input.width))×\(Int(input.height))"
    }

    var outputInfoText: String {
        guard sourceImage != nil else { return "" }
        let input = inputPixelSize
        let output = outputPixelSize
        return "\(Int(input.width))×\(Int(input.height)) → \(Int(output.width))×\(Int(output.height))"
    }

    func load(item: PhotosPickerItem?) async {
        guard let item, !isProcessing else { return }
        do {
            guard let data = try await item.loadTransferable(type: Data.self),
                  let image = UIImage(data: data) else {
                alertMessage = "无法读取所选图片。"
                return
            }
            sourceImage = image
            resultImage = nil
            progress = 0
            statusText = ""
            alertMessage = nil
        } catch {
            alertMessage = "读取图片失败：\(error.localizedDescription)"
        }
    }

    func start() {
        guard let source = sourceImage, !isProcessing else { return }
        guard !outputIsTooLarge else {
            alertMessage = "输出尺寸 \(Int(outputPixelSize.width))×\(Int(outputPixelSize.height)) 超过本版本上限，请先缩小图片或选择较小倍率。"
            return
        }

        let selectedScale = scale
        let newJob = UpscaleJob()
        job = newJob
        isProcessing = true
        resultImage = nil
        progress = 0
        statusText = "准备中…"
        alertMessage = nil

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let output = try Upscaler.upscale(
                    image: source,
                    targetScale: selectedScale,
                    isCancelled: { newJob.isCancelled },
                    progress: { value, message in
                        DispatchQueue.main.async {
                            guard let self = self, self.job === newJob else { return }
                            self.progress = value
                            self.statusText = message
                        }
                    }
                )
                DispatchQueue.main.async {
                    guard let self = self, self.job === newJob else { return }
                    self.job = nil
                    self.isProcessing = false
                    self.resultImage = output
                    self.progress = 1
                    self.statusText = "完成"
                }
            } catch UpscaleError.cancelled {
                DispatchQueue.main.async {
                    guard let self = self, self.job === newJob else { return }
                    self.job = nil
                    self.isProcessing = false
                    self.progress = 0
                    self.statusText = "已停止"
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self = self, self.job === newJob else { return }
                    self.job = nil
                    self.isProcessing = false
                    self.statusText = ""
                    self.alertMessage = error.localizedDescription
                }
            }
        }
    }

    func cancel() {
        guard isProcessing else { return }
        job?.cancel()
        statusText = "正在停止…"
    }

    func saveResultToPhotos() {
        guard let image = resultImage else { return }
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { [weak self] status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async {
                    self?.alertMessage = "没有相册写入权限，请在系统设置中允许访问相册。"
                }
                return
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAsset(from: image)
            }, completionHandler: { success, error in
                DispatchQueue.main.async {
                    if success {
                        self?.alertMessage = "已保存到相册。"
                    } else {
                        self?.alertMessage = "保存失败：\(error?.localizedDescription ?? "未知错误")"
                    }
                }
            })
        }
    }
}
