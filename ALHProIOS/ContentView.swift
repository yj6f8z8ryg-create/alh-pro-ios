import PhotosUI
import SwiftUI
import UIKit

struct ContentView: View {
    @StateObject private var model = UpscaleViewModel()
    @State private var pickerItem: PhotosPickerItem?
    @State private var showShareSheet = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    pickerCard
                    previewCard
                    controlsCard
                    if model.isProcessing || model.statusText == "已停止" {
                        progressCard
                    }
                    if let result = model.resultImage {
                        resultCard(result)
                    }
                    footer
                }
                .padding(16)
            }
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationTitle("ALH Pro")
            .navigationBarTitleDisplayMode(.inline)
            .onChange(of: pickerItem) { newItem in
                Task { await model.load(item: newItem) }
            }
            .alert("提示", isPresented: alertBinding) {
                Button("好", role: .cancel) {}
            } message: {
                Text(model.alertMessage ?? "")
            }
            .sheet(isPresented: $showShareSheet) {
                if let result = model.resultImage {
                    ShareSheet(items: [result])
                }
            }
        }
    }

    private var alertBinding: Binding<Bool> {
        Binding(
            get: { model.alertMessage != nil },
            set: { isPresented in
                if !isPresented { model.alertMessage = nil }
            }
        )
    }

    private var cardBackground: some View {
        RoundedRectangle(cornerRadius: 16, style: .continuous)
            .fill(Color(uiColor: .secondarySystemGroupedBackground))
    }

    private var pickerCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("图片超分")
                        .font(.headline)
                    Text("Real-ESRGAN x4plus · Core ML 本地推理")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 12)
                PhotosPicker(
                    selection: $pickerItem,
                    matching: .images,
                    photoLibrary: .shared()
                ) {
                    Label(model.sourceImage == nil ? "选择图片" : "换一张", systemImage: "photo.on.rectangle")
                        .font(.subheadline.weight(.semibold))
                }
                .buttonStyle(.bordered)
                .disabled(model.isProcessing)
            }
        }
        .padding(16)
        .background(cardBackground)
    }

    private var previewCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("原图")
                .font(.caption)
                .foregroundStyle(.secondary)

            if let image = model.sourceImage {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: 300)
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                Text(model.sourceInfoText)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "photo")
                        .font(.system(size: 34))
                        .foregroundStyle(.secondary)
                    Text("选择一张图片开始")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 190)
                .background(Color(uiColor: .tertiarySystemGroupedBackground))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            }
        }
        .padding(16)
        .background(cardBackground)
    }

    private var controlsCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("放大倍率")
                .font(.caption)
                .foregroundStyle(.secondary)

            Picker("放大倍率", selection: $model.scale) {
                Text("2×").tag(2)
                Text("3×").tag(3)
                Text("4×").tag(4)
            }
            .pickerStyle(.segmented)
            .disabled(model.isProcessing)

            if model.sourceImage != nil {
                HStack(alignment: .firstTextBaseline) {
                    Text(model.outputInfoText)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if model.outputIsTooLarge {
                        Text("超出上限")
                            .font(.footnote.weight(.semibold))
                            .foregroundStyle(.red)
                    }
                }
            }

            if model.isProcessing {
                Button(role: .destructive) {
                    model.cancel()
                } label: {
                    Label("停止处理", systemImage: "stop.circle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            } else {
                Button {
                    model.start()
                } label: {
                    Label("开始超分", systemImage: "sparkles")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.sourceImage == nil || model.outputIsTooLarge)
            }
        }
        .padding(16)
        .background(cardBackground)
    }

    private var progressCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(model.statusText.isEmpty ? "处理中…" : model.statusText)
                    .font(.footnote)
                Spacer()
                Text("\(Int((model.progress * 100).rounded()))%")
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            ProgressView(value: min(max(model.progress, 0), 1))
        }
        .padding(16)
        .background(cardBackground)
    }

    private func resultCard(_ image: UIImage) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("结果")
                .font(.headline)

            Image(uiImage: image)
                .resizable()
                .scaledToFit()
                .frame(maxWidth: .infinity, maxHeight: 320)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

            HStack(spacing: 12) {
                Button {
                    model.saveResultToPhotos()
                } label: {
                    Label("保存到相册", systemImage: "square.and.arrow.down")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)

                Button {
                    showShareSheet = true
                } label: {
                    Label("分享", systemImage: "square.and.arrow.up")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            }
        }
        .padding(16)
        .background(cardBackground)
    }

    private var footer: some View {
        Text("P0 预览版：只移植了图片超分。透明图会按白底处理；waifu2x、视频、抠图、音频等功能尚未移植。")
            .font(.caption2)
            .foregroundStyle(.tertiary)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 8)
    }
}
