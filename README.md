# ALH Pro iOS（P0 预览版）

ALH Pro 的 iOS 图片超分移植版最小可用版本。

当前只实现了图片超分：

- 单张图片导入
- Real-ESRGAN x4plus（Core ML，fp16）
- 2× / 3× / 4× 输出
- 256×256 分块 + 32px 重叠 + 左/上边缘羽化
- 结果保存到相册、系统分享

## 当前限制

- **仅 Real-ESRGAN x4plus**，waifu2x、动漫模型还没接。
- 透明图先铺白底处理，没有保留 alpha。
- 最大输出 6400 万像素（约 8000×8000）；超过会拒绝处理，避免 iPhone 内存不足。
- 视频超分、补帧、抠图、音频、后处理（锐化/降噪等）都还没移植。
- 只做单图，没有批处理。
- iOS 16.0+，仅 iPhone 竖屏。
- 首版产物是**未签名 IPA**，需要你用证书重签后安装。

## 使用 GitHub Actions 构建

仓库里的 `.github/workflows/build-ipa.yml` 会自动：

1. 下载官方 Real-ESRGAN x4plus 权重
2. 用 coremltools 转成固定 256×256 输入的 Core ML 模型
3. 用 `xcrun coremlcompiler` 编译成 `.mlmodelc`
4. 用 XcodeGen 生成工程，`xcodebuild` 编译未签名 IPA
5. 把 IPA 作为 artifact 上传

操作步骤：

1. 打开仓库的 **Actions** 页。
2. 选 **Build unsigned IPA**，点 **Run workflow**。
3. 等 `Convert Real-ESRGAN to Core ML` 和 `Build unsigned IPA` 两个 job 都变绿。
4. 在该次运行页面底部下载 `ALHProIOS-unsigned-ipa` artifact。
5. 解压得到 `ALHProIOS-unsigned.ipa`，用 Sideloadly / 爱思助手 / 你的签名证书重签后安装。

> 第一次构建要下载 PyTorch、coremltools、权重并转换模型，时间会比较长；后续构建会复用权重和 pip 缓存。
> 首次真机测试建议用一张不超过 1024×1024 的小图，确认链路和速度后再试大图。

## 签名（下一阶段）

当前 workflow 只产出未签名 IPA。

CI 直接签名需要把以下内容放进仓库的 **Settings → Secrets and variables → Actions**：

| Secret | 内容 |
|---|---|
| `BUILD_CERTIFICATE_BASE64` | `.p12` 的 base64 |
| `P12_PASSWORD` | p12 密码 |
| `PROVISIONING_PROFILE_BASE64` | `.mobileprovision` 的 base64 |
| `TEAM_ID` | Apple Developer Team ID |

并且需要先确定：

- Bundle ID：当前默认 `com.alhpro.ios`，要和描述文件里的 App ID 一致
- 描述文件类型：Development / Ad-Hoc / App Store
- 目标设备 UDID 是否已加入描述文件

签名 workflow 会在首版未签名构建跑通后补上。

## 本机 Mac 构建

需要 macOS、Xcode 15+、XcodeGen、Python 3.11。

```bash
# 1. 模型
python3 -m venv .venv
source .venv/bin/activate
pip install "torch==2.4.1" "torchvision==0.19.1" "coremltools==8.1" "numpy<2" "pillow"

mkdir -p weights
curl -fL -o weights/RealESRGAN_x4plus.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth

python scripts/convert_esrgan.py \
  --weights weights/RealESRGAN_x4plus.pth \
  --variant realesrgan-x4plus \
  --tile 256 \
  --precision float16 \
  --out build/RealESRGAN.mlpackage

mkdir -p build/compiled
xcrun coremlcompiler compile build/RealESRGAN.mlpackage build/compiled
mkdir -p ALHProIOS/Resources
cp -R build/compiled/RealESRGAN.mlmodelc ALHProIOS/Resources/

# 2. 工程
brew install xcodegen
xcodegen generate
open ALHProIOS.xcodeproj
```

在 Xcode 里设置自己的 Team / Bundle ID，选择真机运行。

## 工程结构

```
ALHProIOS/
  ALHProIOSApp.swift       App 入口
  ContentView.swift        SwiftUI 界面
  UpscaleViewModel.swift   状态、任务、取消、保存相册
  Upscaler.swift           Core ML 加载 / 分块 / 羽化 / 拼接
  Info.plist
  Assets.xcassets/         AppIcon
  Resources/               CI 注入 RealESRGAN.mlmodelc
scripts/
  convert_esrgan.py        PyTorch Real-ESRGAN → Core ML
  smoke_test_coreml.py     转换后在 macOS 上实际跑一次推理
.github/workflows/
  build-ipa.yml            模型转换 + 未签名 IPA 构建
project.yml                XcodeGen 工程描述
```

## 许可

本项目沿用 ALH Pro 的 GNU GPL v3：可以自由使用、修改、再分发；分发修改版需要以同样许可提供完整源码。第三方组件许可见 `THIRD_PARTY_NOTICES.md`。
