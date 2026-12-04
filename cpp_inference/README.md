# High-Performance C++ ONNXRuntime Inference Engine

This subproject implements an ultra-low latency C++ inference engine for StyleGAN and deepfake detection, achieving sub-5ms inference per facial crop.

## Architecture
- **Inference Runtime**: Microsoft ONNXRuntime C++ API (`onnxruntime_cxx_api.h`).
- **Vision Preprocessing**: OpenCV C++ (`cv::Mat`, `cv::cvtColor`, `cv::resize`).
- **Memory Layout**: Planar `[1, 3, 224, 224]` tensor layout with ImageNet zero-copy normalization.

## Prerequisites
1. **CMake** 3.16+
2. **OpenCV** 4.x (`brew install opencv` on macOS or `apt-get install libopencv-dev` on Linux)
3. **ONNX Runtime** C++ Library (`brew install onnxruntime` or download from [Microsoft ONNX Runtime Releases](https://github.com/microsoft/onnxruntime/releases))

## Build Instructions

```bash
cd cpp_inference
mkdir -p build && cd build

# Configure CMake (adjust ONNXRUNTIME_ROOT_DIR if installed in a custom prefix)
cmake -DONNXRUNTIME_ROOT_DIR=/usr/local ..

# Compile binary
make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
```

## Running Inference

```bash
# Export the model from Python first:
python3 models/export_onnx.py

# Execute C++ inference:
./deepfake_engine ../../exported_models/efficientnet_b0_deepfake.onnx ../../data/sample_images/fake/fake_face_gan_000.ppm
```

### Sample Output:
```text
[INFO] Loading image: ../../data/sample_images/fake/fake_face_gan_000.ppm
[INFO] Initializing ONNX session: ../../exported_models/efficientnet_b0_deepfake.onnx

================ FORENSICS INFERENCE RESULT ================
Image Status:             SYNTHETIC / AI-GENERATED
Confidence (AI Deepfake): 97.8%
Confidence (Authentic):   2.2%
Preprocess Latency:       1.12 ms
Inference Latency:        3.45 ms
============================================================
```
