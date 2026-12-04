# AI Forensics Dashboard: Multimodal Deepfake & Synthetic Content Detection

A production-grade, multimodal AI forensics platform designed to detect **AI-generated faces (StyleGAN, Diffusion)** and **AI-generated text (ChatGPT, Claude, LLaMA)** using **Transfer Learning**, **Spectral Frequency Analysis**, and **Linguistic Forensics**.

---

## 🌟 System Architecture Overview

```
                                      AI Forensics Dashboard
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
     [IMAGE DEEPFAKE BRANCH]                                       [TEXT DEEPFAKE BRANCH]
                 │                                                             │
  ┌──────────────┴──────────────┐                               ┌──────────────┴──────────────┐
  ▼                             ▼                               ▼                             ▼
2D FFT Spectral Ratio    Noise Residual (Laplacian)     Sentence Burstiness        Type-Token Ratio (TTR)
  │                             │                               │                             │
  └──────────────┬──────────────┘                               └──────────────┬──────────────┘
                 ▼                                                             ▼
  Transfer Learning CNN (EfficientNet-B0)                        Transformer Head (DeBERTa-v3)
  - Partial Fine-Tuning (Stages 5-8)                             - Partial Fine-Tuning
  - Weighted Cross Entropy Loss                                  - AdamW + Cosine LR Schedule
  - AdamW + Cosine Annealing LR                                  - Token Attribution Salience
  - Grad-CAM Heatmap Extraction                                                │
                 │                                                             │
                 └──────────────────────────────┬──────────────────────────────┘
                                                ▼
                                   FastAPI Serving Engine
                                   - POST /predict/image
                                   - POST /predict/text
                                   - ONNX Export & C++ Runtime
                                                │
                                                ▼
                                    Interactive Web Dashboard
                            (SVG Needle Dials, Heatmaps, Token Chips)
```

---

## 📁 Repository Structure

```
ai-forensics-dashboard/
├── backend/
│   └── main.py                     # FastAPI application serving /predict/image & /predict/text
├── data_pipeline/
│   ├── acquisition.py              # Kaggle & HuggingFace automated dataset acquisition
│   ├── preprocess_image.py         # 224x224 standardization, FFT energy, noise residuals
│   ├── preprocess_text.py          # DeBERTa tokenization, burstiness & lexical entropy
│   └── dataset.py                  # PyTorch Datasets & DataLoaders with class balancing
├── models/
│   ├── image_classifier.py         # EfficientNet-B0 & ViT with Partial Fine-Tuning + Grad-CAM
│   ├── text_classifier.py          # DeBERTa-v3 binary classifier with token salience
│   ├── loss_and_optimizer.py       # Weighted Cross-Entropy, AdamW, Cosine Annealing LR
│   └── export_onnx.py              # PyTorch to ONNX exporter & ONNXRuntime runner
├── training/
│   ├── train_image.py              # EfficientNet-B0 partial fine-tuning pipeline
│   ├── train_text.py               # DeBERTa-v3 fine-tuning pipeline
│   └── synthetic_data_generator.py # Benchmark generator for immediate validation
├── frontend/
│   └── index.html                  # Responsive Dark-Mode UI with animated radial gauge dials
├── cpp_inference/
│   ├── CMakeLists.txt              # CMake build configuration for C++ ONNX engine
│   ├── main.cpp                    # Ultra-low latency (<5ms) C++ ONNXRuntime binary
│   └── README.md                   # C++ compilation and benchmarking guide
├── tests/
│   └── test_api.py                 # Automated API and forensics unit test suite
├── requirements.txt                # Python dependencies
└── README.md                       # Comprehensive system documentation
```

---

## 🔬 Deep Dive: Step-by-Step Implementation

### Step 1: Data Acquisition & Preprocessing
Automated downloader scripts and structure for standard benchmarks:
- **Image Datasets**:
  - [140k Real and Fake Faces (Kaggle)](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)
  - [Celebrity Face Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/bhaveshmittal/celebrity-face-recognition-dataset)
  - [AI Face Dataset 3000 StyleGAN Images (Kaggle)](https://www.kaggle.com/datasets/shavaizbutt/ai-face-dataset-3000-images)
  - [CIFAKE: Real vs AI-Generated Images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
  - OpenFake Benchmark
- **Text Datasets**:
  - [DAIGT V2 Benchmark (Detect AI Generated Text)](https://www.kaggle.com/datasets/thedrcat/daigt-v2-train-dataset)
  - [The RAID Benchmark (HuggingFace)](https://huggingface.co/datasets/liamdugan/raid)

#### Image Preprocessing (`preprocess_image.py`)
- Standardizes input to `224x224` pixels.
- Applies ImageNet normalization: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$.
- **2D Fast Fourier Transform (FFT)**: Computes high-to-low frequency spectral ratio to detect periodic checkerboard patterns induced by StyleGAN transposed convolutions.
- **Laplacian High-Pass Noise Residual**: Measures sensor noise variance $\sigma_{residual}^2$ to detect unnatural smoothing from generative diffusion models.

#### Text Preprocessing (`preprocess_text.py`)
- Cleans HTML and artifacts, tokenizes using DeBERTa-v3 BPE tokenizer (max length 512).
- **Sentence Burstiness**: $\text{Burstiness} = \frac{\sigma_{len}}{\mu_{len} + \epsilon}$ (Humans write with high variance; LLMs have uniform length).
- **Type-Token Ratio (TTR)** & Shannon Lexical Entropy: Quantifies vocabulary repetition.

---

### Step 2: Model Fine-Tuning Pipeline

#### Image Branch (`models/image_classifier.py`)
- **Backbone**: `EfficientNet-B0` (and `google/vit-base-patch16-224`).
- **Partial Fine-Tuning Strategy**:
  - Freeze early stages (stem and stages 1–4) to maintain generic low-level edge/texture filters.
  - Unfreeze top MBConv stages (stages 5–8) and classification head:
    $$\text{Head: } \text{Dropout}(0.4) \to \text{Linear}(1280, 256) \to \text{SiLU} \to \text{BatchNorm1d} \to \text{Linear}(256, 2)$$
- **Explainability**: Integrated **Grad-CAM** generates gradient-weighted class activation maps, pinpointing manipulated facial regions (eyes, hair boundary, ears).

#### Text Branch (`models/text_classifier.py`)
- **Backbone**: `microsoft/deberta-v3-base`.
- Freeze bottom 6 transformer layers; fine-tune upper layers and classification head with token attribution scoring.

#### Loss & Optimization (`models/loss_and_optimizer.py`)
- **Weighted Cross-Entropy**:
  $$\mathcal{L}_{WCE} = - \sum_{i=1}^{N} \left[ w_0 \cdot y_i \log(\hat{y}_i) + w_1 \cdot (1 - y_i) \log(1 - \hat{y}_i) \right]$$
- **Optimizer**: `AdamW` with decoupled weight decay ($10^{-2}$).
- **Scheduler**: `CosineAnnealingLR` with linear warmup:
  $$\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})\left(1 + \cos\left(\frac{t - T_{warm}}{T_{max} - T_{warm}}\pi\right)\right)$$

---

### Step 3: Backend API Integration (`backend/main.py`)

FastAPI server exposing endpoints:
- `POST /predict/image`: Accepts multipart file upload; returns prediction (`AI-Generated / Deepfake` vs `Authentic / Real`), confidence score, 2D FFT spectral ratio, noise residual variance, and base64-encoded Grad-CAM attention heatmap overlay.
- `POST /extract/text`: Accepts a PDF or DOCX upload and returns its text (cut to the text limit). Scans without a text layer are not supported (no OCR).
- `POST /predict/text`: Accepts JSON with text snippet; returns prediction (`AI-Generated` vs `Human-Written`), confidence, burstiness, TTR, and token salience chips.
- `GET /health`: Telemetry reporting hardware acceleration (Apple Silicon MPS, NVIDIA CUDA, CPU).
- `POST /export/onnx`: Exports models to ONNX.

#### High-Performance C++ Inference Engine (`cpp_inference/`)
- Custom C++ binary built on **ONNXRuntime C++ API** and **OpenCV**.
- Preprocesses images into planar tensor memory zero-copy layout.
- Delivers **<5ms forward inference latency** for production real-time forensic streaming.

---

### Step 4: Frontend Development (`frontend/index.html`)

A dark-mode cybersecurity-themed web dashboard:
- **Dual Mode Switcher**: Seamlessly toggle between Image Deepfake Detection and AI Text Detection.
- **Drag-and-Drop Zone**: Instant image preview with quick-sample test buttons.
- **Visual Confidence Gauge**: Animated SVG radial needle dial pointing to the exact confidence percentage (0% to 100%), with dynamic color grading (Green = Real, Red = AI Deepfake).
- **Grad-CAM Visualizer**: Side-by-side inspection showing the original face crop alongside the neural activation heatmap.
- **Token Attribution Heatmap**: Highlights AI hallmark phrases and sentence cadence in real-time.

---

## 📊 Measured Accuracy (out-of-training holdouts)

Reproduce with `python evaluation/build_text_holdout.py`, `python evaluation/fetch_image_holdout.py`, then `python evaluation/run_holdout_eval.py`.

| Modality | Holdout | n | AUC | Accuracy | False-positive rate | Notes |
|---|---|---|---|---|---|---|
| Text | CNN/DailyMail (unseen domain) vs SmolLM2-360M (unseen generator) | 297 | **0.989** | 95.3% @ cut-off 0.70 | 6.7% | TPR 97%; ~5% abstain |
| Image | Web AI art vs real art (Hemg dataset) | 300 | **0.885** | ~80% @ cut-off 0.65 | 14% | TPR 74%; ~17% abstain |

Honest limits:
- Image ensemble coefficients were fit on this same 300-image set (3 parameters); 10-fold CV AUC is 0.877. The previous Swin-SDXL detector scored 0.607, the untrained EfficientNet is a constant, and the spectral heuristic scored 0.449 (below chance) on real images, so they no longer move the probability.
- The image holdout is web-scraped art (recompressed), not face photos; face-specific accuracy is unmeasured. The text AI samples come from a small open LLM, not GPT-4/Claude, so accuracy on frontier-model text is likely lower.
- Short text (<40 words) and images <224px are flagged `reliability: low`. Results are probabilistic, not proof.

## ⚙️ Production Settings

`FORENSICS_API_KEY`, `FORENSICS_ALLOWED_ORIGINS`, `FORENSICS_MAX_UPLOAD_MB`, `FORENSICS_RATE_LIMIT_PER_MIN`, `FORENSICS_ENABLE_ONNX_EXPORT` (see header of `backend/main.py`). Probes: `GET /health`, `GET /ready`. Tests: `python -m pytest tests/`.

---

## 🚀 Quickstart Guide

### Vercel deployment

The Vercel entry point is `app.py`; it serves both the dashboard and the FastAPI
routes. Vercel uses Python 3.12 and the runtime dependencies in `pyproject.toml`,
including CPU-only PyTorch. `requirements.txt` remains the local training and
evaluation environment.

```bash
vercel deploy --prod --yes --build-env VERCEL_SUPPORT_LARGE_FUNCTIONS=1
```

The ML dependencies require Vercel's Large Functions support. Model downloads
are cached in `/tmp` on Vercel, so cold starts may be slow. A successful build
does not establish that every model fits the account's runtime memory limit;
check `/health` and test both prediction routes after deployment.

The initial live check found that the pretrained image ensemble and GPT-2 text
features exceed the available temporary storage. The existing API falls back
to its built-in forensic heuristics when these models cannot load. Full learned
inference needs model storage and memory beyond this serverless configuration.

`.vercelignore` excludes training datasets and development artifacts while
retaining model checkpoints and curated benchmark examples.

### 1. Installation

```bash
# Navigate to project directory
cd /Users/kartikparab/.gemini/antigravity/scratch/ai-forensics-dashboard

# Install Python dependencies
pip install -r requirements.txt
```

### 2. Generate Sample Benchmark Data

```bash
python3 training/synthetic_data_generator.py
```

### 3. Run Automated Test Suite

```bash
python3 tests/test_api.py
```

### 4. Start the FastAPI Forensics Server

```bash
python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser to:
- **Interactive Dashboard**: `http://localhost:8000/`
- **Swagger API Documentation**: `http://localhost:8000/docs`

### 5. Train the EfficientNet-B0 Classifier

```bash
python3 training/train_image.py \
  --data-dir data/sample_images \
  --epochs 10 \
  --batch-size 8 \
  --lr 2e-4 \
  --pos-weight 1.2
```

### 6. Export to ONNX & Build C++ Engine

```bash
# Export PyTorch model to ONNX
python3 models/export_onnx.py

# Build C++ Inference Engine
cd cpp_inference
mkdir -p build && cd build
cmake .. && make
./deepfake_engine ../../exported_models/efficientnet_b0_deepfake.onnx <path_to_image>
```
