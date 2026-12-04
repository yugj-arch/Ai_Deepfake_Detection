/**
 * High-Performance C++ Inference Engine for AI Deepfake Detection
 * Uses ONNXRuntime C++ API and OpenCV for ultra-low latency inference.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

const int TARGET_WIDTH = 224;
const int TARGET_HEIGHT = 224;
const int CHANNELS = 3;

// ImageNet Normalization Constants
const float MEAN[3] = {0.485f, 0.456f, 0.406f};
const float STD[3] = {0.229f, 0.224f, 0.225f};

std::vector<float> preprocess_image(const cv::Mat& src_img) {
    cv::Mat rgb_img;
    cv::cvtColor(src_img, rgb_img, cv::COLOR_BGR2RGB);

    cv::Mat resized_img;
    cv::resize(rgb_img, resized_img, cv::Size(TARGET_WIDTH, TARGET_HEIGHT));

    // Convert HWC to CHW planar format with ImageNet normalization
    std::vector<float> tensor_values(CHANNELS * TARGET_HEIGHT * TARGET_WIDTH);
    for (int c = 0; c < CHANNELS; ++c) {
        for (int h = 0; h < TARGET_HEIGHT; ++h) {
            for (int w = 0; w < TARGET_WIDTH; ++w) {
                float pixel = static_cast<float>(resized_img.at<cv::Vec3b>(h, w)[c]) / 255.0f;
                pixel = (pixel - MEAN[c]) / STD[c];
                tensor_values[c * TARGET_HEIGHT * TARGET_WIDTH + h * TARGET_WIDTH + w] = pixel;
            }
        }
    }
    return tensor_values;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: ./deepfake_engine <model.onnx> <image_path>" << std::endl;
        return 1;
    }

    std::string model_path = argv[1];
    std::string image_path = argv[2];

    std::cout << "[INFO] Loading image: " << image_path << std::endl;
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "[ERROR] Could not read image: " << image_path << std::endl;
        return 1;
    }

    // Initialize ONNXRuntime Environment
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "DeepfakeDetector");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(4);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    std::cout << "[INFO] Initializing ONNX session: " << model_path << std::endl;
    Ort::Session session(env, model_path.c_str(), session_options);

    // Prepare input tensor
    auto start_prep = std::chrono::high_resolution_clock::now();
    std::vector<float> input_tensor_values = preprocess_image(image);
    auto end_prep = std::chrono::high_resolution_clock::now();

    std::vector<int64_t> input_shape = {1, CHANNELS, TARGET_HEIGHT, TARGET_WIDTH};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        input_tensor_values.data(),
        input_tensor_values.size(),
        input_shape.data(),
        input_shape.size()
    );

    const char* input_names[] = {"input_images"};
    const char* output_names[] = {"logits"};

    // Measure forward inference latency
    auto start_infer = std::chrono::high_resolution_clock::now();
    auto output_tensors = session.Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1
    );
    auto end_infer = std::chrono::high_resolution_clock::now();

    float* raw_logits = output_tensors[0].GetTensorMutableData<float>();
    float logit_real = raw_logits[0];
    float logit_fake = raw_logits[1];

    // Compute Softmax probabilities
    float max_l = std::max(logit_real, logit_fake);
    float exp_real = std::exp(logit_real - max_l);
    float exp_fake = std::exp(logit_fake - max_l);
    float prob_real = exp_real / (exp_real + exp_fake);
    float prob_fake = exp_fake / (exp_real + exp_fake);

    double prep_ms = std::chrono::duration<double, std::milli>(end_prep - start_prep).count();
    double infer_ms = std::chrono::duration<double, std::milli>(end_infer - start_infer).count();

    std::cout << "\n================ FORENSICS INFERENCE RESULT ================" << std::endl;
    std::cout << "Image Status: " << (prob_fake > 0.5f ? "SYNTHETIC / AI-GENERATED" : "AUTHENTIC / REAL") << std::endl;
    std::cout << "Confidence (AI Deepfake): " << (prob_fake * 100.0f) << "%" << std::endl;
    std::cout << "Confidence (Authentic):   " << (prob_real * 100.0f) << "%" << std::endl;
    std::cout << "Preprocess Latency:       " << prep_ms << " ms" << std::endl;
    std::cout << "Inference Latency:        " << infer_ms << " ms" << std::endl;
    std::cout << "============================================================" << std::endl;

    return 0;
}
