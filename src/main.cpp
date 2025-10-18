#include "detector/yolox_detector.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <map>

const int MODEL_INPUT_WIDTH = 640;
const int MODEL_INPUT_HEIGHT = 640;

const std::string TEST_IMAGE_PATH = "../data/images/test.jpg";
const std::string MODEL_PATH = "../models/yolox_s.om";

int main() {
    std::cout << "--- Testing YOLOX Inference (Multi-Output) ---" << std::endl;

    // 1. 初始化检测器
    YoloxDetector detector(MODEL_INPUT_WIDTH, MODEL_INPUT_HEIGHT);

    // 2. 加载 .om 模型
    std::cout << "Loading model: " << MODEL_PATH << std::endl;
    if (!detector.init(MODEL_PATH)) {
        std::cerr << "Error: Failed to initialize detector." << std::endl;
        return -1;
    }
    std::cout << "Detector initialized successfully." << std::endl;

    // 3. 加载测试图像
    cv::Mat original_image = cv::imread(TEST_IMAGE_PATH);
    if (original_image.empty()) {
        std::cerr << "Error: Failed to load image at " << TEST_IMAGE_PATH << std::endl;
        return -1;
    }

    try {
        // 4. 执行预处理
        PreprocessResult result = detector.preprocess(original_image);
        
        // 5. 执行推理
        ModelOutput raw_outputs; // map<size_t, vector<float>>
        std::cout << "Running inference..." << std::endl;
        bool success = detector.inference(result, raw_outputs);

        if (success) {
            std::cout << "--- Inference Test PASSED ---" << std::endl;
            std::cout << "Received " << raw_outputs.size() << " outputs." << std::endl;

            // 根据你的截图 (1*85*...)
            size_t expected_size_0 = 1 * 85 * 80 * 80; // 544000
            size_t expected_size_1 = 1 * 85 * 40 * 40; // 136000
            size_t expected_size_2 = 1 * 85 * 20 * 20; // 34000
            
            size_t total_size = 0;

            for (const auto& pair : raw_outputs) {
                size_t index = pair.first;
                size_t size = pair.second.size();
                total_size += size;
                std::cout << "Output[" << index << "]: float count = " << size << std::endl;

                if (index == 0) {
                    std::cout << "  (Expected " << expected_size_0 << "): " 
                              << (size == expected_size_0 ? "MATCH" : "MISMATCH") << std::endl;
                } else if (index == 1) {
                    std::cout << "  (Expected " << expected_size_1 << "): "
                              << (size == expected_size_1 ? "MATCH" : "MISMATCH") << std::endl;
                } else if (index == 2) {
                    std::cout << "  (Expected " << expected_size_2 << "): "
                              << (size == expected_size_2 ? "MATCH" : "MISMATCH") << std::endl;
                }
            }
            
            size_t expected_total = expected_size_0 + expected_size_1 + expected_size_2; // 714000
            std::cout << "Total float count: " << total_size 
                      << " (Expected: " << expected_total << ")" << std::endl;

        } else {
            std::cerr << "Error: Inference failed." << std::endl;
            std::cout << "--- Inference Test FAILED ---" << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "An error occurred: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}