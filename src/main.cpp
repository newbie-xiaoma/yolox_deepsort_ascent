#include "detector/yolox_detector.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>

// ... (const 变量不变, 确认 MODEL_PATH 指向正确的 .om) ...
const int MODEL_INPUT_WIDTH = 640;
const int MODEL_INPUT_HEIGHT = 640;
const std::string TEST_IMAGE_PATH = "../data/images/zebra.jpg"; // 使用斑马图
const std::string MODEL_PATH = "../models/yolox_s.om"; // 确认是单输出模型
const std::string OUTPUT_IMAGE_PATH = "../detection_result.jpg";

// [修改] draw_detections (可选：只显示类别)
void draw_detections(cv::Mat& image,
                     const std::vector<Detection>& detections,
                     const std::vector<std::string>& class_names) {
    for (const auto& det : detections) {
        cv::Scalar color(rand() % 256, rand() % 256, rand() % 256);
        cv::rectangle(image, det.box, color, 2);

        std::string label = "Unknown";
        if (det.class_id >= 0 && det.class_id < class_names.size()) {
            label = class_names[det.class_id];
        }
        // label += ": " + cv::format("%.2f", det.score); // 暂时移除分数显示

        int baseline;
        cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::rectangle(image, cv::Point(det.box.x, det.box.y - label_size.height - baseline),
                      cv::Point(det.box.x + label_size.width, det.box.y), color, cv::FILLED);
        cv::putText(image, label, cv::Point(det.box.x, det.box.y - baseline),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }
}


int main() {
    std::cout << "--- Testing YOLOX (Mimicking Provided Code) ---" << std::endl; // 修改标题

    YoloxDetector detector(MODEL_INPUT_WIDTH, MODEL_INPUT_HEIGHT);

    std::cout << "Loading model: " << MODEL_PATH << std::endl;
    if (!detector.init(MODEL_PATH)) { /* ... error handling ... */ return -1; }

    cv::Mat original_image = cv::imread(TEST_IMAGE_PATH);
    if (original_image.empty()) { /* ... error handling ... */ return -1; }
    cv::Size original_size = original_image.size();

    try {
        // 1. 预处理 (只做 Letterbox)
        PreprocessResult prep_result = detector.preprocess(original_image);

        // 2. 推理 (传递 CV_8UC3 HWC)
        ModelOutput raw_output;
        std::cout << "Running inference..." << std::endl;
        if (!detector.inference(prep_result, raw_output)) { /* ... error handling ... */ return -1; }

        // 3. 后处理 (无 Sigmoid, 模仿 object_detector.cpp)
        std::cout << "Running postprocessing (NO SIGMOID)..." << std::endl;
        std::vector<Detection> detections = detector.postprocess(raw_output, prep_result, original_size);

        std::cout << "--- Pipeline Test Finished ---" << std::endl;
        std::cout << "Total final detections found: " << detections.size() << std::endl;

        // 4. 绘制和保存
        draw_detections(original_image, detections, detector.get_class_names());
        if (cv::imwrite(OUTPUT_IMAGE_PATH, original_image)) {
            std::cout << "Successfully saved detection result to: " << OUTPUT_IMAGE_PATH << std::endl;
        } else {
             std::cerr << "Error: Failed to save result image." << std::endl;
        }

    } catch (const std::exception& e) { /* ... error handling ... */ return -1; }

    return 0;
}