#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <memory>
#include <string>
#include "utils/ascend_runner.h" // 假设 AscendRunner 已改回单 I/O

// PreprocessResult (不变)
struct PreprocessResult {
    cv::Mat processed_image; // 输出 CV_8UC3 RGB HWC
    float scale;
    int x_offset;
    int y_offset;
};

// Detection (不变)
struct Detection {
    cv::Rect box;
    float score; // 存储 logit 乘积 或 sigmoid 后的概率? (object_detector.cpp 存的是 logit 乘积)
    int class_id;
};

// ModelOutput (回到单 vector)
using ModelOutput = std::vector<float>;

class YoloxDetector {
public:
    YoloxDetector(int model_width, int model_height);
    ~YoloxDetector() = default;

    bool init(const std::string& model_path);

    /**
     * @brief [修改] 预处理只执行 Letterbox (模仿 image_preprocess.cpp)
     * @param bgr_image 原始 BGR 图像
     * @return 包含 CV_8UC3 RGB HWC 图像和元数据的 PreprocessResult
     */
    PreprocessResult preprocess(const cv::Mat& bgr_image);

    /**
     * @brief [修改] 推理直接传递预处理结果 (假设 Runner 能处理)
     * @param input 预处理结果 (包含 CV_8UC3 RGB HWC 图像)
     * @param raw_output 用于接收模型原始输出的 vector (logits)
     * @return true 如果推理成功
     */
    bool inference(const PreprocessResult& input, ModelOutput& raw_output);

    /**
     * @brief [修改] 后处理模仿 object_detector.cpp (无 sigmoid)
     * @param raw_output 推理得到的原始输出 vector (logits)
     * @param prep_result 预处理结果 (获取 scale, offset)
     * @param original_image_size 原始图像尺寸
     * @return 检测结果的 vector
     */
    std::vector<Detection> postprocess(
        const ModelOutput& raw_output,
        const PreprocessResult& prep_result,
        const cv::Size& original_image_size);

    const std::vector<std::string>& get_class_names() const { return g_classes; }

private:
    // [移除] convert_to_nchw 不再需要
    // void convert_to_nchw(const PreprocessResult& input);

    // [移除] sigmoid 辅助函数 (如果严格模仿 object_detector.cpp)
    // inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

    int model_width_;
    int model_height_;
    int num_classes_ = 80;

    // [移除] nchw_buffer_ 不再需要
    // std::vector<float> nchw_buffer_;

    std::unique_ptr<AscendRunner> runner_; // AscendRunner 需要能处理 CV_8UC3 HWC

    std::vector<std::string> g_classes; // 来自 res_sender.cpp
};