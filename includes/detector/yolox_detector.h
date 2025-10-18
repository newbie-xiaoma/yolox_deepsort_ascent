#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <memory>
#include <map>
#include "utils/ascend_runner.h" // 现在直接包含

// ... PreprocessResult 结构体不变 ...
struct PreprocessResult {
    cv::Mat processed_image; 
    float scale;
    int x_offset;
    int y_offset;
};

// [新增] 定义一个类型来存储多个 float 向量输出
using ModelOutput = std::map<size_t, std::vector<float>>;

class YoloxDetector {
public:
    YoloxDetector(int model_width, int model_height);
    ~YoloxDetector(); 

    bool init(const std::string& model_path);
    PreprocessResult preprocess(const cv::Mat& bgr_image);

    /**
     * @brief 执行推理
     * @param input 预处理后的图像数据
     * @param raw_outputs 用于接收模型原始输出的 map
     * @return true 如果推理成功
     */
    bool inference(const PreprocessResult& input, ModelOutput& raw_outputs);

private:
    /**
     * @brief HWC -> NCHW 转换
     */
    void convert_to_nchw(const PreprocessResult& input);

    /**
     * @brief 释放 Ascend 缓冲区
     */
    void destroy_io_buffers();

    int model_width_;
    int model_height_;
    
    // NCHW 格式的 FP32 缓冲区
    std::vector<float> nchw_buffer_; 
    
    // 昇腾 Runner
    std::unique_ptr<AscendRunner> runner_;

    // Ascend 缓冲区
    std::map<size_t, AscendBuffer> input_buffers_;
    std::map<size_t, AscendBuffer> output_buffers_;
};