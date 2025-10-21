#pragma once

#include <opencv2/opencv.hpp>
#include <memory>
#include <vector>
#include <string>
#include <iostream> // 用于日志

// --- 必需的AscendCL头文件 ---
#include "acl/acl.h"
#include "acl/acl_mdl.h"

// 日志和错误检查宏
#define ACL_CHECK(op, error_msg) \
    do { \
        aclError ret = (op); \
        if (ret != ACL_SUCCESS) { \
            std::cerr << error_msg << " failed! ret=" << ret << std::endl; \
            return false; \
        } \
    } while (0)

/**
 * @brief 存放预处理结果的结构体
 */
struct PreprocessData {
    cv::Mat processed_image; // 经过letterbox处理后的图像 (已转为RGB)
    float scale;             // 图像的缩放比例
    int x_offset;            // 宽度方向的padding偏移量
    int y_offset;            // 高度方向的padding偏移量
    int original_width;      // 原始图像宽度
    int original_height;     // 原始图像高度
};

/**
 * @brief 存放模型单个输出的结构体
 */
struct ModelOutput {
    void* device_buffer = nullptr; // 设备上的Buffer
    void* host_buffer = nullptr;   // 主机上的Buffer (用于接收推理结果)
    size_t size = 0;
};

/**
 * @brief 存放单个检测结果的结构体 (*** 定义在这里 ***)
 */
struct Detection {
    float x1, y1, x2, y2, score;
    int class_id;
};

/**
 * @brief YOLOX 检测器类
 */
class YoloxDetector {
public:
    /**
     * @brief 构造函数 (*** 已更新 ***)
     */
    YoloxDetector(int model_width, int model_height, float conf_thresh = 0.25f, float nms_thresh = 0.45f);
    ~YoloxDetector();

    /**
     * @brief 初始化Ascend推理引擎
     */
    bool init(const std::string& om_model_path, int device_id = 0);

    /**
     * @brief 执行检测的主函数 (*** 已更新 ***)
     * @return std::vector<Detection> 检测到的目标框
     */
    std::vector<Detection> detect(const cv::Mat& original_image);


private:
    PreprocessData preprocess(const cv::Mat& original_image);
    bool inference(const PreprocessData& preproc_data);
    
    /**
     * @brief 执行后处理 (*** 已更新 ***)
     * @return std::vector<Detection> 最终检测结果
     */
    std::vector<Detection> postprocess(const PreprocessData& preproc_data);
    
    void unload_model();


private:
    int model_width_;
    int model_height_;
    float conf_thresh_;
    float nms_thresh_;
    bool is_initialized_ = false;

    // (YOLOX-S 80类)
    const int num_classes_ = 80;
    const int num_outputs_per_anchor_ = 85; // 80(classes) + 4(box) + 1(obj)
    const std::vector<int> strides_ = {8, 16, 32}; // 3个检测头

    // --- AscendCL 核心成员 ---
    int device_id_ = 0;
    aclrtContext context_ = nullptr;
    aclrtStream stream_ = nullptr;
    
    uint32_t model_id_ = 0;
    aclmdlDesc* model_desc_ = nullptr;
    
    // --- Model IO Buffers ---
    
    // Input
    void* input_buffer_ = nullptr; // 设备Buffer
    size_t input_buffer_size_ = 0;
    aclmdlDataset* input_dataset_ = nullptr;

    // Outputs
    std::vector<ModelOutput> output_buffers_;
    aclmdlDataset* output_dataset_ = nullptr;

    float* nchw_host_buffer_ = nullptr; // 用于 HWC -> NCHW 转换的主机缓冲区
};