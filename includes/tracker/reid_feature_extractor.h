#pragma once

#include <vector>
#include <string>
#include <memory> // for unique_ptr
#include <opencv2/opencv.hpp>
#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include "../common/package.h"       // 包含 FEATURE 等定义
#include "../detector/yolox_detector.h" // *** 添加这一行以包含 Detection 定义 ***

// 日志和错误检查宏 (可以放在公共头文件或 utils 中)
#ifndef ACL_CHECK
#define ACL_CHECK(op, error_msg) \
    do { \
        aclError ret = (op); \
        if (ret != ACL_SUCCESS) { \
            std::cerr << "[ReID ERROR] " << error_msg << " failed! ret=" << ret << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            /* 在 init 中可以返回 false, 在 extract_features 中可能需要更复杂的错误处理 */ \
            /* return false; // 根据上下文决定是否返回 */ \
        } \
    } while (0)
#endif


/**
 * @brief 使用 Ascend NPU 提取 ReID 特征的类.
 */
class ReidFeatureExtractor {
public:
    /**
     * @brief 构造函数.
     * @param model_width ReID 模型输入宽度 (例如 128).
     * @param model_height ReID 模型输入高度 (例如 256).
     * @param feature_dim ReID 模型输出特征维度 (例如 512).
     */
    ReidFeatureExtractor(int model_width = 128, int model_height = 256, int feature_dim = 512);
    ~ReidFeatureExtractor();

    // 禁用拷贝构造和赋值
    ReidFeatureExtractor(const ReidFeatureExtractor&) = delete;
    ReidFeatureExtractor& operator=(const ReidFeatureExtractor&) = delete;

    /**
     * @brief 初始化 Ascend 环境和加载 ReID 模型.
     * @param om_model_path .om 模型文件路径.
     * @param device_id Ascend 设备 ID.
     * @return true 如果初始化成功, 否则 false.
     */
    bool init(const std::string& om_model_path, int device_id = 0);

    int get_feature_dim() const { return feature_dim_; }
    /**
     * @brief 从一帧图像中的多个检测框裁剪、预处理并提取 ReID 特征.
     * @param frame 原始视频帧 (BGR, CV_8UC3).
     * @param detections YOLOX 检测器输出的边界框列表 (Detection 结构体).
     * @param[out] features 提取出的特征向量列表 (每个向量是 1x512). 如果某个检测框无法提取特征，对应的特征向量可能为空或全零。
     * @return true 如果处理成功 (即使部分框失败), 否则 false (发生严重错误).
     */
    bool extract_features(const cv::Mat& frame, const std::vector<Detection>& detections, std::vector<FEATURE>& features);

    /**
     * @brief 释放 Ascend 资源.
     */
    void unload();

private:
    /**
     * @brief 对单个裁剪出的图像块进行预处理 (resize, to_float, normalize, standardize, HWC->NCHW).
     * @param patch 从原图裁剪出的图像块 (BGR, CV_8UC3).
     * @param nchw_buffer 输出的 NCHW float32 数据指针 (需要预先分配好内存).
     * @return true 如果预处理成功, 否则 false.
     */
    bool preprocess_single_patch(const cv::Mat& patch, float* nchw_buffer);

    // --- Ascend 相关成员 ---
    int device_id_ = 0;
    aclrtContext context_ = nullptr;
    aclrtStream stream_ = nullptr;
    uint32_t model_id_ = 0;
    aclmdlDesc* model_desc_ = nullptr;
    void* input_buffer_ = nullptr;  // Device buffer for input
    size_t input_buffer_size_ = 0;
    void* output_buffer_ = nullptr; // Device buffer for output
    void* output_host_buffer_ = nullptr; // Host buffer for output result
    size_t output_buffer_size_ = 0;
    aclmdlDataset* input_dataset_ = nullptr;
    aclmdlDataset* output_dataset_ = nullptr;
    bool is_initialized_ = false;

    // --- 模型属性 ---
    int model_width_;
    int model_height_;
    int feature_dim_;

    // --- 预处理参数 (ImageNet 均值和标准差) ---
    // OpenCV Scalar 是 BGR 顺序, 但我们转 RGB 后处理, 所以这里按 RGB 存
    const cv::Scalar mean_ = cv::Scalar(0.485, 0.456, 0.406);
    const cv::Scalar std_dev_ = cv::Scalar(0.229, 0.224, 0.225);
};