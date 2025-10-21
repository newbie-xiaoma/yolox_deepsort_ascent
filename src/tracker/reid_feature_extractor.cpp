#include "tracker/reid_feature_extractor.h"
#include <vector>
#include <iostream>

ReidFeatureExtractor::ReidFeatureExtractor(int model_width, int model_height, int feature_dim)
    : model_width_(model_width), model_height_(model_height), feature_dim_(feature_dim) {
    std::cout << "[ReID Extractor] Initialized with model size "
              << model_width_ << "x" << model_height_
              << ", feature dim " << feature_dim_ << std::endl;
}

ReidFeatureExtractor::~ReidFeatureExtractor() {
    unload(); // 确保资源在析构时释放
}

bool ReidFeatureExtractor::init(const std::string& om_model_path, int device_id) {
    if (is_initialized_) {
        std::cerr << "[ReID ERROR] ReidFeatureExtractor already initialized." << std::endl;
        return false;
    }
    std::cout << "[ReID Extractor] Initializing Ascend resources..." << std::endl;
    device_id_ = device_id;

    // --- 1. 设置设备和上下文 (与 YoloxDetector 类似) ---
    // 注意：如果 YoloxDetector 已经初始化了 ACL (aclInit), 这里不需要重复调用 aclInit
    // 但 context 和 stream 通常是每个模型实例独立的 (除非共享)
    ACL_CHECK(aclrtSetDevice(device_id_), "aclrtSetDevice");
    ACL_CHECK(aclrtCreateContext(&context_, device_id_), "aclrtCreateContext");
    ACL_CHECK(aclrtSetCurrentContext(context_), "aclrtSetCurrentContext"); // 设置当前线程上下文
    ACL_CHECK(aclrtCreateStream(&stream_), "aclrtCreateStream");

    // --- 2. 加载模型 ---
    ACL_CHECK(aclmdlLoadFromFile(om_model_path.c_str(), &model_id_), "aclmdlLoadFromFile");
    std::cout << "[ReID Extractor] Model loaded successfully. Model ID: " << model_id_ << std::endl;

    // --- 3. 获取模型描述 ---
    model_desc_ = aclmdlCreateDesc();
    if (model_desc_ == nullptr) {
         std::cerr << "[ReID ERROR] aclmdlCreateDesc failed." << std::endl;
         unload(); // 清理已分配资源
         return false;
    }
    ACL_CHECK(aclmdlGetDesc(model_desc_, model_id_), "aclmdlGetDesc");

    // --- 4. 获取并验证输入 ---
    size_t input_num = aclmdlGetNumInputs(model_desc_);
    if (input_num != 1) {
        std::cerr << "[ReID ERROR] Expected 1 model input, but got " << input_num << std::endl;
        unload();
        return false;
    }
    input_buffer_size_ = aclmdlGetInputSizeByIndex(model_desc_, 0);
    size_t expected_input_size = 1 * 3 * model_height_ * model_width_ * sizeof(float); // NCHW Float32
    if (input_buffer_size_ != expected_input_size) {
        std::cerr << "[ReID WARNING] Model input size (" << input_buffer_size_
                  << ") does not match expected NCHW float32 size (" << expected_input_size
                  << "). ATC alignment might be different." << std::endl;
        // 不一定是致命错误，继续执行
    }
     std::cout << "[ReID Extractor] Input buffer size: " << input_buffer_size_ << " bytes." << std::endl;

    // --- 5. 获取并验证输出 ---
    size_t output_num = aclmdlGetNumOutputs(model_desc_);
     if (output_num != 1) {
        std::cerr << "[ReID ERROR] Expected 1 model output, but got " << output_num << std::endl;
        unload();
        return false;
    }
    output_buffer_size_ = aclmdlGetOutputSizeByIndex(model_desc_, 0);
    size_t expected_output_size = 1 * feature_dim_ * sizeof(float); // [1, 512] Float32
     if (output_buffer_size_ != expected_output_size) {
         std::cerr << "[ReID WARNING] Model output size (" << output_buffer_size_
                  << ") does not match expected size (" << expected_output_size
                  << "). Feature dimension might be incorrect." << std::endl;
        // 可能是致命错误，但继续尝试
    }
    std::cout << "[ReID Extractor] Output buffer size: " << output_buffer_size_ << " bytes." << std::endl;


    // --- 6. 分配内存 ---
    ACL_CHECK(aclrtMalloc(&input_buffer_, input_buffer_size_, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc input");
    ACL_CHECK(aclrtMalloc(&output_buffer_, output_buffer_size_, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc output device");
    ACL_CHECK(aclrtMallocHost(&output_host_buffer_, output_buffer_size_), "aclrtMallocHost output host");
    if (output_host_buffer_ == nullptr) {
        std::cerr << "[ReID ERROR] Failed to allocate output host buffer." << std::endl;
        unload();
        return false;
    }

    // --- 7. 创建空 Dataset ---
    input_dataset_ = aclmdlCreateDataset();
    output_dataset_ = aclmdlCreateDataset();
     if (!input_dataset_ || !output_dataset_) {
        std::cerr << "[ReID ERROR] Failed to create datasets." << std::endl;
        unload();
        return false;
    }
    // *** 新增: 永久添加 Buffer 到 Dataset (像 YOLOX 一样) ***
    aclError ret; // 确保 ret 已定义
    auto input_data_buf = aclCreateDataBuffer(input_buffer_, input_buffer_size_);
    ret = aclmdlAddDatasetBuffer(input_dataset_, input_data_buf);
    if (ret != ACL_SUCCESS || input_data_buf == nullptr) {
        std::cerr << "[ReID ERROR] aclmdlAddDatasetBuffer input failed! ret=" << ret << std::endl;
        if(input_data_buf) aclDestroyDataBuffer(input_data_buf);
        unload();
        return false;
    }

    auto output_data_buf = aclCreateDataBuffer(output_buffer_, output_buffer_size_);
    ret = aclmdlAddDatasetBuffer(output_dataset_, output_data_buf);
    if (ret != ACL_SUCCESS || output_data_buf == nullptr) {
        std::cerr << "[ReID ERROR] aclmdlAddDatasetBuffer output failed! ret=" << ret << std::endl;
        if(output_data_buf) aclDestroyDataBuffer(output_data_buf);
        unload();
        return false;
    }
    // ******************************************************

    is_initialized_ = true;
    std::cout << "[ReID Extractor] Ascend resources initialized successfully." << std::endl;
    return true;
}

void ReidFeatureExtractor::unload() {
     if (!is_initialized_) {
        return;
    }
    std::cout << "[ReID Extractor] Unloading Ascend resources..." << std::endl;

    // --- 释放内存 ---
    if (input_buffer_) aclrtFree(input_buffer_);
    if (output_buffer_) aclrtFree(output_buffer_);
    if (output_host_buffer_) aclrtFreeHost(output_host_buffer_);
    input_buffer_ = nullptr;
    output_buffer_ = nullptr;
    output_host_buffer_ = nullptr;

    // --- 销毁 Dataset 和 Buffer (如果已添加) ---
    // (注意: 我们的兼容模式下，buffer 在每次推理时添加和销毁)
    if (input_dataset_) {
        size_t num_buffers = aclmdlGetDatasetNumBuffers(input_dataset_);
        for (size_t i = 0; i < num_buffers; ++i) {
            // 从后往前获取并销毁
            aclDestroyDataBuffer(aclmdlGetDatasetBuffer(input_dataset_, num_buffers - 1 - i));
        }
        aclmdlDestroyDataset(input_dataset_);
        input_dataset_ = nullptr;
    }
    if (output_dataset_) {
         size_t num_buffers = aclmdlGetDatasetNumBuffers(output_dataset_);
        for (size_t i = 0; i < num_buffers; ++i) {
            // 从后往前获取并销毁
            aclDestroyDataBuffer(aclmdlGetDatasetBuffer(output_dataset_, num_buffers - 1 - i));
        }
        aclmdlDestroyDataset(output_dataset_);
        output_dataset_ = nullptr;
    }

    // --- 卸载模型 ---
    if (model_id_ != 0) aclmdlUnload(model_id_);
    if (model_desc_) aclmdlDestroyDesc(model_desc_);
    model_id_ = 0;
    model_desc_ = nullptr;

    // --- 释放 Context 和 Stream ---
    if (stream_) aclrtDestroyStream(stream_);
    if (context_) aclrtDestroyContext(context_);
    stream_ = nullptr;
    context_ = nullptr;

    // --- 重置设备 ---
    // 注意: aclrtResetDevice 和 aclFinalize 应该由 main 管理
    // aclrtResetDevice(device_id_);

    is_initialized_ = false;
     std::cout << "[ReID Extractor] Ascend resources unloaded." << std::endl;
}

bool ReidFeatureExtractor::preprocess_single_patch(const cv::Mat& patch, float* nchw_buffer) {
    if (patch.empty()) {
        std::cerr << "[ReID PREPROC] Input patch is empty." << std::endl;
        return false;
    }

    // 1. Resize
    cv::Mat resized_patch;
    cv::resize(patch, resized_patch, cv::Size(model_width_, model_height_)); // W x H

    // 2. BGR -> RGB
    cv::Mat rgb_patch;
    cv::cvtColor(resized_patch, rgb_patch, cv::COLOR_BGR2RGB);

    // 3. To Float32, Normalize [0,1], Standardize
    cv::Mat normalized_patch;
    rgb_patch.convertTo(normalized_patch, CV_32FC3, 1.0 / 255.0);
    cv::subtract(normalized_patch, mean_, normalized_patch); // mean_ is RGB
    cv::divide(normalized_patch, std_dev_, normalized_patch); // std_dev_ is RGB

    // 4. HWC -> NCHW
    int height = normalized_patch.rows; // 256
    int width = normalized_patch.cols;  // 128
    int channels = normalized_patch.channels(); // 3
    int channel_plane_size = height * width;

    for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
            for (int c = 0; c < channels; ++c) {
                const float* hwc_pixel = normalized_patch.ptr<float>(h, w);
                nchw_buffer[c * channel_plane_size + h * width + w] = hwc_pixel[c];
            }
        }
    }
    return true;
}


bool ReidFeatureExtractor::extract_features(const cv::Mat& frame, const std::vector<Detection>& detections, std::vector<FEATURE>& features) {
    if (!is_initialized_) {
        std::cerr << "[ReID ERROR] Extractor is not initialized." << std::endl;
        return false;
    }
    if (frame.empty()) {
         std::cerr << "[ReID ERROR] Input frame is empty." << std::endl;
        return false;
    }

    features.clear();
    features.reserve(detections.size());

    // 预分配 NCHW host buffer (只需要一个，循环使用)
    float* nchw_patch_data = new (std::nothrow) float[1 * 3 * model_height_ * model_width_];
    if (nchw_patch_data == nullptr) {
        std::cerr << "[ReID ERROR] Failed to allocate NCHW host buffer." << std::endl;
        return false;
    }

    aclError ret; // 用于检查返回值
    aclError ret_ctx; // 用于检查 context 设置

    for (const auto& det : detections) {

        // *** 修正点: 在循环内部，每次推理前设置 Context ***
        ret_ctx = aclrtSetCurrentContext(context_);
        if (ret_ctx != ACL_SUCCESS) {
            std::cerr << "[ReID ERROR] Failed to set current context in extract_features loop! ret=" << ret_ctx << std::endl;
            features.emplace_back(FEATURE::Zero()); // 添加占位符
            continue; // 尝试处理下一个框
        }

        // --- 1. Crop Patch (采用 featuretensor.cpp 的调整逻辑) ---
        cv::Rect rect; // 先声明
        rect.x = static_cast<int>(det.x1);
        rect.y = static_cast<int>(det.y1);
        rect.width = static_cast<int>(det.x2 - det.x1);
        rect.height = static_cast<int>(det.y2 - det.y1);

        // 调整宽高比为 1:2 并居中 (或保持 featuretensor.cpp 的逻辑)
        // (添加了对 rect.height 和 target_aspect_ratio 为零的检查)
        float target_aspect_ratio = (model_height_ > 0) ? (static_cast<float>(model_width_) / model_height_) : 0.0f; // 应为 0.5
        if (rect.height > 0 && target_aspect_ratio > 1e-6) { // 防止除零
            float current_aspect_ratio = static_cast<float>(rect.width) / rect.height;
            if (current_aspect_ratio > target_aspect_ratio) { // 当前框太宽
                 int new_width = static_cast<int>(rect.height * target_aspect_ratio);
                 rect.x += (rect.width - new_width) / 2;
                 rect.width = new_width;
            } else if (current_aspect_ratio < target_aspect_ratio) { // 当前框太窄
                 int new_height = static_cast<int>(rect.width / target_aspect_ratio);
                 rect.y += (rect.height - new_height) / 2;
                 rect.height = new_height;
            }
        }


        // 裁剪边界
        rect.x = std::max(0, rect.x);
        rect.y = std::max(0, rect.y);
        rect.width = (rect.x + rect.width <= frame.cols) ? rect.width : (frame.cols - rect.x);
        rect.height = (rect.y + rect.height <= frame.rows) ? rect.height : (frame.rows - rect.y);

        if (rect.width <= 0 || rect.height <= 0) {
            std::cerr << "[ReID WARNING] Invalid rect after adjustment/clipping. Skipping." << std::endl;
            features.emplace_back(FEATURE::Zero());
            continue;
        }

        cv::Mat patch = frame(rect).clone();
        if (patch.empty()) {
            std::cerr << "[ReID WARNING] Cropped patch is empty. Skipping." << std::endl;
            features.emplace_back(FEATURE::Zero());
            continue;
        }

        // --- 2. Preprocess Patch ---
        if (!preprocess_single_patch(patch, nchw_patch_data)) {
             std::cerr << "[ReID WARNING] Preprocessing failed for a patch. Skipping." << std::endl;
             features.emplace_back(FEATURE::Zero());
             continue;
        }

        // --- 3. Inference ---
        // H2D Copy (Context 已设置)
        ret = aclrtMemcpy(input_buffer_, input_buffer_size_,
                          nchw_patch_data, input_buffer_size_, // 大小应该匹配
                          ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != ACL_SUCCESS) {
            std::cerr << "[ReID ERROR] aclrtMemcpy H2D failed! ret=" << ret << std::endl;
            features.emplace_back(FEATURE::Zero());
            continue;
        }

        // 执行模型 (Context 已设置)
        ret = aclmdlExecute(model_id_, input_dataset_, output_dataset_);
        if (ret != ACL_SUCCESS) {
            std::cerr << "[ReID ERROR] aclmdlExecute failed! ret=" << ret << std::endl;
            features.emplace_back(FEATURE::Zero());
            continue;
        }

        // D2H Copy (Context 已设置)
        ret = aclrtMemcpy(output_host_buffer_, output_buffer_size_,
                          output_buffer_, output_buffer_size_,
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            std::cerr << "[ReID ERROR] aclrtMemcpy D2H failed! ret=" << ret << std::endl;
            features.emplace_back(FEATURE::Zero());
            continue;
        }

        // --- 4. Store Feature ---
        FEATURE feature_vec;
        // 从 output_host_buffer_ (void*) 复制数据到 Eigen Matrix
        Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>> map_buffer(
            static_cast<float*>(output_host_buffer_), 1, feature_dim_);
        feature_vec = map_buffer; // Eigen 会处理数据的复制
        features.push_back(feature_vec);

    } // end for loop over detections

    // 释放临时的 NCHW host buffer
    delete[] nchw_patch_data;
    nchw_patch_data = nullptr; // 避免悬挂指针

    // 检查提取到的特征数量是否与输入检测框数量一致
    if (features.size() != detections.size()) {
         std::cerr << "[ReID WARNING] Number of extracted features (" << features.size()
                   << ") does not match number of input detections (" << detections.size()
                   << "). Some detections might have failed processing." << std::endl;
    }

    return true; // 即使部分失败，也认为函数本身执行成功
}