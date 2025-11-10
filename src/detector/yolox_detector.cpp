#include "detector/yolox_detector.h"
#include <opencv2/imgproc.hpp>
#include <vector>
#include <cstddef> // 包含 <cstddef>
#include <algorithm> // 包含 std::max_element, std::sort, std::max, std::min
#include <cmath> // 包含 std::exp, std::fmax, std::fmin
#include <set> // 包含 std::set

// 构造函数
YoloxDetector::YoloxDetector(int model_width, int model_height, float conf_thresh, float nms_thresh)
    : model_width_(model_width),
      model_height_(model_height),
      conf_thresh_(conf_thresh),
      nms_thresh_(nms_thresh) {
    std::cout << "YoloxDetector: 初始化检测器，模型输入尺寸为 "
              << model_width_ << "x" << model_height_ << std::endl;
}

// 析构函数
YoloxDetector::~YoloxDetector() {
    this->unload_model();
    std::cout << "YoloxDetector: 析构并释放资源" << std::endl;
}


/**
 * @brief 初始化Ascend推理引擎
 */
bool YoloxDetector::init(const std::string& om_model_path, int device_id) {
    std::cout << "YoloxDetector: 开始初始化Ascend资源..." << std::endl;
    device_id_ = device_id;

    // 1. 设置设备
    ACL_CHECK(aclrtSetDevice(device_id_), "设置Device失败");
    ACL_CHECK(aclrtCreateContext(&context_, device_id_), "创建Context失败");
    ACL_CHECK(aclrtSetCurrentContext(context_), "设置Current Context失败");
    ACL_CHECK(aclrtCreateStream(&stream_), "创建Stream失败");

    // 2. 加载模型
    ACL_CHECK(aclmdlLoadFromFile(om_model_path.c_str(), &model_id_), "加载OM模型失败");

    // 3. 获取模型描述
    model_desc_ = aclmdlCreateDesc();
    ACL_CHECK(aclmdlGetDesc(model_desc_, model_id_), "获取模型描述失败");

    // 4. 获取输入信息
    size_t input_num = aclmdlGetNumInputs(model_desc_);
    if (input_num != 1) {
        std::cerr << "错误：模型输入数量不为1 (实际为 " << input_num << ")" << std::endl;
        return false;
    }
    std::cout << "模型输入数量: " << input_num << std::endl;
    input_buffer_size_ = aclmdlGetInputSizeByIndex(model_desc_, 0);
    std::cout << "模型输入Buffer大小: " << input_buffer_size_ << " 字节" << std::endl;

    // 验证模型输入大小是否匹配 NCHW float32
    // *** 修正：我们的模型输入是 float32 NCHW，但预处理是 HWC float32 [0-255] ***
    // *** 我们将在 inference() 阶段进行 HWC -> NCHW 转换 ***
    size_t expected_nchw_size = 1 * 3 * model_height_ * model_width_ * sizeof(float);
    if (input_buffer_size_ != expected_nchw_size) {
        std::cerr << "警告: 模型期望输入大小 (" << input_buffer_size_
                  << ") 与 NCHW float32 格式计算的大小 (" << expected_nchw_size
                  << ") 不匹配。如果模型不是NCHW float32输入，后续转换可能出错。" << std::endl;
    }


    // 5. 分配输入内存 (Device侧)
    ACL_CHECK(aclrtMalloc(&input_buffer_, input_buffer_size_, ACL_MEM_MALLOC_HUGE_FIRST), "分配设备输入内存失败");
    // *** 新增：一次性分配 NCHW 主机侧缓冲区 ***
    // (大小与设备侧输入缓冲区完全一致)
    size_t nchw_float_count = input_buffer_size_ / sizeof(float);
    nchw_host_buffer_ = new (std::nothrow) float[nchw_float_count];
    if (nchw_host_buffer_ == nullptr) {
        std::cerr << "错误: 分配 NCHW host 缓冲区失败!" << std::endl;
        return false;
    }
    // 6. 获取输出信息
    size_t output_num = aclmdlGetNumOutputs(model_desc_);
    std::cout << "模型输出数量: " << output_num << std::endl;
    output_buffers_.resize(output_num);

    // ==================================================================
    // *** 修正: 检查 3 (Reg, Obj, Cls) * 3 (strides) = 9 个输出 ***
    if (output_num != strides_.size() * 3) {
        std::cerr << "错误: 模型输出数量 (" << output_num << ") 与 3 * strides 数量 (" << strides_.size() * 3 << ") 不匹配" << std::endl;
        return false;
    }
    // ==================================================================

    for (size_t i = 0; i < output_num; ++i) {
        auto& out = output_buffers_[i];
        out.size = aclmdlGetOutputSizeByIndex(model_desc_, i);
        std::cout << "  输出 " << i << " Buffer大小: " << out.size << " 字节" << std::endl;

        // ==================================================================
        // *** 修正: 移除错误的输出大小验证 ***
        // (Python 脚本 确认了模型是 9-output NHWC 格式,
        //  C++ 中原有的 NCHW [1, 85, H, W] 验证是错误的，因此删除)
        // ==================================================================

        // 7. 分配输出内存 (Device侧 和 Host侧 Pinned Memory)
        ACL_CHECK(aclrtMalloc(&out.device_buffer, out.size, ACL_MEM_MALLOC_HUGE_FIRST), "分配设备输出内存失败");
        ACL_CHECK(aclrtMallocHost(&out.host_buffer, out.size), "分配主机输出内存失败");
    }

    // 8. 创建 *空* 的 Datasets
    input_dataset_ = aclmdlCreateDataset();
    output_dataset_ = aclmdlCreateDataset();
    if (!input_dataset_ || !output_dataset_) {
        std::cerr << "创建 Datasets 失败" << std::endl;
        return false;
    }

    // *** 新增步骤 9: 将Buffer永久添加到Input Dataset ***
    auto input_data_buf = aclCreateDataBuffer(input_buffer_, input_buffer_size_);
    if (aclmdlAddDatasetBuffer(input_dataset_, input_data_buf) != ACL_SUCCESS) {
        std::cerr << "初始化时添加 Input Buffer 到 Dataset 失败" << std::endl;
        aclDestroyDataBuffer(input_data_buf); // 清理已创建的buffer
        return false;
    }

    // *** 新增步骤 10: 将Buffer永久添加到Output Dataset ***
    for (auto& out_buf : output_buffers_) {
        auto output_data_buf = aclCreateDataBuffer(out_buf.device_buffer, out_buf.size);
        if (aclmdlAddDatasetBuffer(output_dataset_, output_data_buf) != ACL_SUCCESS) {
            std::cerr << "初始化时添加 Output Buffer 到 Dataset 失败" << std::endl;
            aclDestroyDataBuffer(output_data_buf); // 清理已创建的buffer
            // 注意：这里如果失败，之前循环中成功添加的 buffer 会由 unload_model 统一清理
            return false;
        }
    }

    is_initialized_ = true;
    std::cout << "YoloxDetector: Ascend资源初始化成功" << std::endl;
    return true;
}
/**
 * @brief 释放所有Ascend资源
 */
void YoloxDetector::unload_model() {
    if (!is_initialized_) {
        return;
    }

    std::cout << "YoloxDetector: 开始释放Ascend资源..." << std::endl;

    // 1. 释放输入
    if (input_buffer_ != nullptr) {
        aclrtFree(input_buffer_);
        input_buffer_ = nullptr;
    }
    // *** 新增：释放 NCHW 主机侧缓冲区 ***
    if (nchw_host_buffer_ != nullptr) {
        delete[] nchw_host_buffer_;
        nchw_host_buffer_ = nullptr;
    }

    if (input_dataset_ != nullptr) {
        size_t num_buffers = aclmdlGetDatasetNumBuffers(input_dataset_);
        for (size_t i = 0; i < num_buffers; ++i) {
            auto data_buf = aclmdlGetDatasetBuffer(input_dataset_, num_buffers - 1 - i);
            aclDestroyDataBuffer(data_buf);
        }
        aclmdlDestroyDataset(input_dataset_);
        input_dataset_ = nullptr;
    }


    // 2. 释放输出
    for (size_t i = 0; i < output_buffers_.size(); ++i) {
        if (output_buffers_[i].device_buffer != nullptr) {
            aclrtFree(output_buffers_[i].device_buffer);
        }
        if (output_buffers_[i].host_buffer != nullptr) {
            aclrtFreeHost(output_buffers_[i].host_buffer);
        }
    }
    output_buffers_.clear();

    if (output_dataset_ != nullptr) {
        size_t num_buffers = aclmdlGetDatasetNumBuffers(output_dataset_);
        for (size_t i = 0; i < num_buffers; ++i) {
            auto data_buf = aclmdlGetDatasetBuffer(output_dataset_, num_buffers - 1 - i);
            aclDestroyDataBuffer(data_buf);
        }
        aclmdlDestroyDataset(output_dataset_);
        output_dataset_ = nullptr;
    }


    // 3. 卸载模型
    if (model_id_ != 0) {
        aclmdlUnload(model_id_);
    }
    if (model_desc_ != nullptr) {
        aclmdlDestroyDesc(model_desc_);
        model_desc_ = nullptr;
    }

    // 4. 释放Context, Stream, Device
    if (stream_ != nullptr) {
        aclrtDestroyStream(stream_);
    }
    if (context_ != nullptr) {
        aclrtDestroyContext(context_);
    }

    is_initialized_ = false;
    std::cout << "YoloxDetector: Ascend资源释放完毕" << std::endl;
}


// --- 预处理函数 (*** 修正：移除归一化和标准化 ***) ---
PreprocessData YoloxDetector::preprocess(const cv::Mat& original_image) {

    if (original_image.type() != CV_8UC3) {
        std::cerr << "错误: 预处理接收到非 CV_8UC3 图像! 实际 Type: " 
                  << original_image.type() 
                  << " (通道数: " << original_image.channels() << ")" << std::endl;
        
        // 返回一个带“错误标记”的数据
        PreprocessData error_data;
        error_data.original_height = 0; // 使用 0 高度作为错误标记
        error_data.processed_image = cv::Mat(model_height_, model_width_, CV_32FC3, cv::Scalar(0,0,0));
        return error_data;
    }

    cv::Mat img;
    // Step 1 & 3: 读取图像 (BGR) 并转换为 RGB
    cv::cvtColor(original_image, img, cv::COLOR_BGR2RGB);

    int img_width = original_image.cols;
    int img_height = original_image.rows;

    PreprocessData result;
    result.original_width = img_width;
    result.original_height = img_height;

    // *** Python 脚本 中没有使用均值和标准差，注释掉 ***
    // cv::Scalar mean = cv::Scalar(0.485, 0.456, 0.406);
    // cv::Scalar std_dev = cv::Scalar(0.229, 0.224, 0.225);

    cv::Mat processed_float_img; // 用于存放最终的 float32 HWC 图像

    if (img_width == model_width_ && img_height == model_height_) {
        // --- 情况一：尺寸匹配 ---
        // Step 4: 转 Float32
        
        // ==================================================================
        // *** 修正: 只转换类型为 float32, 不归一化/标准化 ***
        // (匹配 python 中的 .astype(np.float32))
        img.convertTo(processed_float_img, CV_32FC3); 
        // ==================================================================
        
        result.scale = 1.0f;
        result.x_offset = 0;
        result.y_offset = 0;
    } else {
        // --- 情况二：尺寸不匹配，执行 Letterbox ---
        // Step 2: Letterbox
        float scale = std::min(static_cast<float>(model_width_) / img_width,
                               static_cast<float>(model_height_) / img_height);
        result.scale = scale;

        int new_w = static_cast<int>(img_width * scale);
        int new_h = static_cast<int>(img_height * scale);

        cv::Mat resized_img;
        cv::resize(img, resized_img, cv::Size(new_w, new_h)); // img 是 RGB CV_8UC3

        cv::Mat letterbox_img = cv::Mat(model_height_, model_width_, CV_8UC3, cv::Scalar(114, 114, 114)); // 注意这里还是 uint8
        result.x_offset = (model_width_ - new_w) / 2;
        result.y_offset = (model_height_ - new_h) / 2;
        resized_img.copyTo(letterbox_img(cv::Rect(result.x_offset, result.y_offset, new_w, new_h)));

        // Step 4: 转 Float32
        
        // ==================================================================
        // *** 修正: 只转换类型为 float32, 不归一化/标准化 ***
        // (匹配 python 中的 .astype(np.float32))
        letterbox_img.convertTo(processed_float_img, CV_32FC3);
        // ==================================================================
    }

    // Step 5 (部分): 格式仍为 HWC (由 cv::Mat 隐式表示)
    result.processed_image = processed_float_img; // 存储最终处理结果 (float32 HWC)

    return result;
}


/**
 * @brief 执行Ascend推理 (*** 包含 HWC -> NCHW 转换 ***)
 */
bool YoloxDetector::inference(const PreprocessData& preproc_data) {

    // --- 0. 准备 HWC -> NCHW 转换 ---
    cv::Mat hwc_image = preproc_data.processed_image; // 这是 CV_32FC3 (HWC), 已标准化


    if (!hwc_image.isContinuous()) {
        hwc_image = hwc_image.clone(); // 强制创建连续内存的副本
    }
    int height = hwc_image.rows;
    int width = hwc_image.cols;
    int channels = hwc_image.channels(); // 应该是 3

    if (channels != 3) {
        std::cerr << "错误: 预处理图像通道数不是 3!" << std::endl;
        return false;
    }

    // 计算 NCHW 数据大小 (N=1)
    size_t nchw_data_size = 1 * channels * height * width * sizeof(float);

    // 验证计算出的 NCHW 大小是否与模型期望的输入大小一致
    if (nchw_data_size != input_buffer_size_) {
        std::cerr << "错误: 计算得到的 NCHW 数据大小 (" << nchw_data_size
                  << ") 与模型期望输入大小 (" << input_buffer_size_
                  << ") 不匹配。请检查模型或预处理逻辑。" << std::endl;
        return false;
    }


    // 手动执行 HWC 到 NCHW 的转换
    int channel_plane_size = height * width;
    for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
            for (int c = 0; c < channels; ++c) {
                const float* hwc_pixel = hwc_image.ptr<float>(h, w);
                nchw_host_buffer_[c * channel_plane_size + h * width + w] = hwc_pixel[c];
            }
        }
    }

    // --- 1. H->D 内存拷贝 (拷贝转换后的 NCHW 数据) ---
    auto ret = aclrtMemcpy(input_buffer_, input_buffer_size_,
                           nchw_host_buffer_, nchw_data_size, // 使用 NCHW buffer 和大小
                           ACL_MEMCPY_HOST_TO_DEVICE);


    if (ret != ACL_SUCCESS) {
        std::cerr << "Host to Device (NCHW) 内存拷贝失败! ret=" << ret << std::endl;
        return false;
    }

    // --- 3. 执行推理 (逻辑不变) ---
    ret = aclmdlExecute(model_id_, input_dataset_, output_dataset_);
    if (ret != ACL_SUCCESS) {
        std::cerr << "模型推理失败! ret=" << ret << std::endl;
        return false;
    }

    // --- 4. D->H 内存拷贝 (逻辑不变) ---
    for (auto& out_buf : output_buffers_) {
        ret = aclrtMemcpy(out_buf.host_buffer, out_buf.size,
                          out_buf.device_buffer, out_buf.size,
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            std::cerr << "Device to Host 内存拷贝失败! ret=" << ret << std::endl;
            return false;
        }
    }

    return true;
}


// --- 后处理辅助函数 (来自 object_detector.cpp) ---
namespace { // 使用匿名命名空间限制函数作用域

    inline int clamp(float val, int min, int max) {
        return val > min ? (val < max ? val : max) : min;
    }

    // 快速排序 (来自 object_detector.cpp)
    int quick_sort_indice_inverse(std::vector<float> &input, int left, int right, std::vector<int> &indices)
    {
        float key;
        int key_index;
        int low = left;
        int high = right;
        if (left < right)
        {
            key_index = indices[left];
            key = input[left];
            while (low < high)
            {
                while (low < high && input[high] <= key) { high--; }
                input[low] = input[high];
                indices[low] = indices[high];
                while (low < high && input[low] >= key) { low++; }
                input[high] = input[low];
                indices[high] = indices[low];
            }
            input[low] = key;
            indices[low] = key_index;
            quick_sort_indice_inverse(input, left, low - 1, indices);
            quick_sort_indice_inverse(input, low + 1, right, indices);
        }
        return low;
    }

    // 计算重叠区域 (来自 object_detector.cpp)
    float CalculateOverlap(float xmin0, float ymin0, float xmax0, float ymax0, float xmin1, float ymin1, float xmax1, float ymax1)
    {
        float w = std::fmax(0.f, std::fmin(xmax0, xmax1) - std::fmax(xmin0, xmin1) + 1.0f);
        float h = std::fmax(0.f, std::fmin(ymax0, ymax1) - std::fmax(ymin0, ymin1) + 1.0f);
        float i = w * h;
        float u = (xmax0 - xmin0 + 1.0f) * (ymax0 - ymin0 + 1.0f) + (xmax1 - xmin1 + 1.0f) * (ymax1 - ymin1 + 1.0f) - i;
        return u <= 0.f ? 0.f : (i / u);
    }

    // NMS 函数 (来自 object_detector.cpp)
    int nms_filter(int validCount, std::vector<float> &outputLocations, std::vector<int>& classIds, std::vector<int> &order,
                int filterId, float threshold)
    {
        for (int i = 0; i < validCount; ++i)
        {
            int n = order[i];
            if (n == -1 || classIds[n] != filterId) { continue; }

            for (int j = i + 1; j < validCount; ++j)
            {
                int m = order[j];
                if (m == -1 || classIds[m] != filterId) { continue; }

                // outputLocations 存储的是 [x, y, w, h]
                float xmin0 = outputLocations[n * 4 + 0];
                float ymin0 = outputLocations[n * 4 + 1];
                float xmax0 = xmin0 + outputLocations[n * 4 + 2];
                float ymax0 = ymin0 + outputLocations[n * 4 + 3];

                float xmin1 = outputLocations[m * 4 + 0];
                float ymin1 = outputLocations[m * 4 + 1];
                float xmax1 = xmin1 + outputLocations[m * 4 + 2];
                float ymax1 = ymin1 + outputLocations[m * 4 + 3];

                float iou = CalculateOverlap(xmin0, ymin0, xmax0, ymax0, xmin1, ymin1, xmax1, ymax1);

                if (iou > threshold) { order[j] = -1; }
            }
        }
        return 0;
    }

} // 匿名命名空间结束


/**
 * @brief 执行后处理 (*** 重写解码以适配 9-output NHWC ***)
 */
std::vector<Detection> YoloxDetector::postprocess(const PreprocessData& preproc_data) {
    std::cout << "YoloxDetector: 开始后处理 (9-output NHWC 解码)..." << std::endl;

    std::vector<float> filterBoxes;   // 存储解码后的 [x, y, w, h]
    std::vector<float> objProbs;      // 存储解码后的最终分数
    std::vector<int> classIds;        // 存储解码后的类别 ID
    int validCount = 0;               // 有效框的数量

    // --- 1. 解码 (*** 修正: 按照 9-output NHWC [1, H, W, C] 格式访问 ***) ---
    for (size_t i = 0; i < strides_.size(); ++i) { // 遍历三个输出头 (i=0, 1, 2)
        
        int stride = strides_[i];
        int grid_h = model_height_ / stride;
        int grid_w = model_width_ / stride;
        
        // 获取对应三个输出的指针 (Reg, Obj, Cls)
        float* reg_data = static_cast<float*>(output_buffers_[i * 3 + 0].host_buffer);
        float* obj_data = static_cast<float*>(output_buffers_[i * 3 + 1].host_buffer);
        float* cls_data = static_cast<float*>(output_buffers_[i * 3 + 2].host_buffer);

        // 调试日志 (可选)
        // std::cout << "  [Debug] 处理 Stride " << stride << " (Grid: " << grid_h << "x" << grid_w << ")" << std::endl;

        for (int h = 0; h < grid_h; ++h) {
            for (int w = 0; w < grid_w; ++w) {
                
                // 计算当前 grid 在 NHWC 展平后的一维索引
                // (h * grid_w + w) 是 2D 索引
                int grid_idx_base = (h * grid_w + w);

                // --- 1. 获取 Objectness Score (通道 1) ---
                // NHWC 索引: [h, w, 0]
                float obj_score = obj_data[grid_idx_base]; // obj_data[grid_idx_base * 1 + 0]
                obj_score = 1.0f / (1.0f + std::exp(-obj_score)); // Sigmoid

                if (obj_score < conf_thresh_) {
                    continue; // 跳过目标置信度低的锚点
                }

                // --- 2. 获取 Class Scores (通道 80) ---
                // NHWC 索引: [h, w, c]
                int cls_idx_base = grid_idx_base * num_classes_; // 偏移到 [h, w, 0]
                float max_class_score = 0.0f;
                int max_class_id = -1;

                for (int c = 0; c < num_classes_; ++c) {
                    float class_score = cls_data[cls_idx_base + c];
                    class_score = 1.0f / (1.0f + std::exp(-class_score)); // Sigmoid
                    
                    if (class_score > max_class_score) {
                        max_class_score = class_score;
                        max_class_id = c;
                    }
                }

                float final_score = obj_score * max_class_score;
                if (final_score < conf_thresh_) {
                    continue; // 跳过最终置信度低的锚点
                }

                // --- 3. 获取坐标 (通道 4) ---
                // NHWC 索引: [h, w, 0..3]
                int box_idx_base = grid_idx_base * 4; // 偏移到 [h, w, 0]
                float cx_grid = reg_data[box_idx_base + 0];
                float cy_grid = reg_data[box_idx_base + 1];
                float w_grid  = reg_data[box_idx_base + 2];
                float h_grid  = reg_data[box_idx_base + 3];

                // 解码坐标 (与 Python 脚本一致)
                float cx = (cx_grid + w) * stride; // (pred + grid_col) * stride
                float cy = (cy_grid + h) * stride; // (pred + grid_row) * stride
                float box_w = std::exp(w_grid) * stride;
                float box_h = std::exp(h_grid) * stride;

                float box_x = cx - box_w / 2.0f; // 左上角 x
                float box_y = cy - box_h / 2.0f; // 左上角 y

                // 存储解码结果 (NMS 需要 [x, y, w, h] 格式)
                objProbs.push_back(final_score);
                classIds.push_back(max_class_id);
                filterBoxes.push_back(box_x);
                filterBoxes.push_back(box_y);
                filterBoxes.push_back(box_w);
                filterBoxes.push_back(box_h);
                validCount++;
            }
        }
    }
    std::cout << "解码完毕，共找到 " << validCount << " 个候选框。" << std::endl;

    // --- 2. NMS (逻辑不变, 使用 object_detector.cpp 的辅助函数) ---
    // (这部分代码 (Lines 492-585) 不需要修改，因为它依赖于 filterBoxes, objProbs, classIds)
    std::vector<Detection> final_detections;
    if (validCount <= 0) {
        return final_detections; // 返回空向量
    }

    std::vector<int> indexArray;
    for (int i = 0; i < validCount; ++i) {
        indexArray.push_back(i);
    }

    // 按分数降序排序 objProbs，并同步更新 indexArray
    quick_sort_indice_inverse(objProbs, 0, validCount - 1, indexArray);

    // 获取所有唯一的类别 ID
    std::set<int> class_set(std::begin(classIds), std::end(classIds));

    // 对每个类别执行 NMS 过滤
    for (auto c : class_set) {
        nms_filter(validCount, filterBoxes, classIds, indexArray, c, nms_thresh_);
    }

    // --- 3. 结果整理与坐标反算 (逻辑不变) ---
    int result_count = 0;
    for (int i = 0; i < validCount; ++i) {
        if (indexArray[i] == -1) {
            continue; // 跳过被 NMS 抑制的框
        }

        int n = indexArray[i]; // 获取原始索引

        // 从 filterBoxes 获取解码后的坐标 [x, y, w, h] (相对于 640x640 输入)
        float x1 = filterBoxes[n * 4 + 0];
        float y1 = filterBoxes[n * 4 + 1];
        float w  = filterBoxes[n * 4 + 2];
        float h  = filterBoxes[n * 4 + 3];
        float x2 = x1 + w;
        float y2 = y1 + h;

        int id = classIds[n];
        float score = objProbs[i]; // 使用排序后的分数

        // 坐标反算 (与 object_detector.cpp 相同)
        float final_x1 = (clamp(x1, 0, model_width_) - preproc_data.x_offset) / preproc_data.scale;
        float final_y1 = (clamp(y1, 0, model_height_) - preproc_data.y_offset) / preproc_data.scale;
        float final_x2 = (clamp(x2, 0, model_width_) - preproc_data.x_offset) / preproc_data.scale;
        float final_y2 = (clamp(y2, 0, model_height_) - preproc_data.y_offset) / preproc_data.scale;

        // 再次裁剪到原始图像边界
        final_x1 = std::max(0.0f, std::min(final_x1, (float)preproc_data.original_width));
        final_y1 = std::max(0.0f, std::min(final_y1, (float)preproc_data.original_height));
        final_x2 = std::max(0.0f, std::min(final_x2, (float)preproc_data.original_width));
        final_y2 = std::max(0.0f, std::min(final_y2, (float)preproc_data.original_height));

        Detection det;
        det.x1 = final_x1;
        det.y1 = final_y1;
        det.x2 = final_x2;
        det.y2 = final_y2;
        det.class_id = id;
        det.score = score;
        final_detections.push_back(det);
        result_count++;

        // 打印结果 (按要求)
        std::cout << "  -> 检测结果 " << result_count << ": "
                  << " BBox=[" << (int)det.x1 << ", " << (int)det.y1 << ", "
                  << (int)det.x2 << ", " << (int)det.y2 << "]"
                  << " ClassID=" << det.class_id
                  << " Score=" << det.score << std::endl;
    }
    std::cout << "NMS 之后，最终保留 " << result_count << " 个框。" << std::endl;

    return final_detections;
}


/**
 * @brief 执行检测的主函数
 * @return std::vector<Detection> 检测到的目标框
 */
std::vector<Detection> YoloxDetector::detect(const cv::Mat& original_image) {
    // *** 修正：在所有操作之前设置当前线程的Context ***
    aclError ret_ctx = aclrtSetCurrentContext(context_);
    if (ret_ctx != ACL_SUCCESS) {
        std::cerr << "YoloxDetector: detect() 内部设置Context失败! ret=" << ret_ctx << std::endl;
        return {};
    }

    if (original_image.empty()) {
        std::cerr << "YoloxDetector: 传入了空的图像" << std::endl;
        return {};
    }
    if (!is_initialized_) {
        std::cerr << "YoloxDetector: 未初始化，请先调用 .init()" << std::endl;
        return {};
    }

    // --- 步骤 1: 图像预处理 (CPU) ---
    PreprocessData preproc_data = this->preprocess(original_image);
    
    if (preproc_data.original_height == 0) {
        std::cerr << "YoloxDetector: 预处理失败 (图像格式可能不是 CV_8UC3 BGR)" << std::endl;
        return {}; // 返回空向量
    }

    // --- 步骤 2: Ascend 推理 (NPU) ---
    if (!this->inference(preproc_data)) {
        std::cerr << "YoloxDetector: 推理步骤失败" << std::endl;
        return {};
    }

    // --- 步骤 3: 后处理 (CPU) ---
    return this->postprocess(preproc_data);
}