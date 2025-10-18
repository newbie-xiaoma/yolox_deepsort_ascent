#include "detector/yolox_detector.h"
#include <iostream> 

YoloxDetector::YoloxDetector(int model_width, int model_height)
    : model_width_(model_width), model_height_(model_height) {
    std::cout << "YoloxDetector initialized with model size: "
              << model_width_ << "x" << model_height_ << std::endl;
    nchw_buffer_.resize(1 * 3 * model_height_ * model_width_);
}

YoloxDetector::~YoloxDetector() {
    // 必须先释放 buffers, 再销毁 runner
    destroy_io_buffers();
    // runner_ 的 unique_ptr 会自动析构
}

bool YoloxDetector::init(const std::string& model_path) {
    try {
        runner_ = std::make_unique<AscendRunner>(model_path, 0);
        if (!runner_ || !runner_->is_inited()) {
            std::cerr << "Error: Failed to initialize AscendRunner." << std::endl;
            return false;
        }

        // 验证模型 I/O
        if (runner_->get_num_inputs() != 1 || runner_->get_num_outputs() != 3) {
            std::cerr << "Error: Model I/O mismatch. Expected 1 input and 3 outputs." << std::endl;
            return false;
        }
        
        // 验证输入尺寸
        size_t expected_input_size = nchw_buffer_.size() * sizeof(float);
        if (runner_->get_input_size(0) != expected_input_size) {
            std::cerr << "Error: Model input size mismatch. Expected " << expected_input_size
                      << ", got " << runner_->get_input_size(0) << std::endl;
            return false;
        }

        // 创建 I/O 缓冲区
        runner_->setup_input_buffers(input_buffers_);
        runner_->setup_output_buffers(output_buffers_);
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Exception during AscendRunner init: " << e.what() << std::endl;
        return false;
    }
}

// [新增] 释放缓冲区
void YoloxDetector::destroy_io_buffers() {
    for (auto& pair : input_buffers_) {
        if (pair.second.device_ptr) aclrtFree(pair.second.device_ptr);
        if (pair.second.host_ptr) aclrtFreeHost(pair.second.host_ptr);
    }
    input_buffers_.clear();
    
    for (auto& pair : output_buffers_) {
        if (pair.second.device_ptr) aclrtFree(pair.second.device_ptr);
        if (pair.second.host_ptr) aclrtFreeHost(pair.second.host_ptr);
    }
    output_buffers_.clear();
}


// ... preprocess() 方法保持不变 ...
PreprocessResult YoloxDetector::preprocess(const cv::Mat& bgr_image) {
    if (bgr_image.empty()) {
        throw std::runtime_error("Input image is empty.");
    }
    cv::Mat rgb_img;
    cv::cvtColor(bgr_image, rgb_img, cv::COLOR_BGR2RGB);
    int img_width = bgr_image.cols;
    int img_height = bgr_image.rows;
    float scale = std::min(static_cast<float>(model_width_) / img_width,
                         static_cast<float>(model_height_) / img_height);
    int new_w = static_cast<int>(img_width * scale);
    int new_h = static_cast<int>(img_height * scale);
    cv::Mat resized_img;
    cv::resize(rgb_img, resized_img, cv::Size(new_w, new_h));
    cv::Mat letterbox_img(model_height_, model_width_, CV_8UC3, cv::Scalar(114, 114, 114));
    int x_offset = (model_width_ - new_w) / 2;
    int y_offset = (model_height_ - new_h) / 2;
    resized_img.copyTo(letterbox_img(cv::Rect(x_offset, y_offset, new_w, new_h)));
    std::cout << "Letterbox processing: Original(" << img_width << "x" << img_height 
              << ") -> Scaled(" << new_w << "x" << new_h 
              << ") -> Padded(" << model_width_ << "x" << model_height_ << ")" << std::endl;
    PreprocessResult result;
    result.processed_image = letterbox_img;
    result.scale = scale;
    result.x_offset = x_offset;
    result.y_offset = y_offset;
    return result;
}


// [新增] HWC -> NCHW 转换
void YoloxDetector::convert_to_nchw(const PreprocessResult& input) {
    const auto& u8_hwc_img = input.processed_image; 
    cv::Mat fp32_hwc_img;
    u8_hwc_img.convertTo(fp32_hwc_img, CV_32F, 1.0 / 255.0);

    size_t channel_size = model_height_ * model_width_;
    float* nchw_ptr = nchw_buffer_.data();

    std::vector<cv::Mat> channels;
    cv::split(fp32_hwc_img, channels);

    memcpy(nchw_ptr, channels[0].data, channel_size * sizeof(float));
    memcpy(nchw_ptr + channel_size, channels[1].data, channel_size * sizeof(float));
    memcpy(nchw_ptr + 2 * channel_size, channels[2].data, channel_size * sizeof(float));
}


// [修改] inference
bool YoloxDetector::inference(const PreprocessResult& input, ModelOutput& raw_outputs) {
    if (!runner_ || !runner_->is_inited()) {
        std::cerr << "Error: Runner is not initialized. Call init() first." << std::endl;
        return false;
    }

    // 1. 预处理: HWC -> NCHW
    convert_to_nchw(input);
    std::cout << "Pre-inference: Converted U8/HWC to FP32/NCHW." << std::endl;
    
    // 2. 将 NCHW 数据指针关联到输入 buffer[0]
    // 注意: AscendRunner::run() 将执行 H2D 拷贝
    input_buffers_.at(0).host_ptr = nchw_buffer_.data();

    // 3. 执行推理
    if (!runner_->run(input_buffers_, output_buffers_)) {
        std::cerr << "Error: AscendRunner::run() failed." << std::endl;
        return false;
    }

    // 4. 将 Pinned Host Memory 上的数据拷贝到 std::vector
    raw_outputs.clear();
    for (size_t i = 0; i < runner_->get_num_outputs(); ++i) {
        const auto& buffer = output_buffers_.at(i);
        size_t float_count = buffer.size / sizeof(float);
        
        std::vector<float> output_vec(float_count);
        memcpy(output_vec.data(), buffer.host_ptr, buffer.size);
        
        raw_outputs[i] = std::move(output_vec);
        std::cout << "[INFO] Output " << i << " copied to vector. Float count: "<< float_count << std::endl;
    }
    
    // 清除 host_ptr 避免悬挂
    input_buffers_.at(0).host_ptr = nullptr;
    
    return true;
}