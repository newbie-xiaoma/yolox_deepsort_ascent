#include "detector/yolox_detector.h"
#include <iostream>
#include <cmath>      // for exp
#include <algorithm>  // for std::min, std::max, std::sort
#include <numeric>    // for std::iota
#include <set>        // for std::set
#include <opencv2/dnn.hpp> // for NMSBoxes
#include <vector>

// clamp 函数 (来自 object_detector.cpp)
inline static int clamp(float val, int min, int max) {
    return val > min ? (val < max ? val : max) : min;
}

// 构造函数
YoloxDetector::YoloxDetector(int model_width, int model_height)
    : model_width_(model_width), model_height_(model_height) {
    std::cout << "YoloxDetector initialized with model size: "
              << model_width_ << "x" << model_height_ << std::endl;
    // [移除] nchw_buffer_ 的 resize

    // 初始化 COCO 类别名称 (来自 res_sender.cpp)
    g_classes = {
        "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
        "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife",
        "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
        "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };
    num_classes_ = g_classes.size();
}

// init (使用 Getter 的版本，与之前一致)
bool YoloxDetector::init(const std::string& model_path) {
    try {
        runner_ = std::make_unique<AscendRunner>(model_path, 0);
        if (!runner_ || !runner_->is_inited()) { /* ... error handling ... */ return false; }

        size_t num_inputs = runner_->get_num_model_inputs();
        size_t num_outputs = runner_->get_num_model_outputs();
         if (num_inputs != 1 || num_outputs != 1) { /* ... error handling ... */ return false; }

        // [注意] 输入尺寸验证可能需要调整，取决于 AscendRunner 如何报告 HWC 输入
        size_t expected_input_size = model_width_ * model_height_ * 3; // CV_8UC3 HWC
        size_t actual_input_size = runner_->get_model_input_size_bytes(0);
        if (actual_input_size != 0 && actual_input_size != expected_input_size) {
            std::cerr << "Warning: Model input size mismatch. Expected " << expected_input_size << " (U8 HWC?)"
                      << ", got " << actual_input_size << ". Continuing, check Runner/AIPP." << std::endl;
        }

        size_t expected_output_floats = 8400 * (5 + num_classes_);
        size_t expected_output_size = expected_output_floats * sizeof(float);
        if (runner_->get_output_size() != expected_output_size) { /* ... error handling ... */ return false; }

        return true;
    } catch (const std::exception& e) { /* ... error handling ... */ return false; }
}

// [修改] preprocess (模仿 image_preprocess.cpp)
PreprocessResult YoloxDetector::preprocess(const cv::Mat& bgr_image) {
    if (bgr_image.empty()) {
        throw std::runtime_error("Input image is empty.");
    }
    cv::Mat rgb_img;
    cv::cvtColor(bgr_image, rgb_img, cv::COLOR_BGR2RGB); // BGR -> RGB

    int img_width = bgr_image.cols;
    int img_height = bgr_image.rows;

    // 如果尺寸已匹配，提前返回 (来自 image_preprocess.cpp 的优化)
    if (img_width == model_width_ && img_height == model_height_) {
         std::cout << "Letterbox processing: Input size matches model size. Skipping resize/pad." << std::endl;
         PreprocessResult result;
         result.processed_image = rgb_img; // 直接返回 RGB HWC 图像
         result.scale = 1.0f;
         result.x_offset = 0;
         result.y_offset = 0;
         return result;
    }


    // Letterbox 逻辑 (与 image_preprocess.cpp 完全一致)
    float scale = std::min(static_cast<float>(model_width_) / img_width,
                         static_cast<float>(model_height_) / img_height);
    int new_w = static_cast<int>(img_width * scale);
    int new_h = static_cast<int>(img_height * scale);
    cv::Mat resized_img;
    cv::resize(rgb_img, resized_img, cv::Size(new_w, new_h));
    cv::Mat letterbox_img(model_height_, model_width_, CV_8UC3, cv::Scalar(114, 114, 114)); // 注意类型是 CV_8UC3
    int x_offset = (model_width_ - new_w) / 2;
    int y_offset = (model_height_ - new_h) / 2;
    resized_img.copyTo(letterbox_img(cv::Rect(x_offset, y_offset, new_w, new_h)));

    std::cout << "Letterbox processing: Original(" << img_width << "x" << img_height
              << ") -> Scaled(" << new_w << "x" << new_h
              << ") -> Padded(" << model_width_ << "x" << model_height_ << ")" << std::endl;

    PreprocessResult result;
    result.processed_image = letterbox_img; // 返回 CV_8UC3 RGB HWC
    result.scale = scale;
    result.x_offset = x_offset;
    result.y_offset = y_offset;
    return result;
}

// [移除] convert_to_nchw 函数
// void YoloxDetector::convert_to_nchw(...) { ... }

// [修改] inference (直接传递 CV_8UC3 HWC 数据)
bool YoloxDetector::inference(const PreprocessResult& input, ModelOutput& raw_output) {
    if (!runner_ || !runner_->is_inited()) {
        std::cerr << "Error: Runner is not initialized. Call init() first." << std::endl;
        return false;
    }

    // [修改] 直接获取 CV_8UC3 HWC 图像数据指针和大小
    const cv::Mat& u8_hwc_img = input.processed_image;
    if (!u8_hwc_img.isContinuous()) {
         std::cerr << "Error: Input image data is not continuous." << std::endl;
         // 可能需要克隆图像使其连续: u8_hwc_img = u8_hwc_img.clone();
         return false;
    }
    const void* input_data_ptr = u8_hwc_img.data;
    size_t input_size_bytes = u8_hwc_img.total() * u8_hwc_img.elemSize(); // height * width * 3 * sizeof(uchar)

    std::cout << "Pre-inference: Passing CV_8UC3 RGB HWC data directly to runner." << std::endl;
    std::cout << "  Data pointer: " << input_data_ptr << ", Size: " << input_size_bytes << " bytes" << std::endl;


    // [修改] 调用 runner_->run() 传递 U8 HWC 数据
    // **关键假设:** AscendRunner::run 或其内部的 aclrtMemcpy / aclmdlExecute
    //             能够正确处理 host 端的 CV_8UC3 HWC 输入数据。
    //             这可能需要 AscendRunner 内部进行数据类型转换和布局转换，
    //             或者依赖于模型转换时配置的 AIPP。
    if (!runner_->run(input_data_ptr, input_size_bytes, raw_output)) {
        std::cerr << "Error: AscendRunner::run() failed." << std::endl;
        return false;
    }

    std::cout << "[INFO] Inference successful. Output vector size: " << raw_output.size() << std::endl;
    return true;
}


// [修改] postprocess (模仿 object_detector.cpp, 无 sigmoid)
std::vector<Detection> YoloxDetector::postprocess(
    const ModelOutput& raw_output,
    const PreprocessResult& prep_result,
    const cv::Size& original_image_size)
{
    // 模仿 object_detector.cpp 的阈值
    const float CONF_THRESHOLD = 0.3f;
    const float NMS_THRESHOLD = 0.45f;
    const int num_proposals = 8400;
    const int num_channels = 5 + num_classes_;

    if (raw_output.size() != num_proposals * num_channels) { /* ... error handling ... */ return {}; }

    std::vector<cv::Rect> bboxes_640;
    std::vector<float> scores_640; // 存储 logit 乘积
    std::vector<int> class_ids_640;

    const std::vector<int> strides = {8, 16, 32};
    const std::vector<cv::Size> grid_sizes = {
        {model_width_ / 8, model_height_ / 8},
        {model_width_ / 16, model_height_ / 16},
        {model_width_ / 32, model_height_ / 32}
    };
    int proposal_offset = 0;
    const float* data = raw_output.data();

    std::cout << "\n--- Step 1: Decoding Loop (NO SIGMOID, Mimicking object_detector.cpp) ---" << std::endl;
    for (size_t i = 0; i < strides.size(); ++i) {
        int stride = strides[i];
        int grid_w = grid_sizes[i].width;
        int grid_h = grid_sizes[i].height;

        for (int y = 0; y < grid_h; ++y) {
            for (int x = 0; x < grid_w; ++x) {
                // 指向当前提案的 85 个 logits
                const float* proposal = data + proposal_offset * num_channels;

                // 直接使用 logit (模仿 object_detector.cpp)
                float obj_conf = proposal[4];

                // 第一步阈值
                if (obj_conf < CONF_THRESHOLD) {
                    proposal_offset++;
                    continue;
                }

                // "Max-Class" 逻辑 (logits)
                const float* cls_scores_ptr = proposal + 5;
                float max_cls_conf = -FLT_MAX; // 初始化为负无穷
                int best_cls_id = -1;
                for (int c = 0; c < num_classes_; ++c) {
                    float cls_conf = cls_scores_ptr[c]; // 直接使用 logit
                    if (cls_conf > max_cls_conf) {
                        max_cls_conf = cls_conf;
                        best_cls_id = c;
                    }
                }

                // 第二步阈值
                if (max_cls_conf < CONF_THRESHOLD) {
                    proposal_offset++;
                    continue;
                }

                // 最终分数 = logit 乘积
                float final_score = obj_conf * max_cls_conf;
                // 注意：object_detector.cpp 似乎没有用 final_score 再做阈值判断
                // 但保留原始判断逻辑可能更安全 (即使阈值可能不合适)
                // if (final_score < CONF_THRESHOLD * CONF_THRESHOLD) { // 尝试调整
                //     proposal_offset++;
                //     continue;
                // }

                // 坐标解码 (Logic A: +x/+y)
                float box_cx = (proposal[0] + x) * stride;
                float box_cy = (proposal[1] + y) * stride;
                float box_w = std::exp(proposal[2]) * stride;
                float box_h = std::exp(proposal[3]) * stride;
                float x1 = box_cx - box_w / 2.0f;
                float y1 = box_cy - box_h / 2.0f;

                bboxes_640.push_back(cv::Rect(x1, y1, box_w, box_h));
                scores_640.push_back(final_score); // 存储 logits 乘积
                class_ids_640.push_back(best_cls_id);

                proposal_offset++;
            }
        }
    }

    std::cout << "[Postprocess (NO SIGMOID)] Found " << bboxes_640.size() << " candidates before NMS." << std::endl;

    // --- 2. Class-Aware NMS (模仿 object_detector.cpp, 基于 logit 乘积分数) ---
    std::cout << "\n--- Step 2: Class-Aware NMS (Based on logit product scores) ---" << std::endl;
    std::vector<Detection> final_detections;
    std::set<int> class_set(class_ids_640.begin(), class_ids_640.end());

    for (int c : class_set) {
        std::vector<cv::Rect> class_bboxes;
        std::vector<float> class_scores; // 存储 logits 乘积
        std::vector<int> original_indices;

        for (int k = 0; k < bboxes_640.size(); ++k) {
            if (class_ids_640[k] == c) {
                class_bboxes.push_back(bboxes_640[k]);
                class_scores.push_back(scores_640[k]);
                original_indices.push_back(k);
            }
        }

        std::vector<int> nms_results;
        if (!class_bboxes.empty()) {
             // NMS 阈值 CONF_THRESHOLD (0.3) 可能不适合 logits 乘积
             cv::dnn::NMSBoxes(class_bboxes, class_scores, CONF_THRESHOLD, NMS_THRESHOLD, nms_results);
        }
        printf("  NMS for Class %d (%s): Found %zu candidates, kept %zu after NMS.\n",
               c, (c>=0 && c<g_classes.size()? g_classes[c].c_str():"INVALID"),
               class_bboxes.size(), nms_results.size());


        for (int nms_index : nms_results) {
             if (nms_index >= original_indices.size()) continue;
            int original_index = original_indices[nms_index];
             if (original_index >= bboxes_640.size()) continue;

            Detection det;
            const cv::Rect& box_640 = bboxes_640[original_index];

            // --- 3. 坐标反算 (模仿 object_detector.cpp) ---
            float x1_640 = box_640.x;
            float y1_640 = box_640.y;
            float x2_640 = box_640.x + box_640.width;
            float y2_640 = box_640.y + box_640.height;

            const float scale = prep_result.scale;
            const int x_pad = prep_result.x_offset;
            const int y_pad = prep_result.y_offset;

            float x1_orig = (x1_640 - x_pad) / scale;
            float y1_orig = (y1_640 - y_pad) / scale;
            float x2_orig = (x2_640 - x_pad) / scale;
            float y2_orig = (y2_640 - y_pad) / scale;

            // 模仿 object_detector.cpp 的 clamp
            det.box.x = clamp(x1_orig, 0, original_image_size.width);
            det.box.y = clamp(y1_orig, 0, original_image_size.height);
            det.box.width = clamp(x2_orig, 0, original_image_size.width) - det.box.x;
            det.box.height = clamp(y2_orig, 0, original_image_size.height) - det.box.y;

            // 存储 logit 乘积作为分数
            det.score = scores_640[original_index];
            det.class_id = class_ids_640[original_index];
            final_detections.push_back(det);
        }
    }

    std::cout << "[Postprocess (NO SIGMOID)] Found " << final_detections.size() << " final detections after CLASS-AWARE NMS and coordinate transformation." << std::endl;

    return final_detections;
}