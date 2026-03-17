#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <chrono> // *** 1. 添加 C++ 计时库 ***

// OpenCV
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

// ACL
#include "acl/acl.h"

// YOLOX 检测器
#include "detector/yolox_detector.h" //

// DeepSORT 跟踪器
#include "tracker/deepsort_tracker.h" //
#include "common/package.h"       //


// COCO 类别名称 (保持不变)
static std::vector<std::string> g_classes = {
    "person", "bicycle", "car", "motorbike ", "aeroplane ", "bus ", "train", "truck ", "boat", "traffic light",
    "fire hydrant", "stop sign ", "parking meter", "bench", "bird", "cat", "dog ", "horse ", "sheep", "cow", "elephant",
    "bear", "zebra ", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife ",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza ", "donut", "cake", "chair", "sofa",
    "pottedplant", "bed", "diningtable", "toilet ", "tvmonitor", "laptop	", "mouse	", "remote ", "keyboard ", "cell phone", "microwave ",
    "oven ", "toaster", "sink", "refrigerator ", "book", "clock", "vase", "scissors ", "teddy bear ", "hair drier", "toothbrush "}; //

// draw_tracks 函数 (保持不变)
void draw_tracks(cv::Mat& image, const std::vector<TrackedObject>& tracks) {
    // ... (你现有的 draw_tracks 函数代码保持不变) ...
    if (tracks.empty()) {
        return;
    }
    static std::map<int, cv::Scalar> track_colors;
    for (const auto& track : tracks) {
        int track_id = track.track_id; 
        if (track_colors.find(track_id) == track_colors.end()) {
            cv::RNG rng(track_id);
            track_colors[track_id] = cv::Scalar(rng.uniform(0, 255), rng.uniform(0, 255), rng.uniform(0, 255));
        }
        cv::Scalar color = track_colors[track_id];
        cv::Point pt1(track.left, track.top);
        cv::Point pt2(track.right, track.bottom);
        int thickness = 2;
        cv::rectangle(image, pt1, pt2, color, thickness);
        std::string label = "ID: " + std::to_string(track_id);
        if (track.class_id >= 0 && track.class_id < g_classes.size()) {
             label = g_classes[track.class_id] + " " + label;
        }
        int baseline = 0;
        cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::Point text_origin = cv::Point(pt1.x, pt1.y - label_size.height - baseline);
        if (text_origin.y < 0) {
            text_origin.y = pt1.y + thickness + label_size.height; 
        }
        cv::rectangle(image, text_origin + cv::Point(0, baseline),
                      text_origin + cv::Point(label_size.width, -label_size.height),
                      color, cv::FILLED);
        cv::putText(image, label, text_origin, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,255,255), 1, cv::LINE_AA);
    }
}


int main() {
    // --- 1. 全局ACL初始化 ---
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "ACL 全局初始化失败! ret=" << ret << std::endl;
        return -1;
    }
    std::cout << "ACL 全局初始化成功" << std::endl;

    // ==================================================================
    // *** 2. 添加模型切换开关 ***
    // (改为 true 来测试量化模型, 改为 false 来测试 FP32 模型)
    const bool USE_QUANTIZED_MODEL = true; 
    // ==================================================================
    
    std::cout << "--- 测试配置 ---" << std::endl;
    std::cout << "使用量化模型 (INT8): " << (USE_QUANTIZED_MODEL ? "是" : "否") << std::endl;

    // --- 3. 初始化 YOLOX 检测器 ---
    int model_width = 640;
    int model_height = 640;
    float conf_thresh = 0.3f;
    float nms_thresh = 0.45f;
    YoloxDetector detector(model_width, model_height, conf_thresh, nms_thresh);
    
    // *** 路径会根据上面的开关自动选择 ***
    std::string yolox_om_path = USE_QUANTIZED_MODEL ? 
                                "../models/yolox_s_9_quant.om" : 
                                "../models/yolox_s_9.om";
    int device_id = 0; 

    if (!detector.init(yolox_om_path, device_id)) { 
        std::cerr << "YOLOX 检测器初始化失败 (检查路径: " << yolox_om_path << ")" << std::endl;
        aclFinalize();
        return -1;
    }
    std::cout << "YOLOX 检测器 (" << yolox_om_path << ") 初始化成功。" << std::endl;


    // --- 4. 初始化 DeepSORT 跟踪器 ---
    std::string reid_om_path = "../models/osnet_x0_25_quant.om"; 
    float max_cosine_distance = 0.2f;
    int nn_budget = 100;
    float max_iou_distance = 0.7f;
    int max_age = 30;
    int n_init = 3;
    
    DeepSortTracker tracker(
        reid_om_path,
        max_cosine_distance, 
        nn_budget, 
        max_iou_distance, 
        max_age, 
        n_init,
        device_id 
    ); //
    std::cout << "DeepSORT 跟踪器初始化成功。" << std::endl;


    // --- 5. 打开视频文件 ---
    std::string video_path = "../data/videos/test.mp4"; //
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "错误: 无法打开视频文件: " << video_path << std::endl;
        aclFinalize();
        return -1;
    }
    std::cout << "测试视频打开成功: " << video_path << std::endl;

    // --- 6. 创建视频写入器 ---
    int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    std::string output_video_path = USE_QUANTIZED_MODEL ? "tracking_result_quant.mp4" : "tracking_result_fp32.mp4";
    cv::VideoWriter writer(output_video_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, cv::Size(frame_width, frame_height));

    if (!writer.isOpened()) {
        std::cerr << "错误: 无法创建视频写入器！路径: " << output_video_path << std::endl;
        cap.release();
        aclFinalize();
        return -1;
    }
    std::cout << "视频写入器创建成功，将保存到: " << output_video_path << std::endl;


    // --- 7. 循环处理视频帧 (添加计时) ---
    cv::Mat frame;
    int frame_count = 0;
    double total_detection_time_ms = 0.0;
    double total_tracking_time_ms = 0.0;
    
    std::cout << "开始处理视频帧..." << std::endl;
    auto loop_start_time = std::chrono::high_resolution_clock::now(); // 记录总开始时间

    while (true) {
        cap >> frame; //
        if (frame.empty()) {
            std::cout << "视频处理完成 (读取到空帧)。" << std::endl;
            break;
        }

        // (步骤 A) 检测并计时
        auto detect_start = std::chrono::high_resolution_clock::now();
        std::vector<Detection> detections = detector.detect(frame); //
        auto detect_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> detect_duration = detect_end - detect_start;
        total_detection_time_ms += detect_duration.count();
        
        // (步骤 B) 过滤
        std::vector<Detection> filtered_detections;
        for (const auto& det : detections) {
            if (det.class_id == 0 || det.class_id == 2) { // 0="person", 2="car"
                filtered_detections.push_back(det);
            }
        }

        // (步骤 C) 跟踪并计时
        std::vector<TrackedObject> tracked_objects;
        auto track_start = std::chrono::high_resolution_clock::now();
        tracker.update(frame, filtered_detections, tracked_objects); //
        auto track_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> track_duration = track_end - track_start;
        total_tracking_time_ms += track_duration.count();

        // (步骤 D) 日志
        if (frame_count % 30 == 0) { 
            std::cout << "  [帧 " << frame_count << "] 检测到 " << filtered_detections.size() 
                      << " 个目标, 活跃轨迹: " << tracked_objects.size() << " 个。"
                      << " (YOLOX: " << detect_duration.count() << " ms, "
                      << " DeepSORT: " << track_duration.count() << " ms)" << std::endl;
        }

        // (步骤 E) 绘制
        draw_tracks(frame, tracked_objects); 

        // (步骤 F) 写入
        writer.write(frame);

        frame_count++;
    }
    
    auto loop_end_time = std::chrono::high_resolution_clock::now(); // 记录总结束时间
    std::cout << "========================================" << std::endl;
    std::cout << "视频处理结束，总共处理了 " << frame_count << " 帧。" << std::endl;
    std::cout << "结果已保存到: " << output_video_path << std::endl;
    

    // --- 8. 计算并打印性能指标 ---
    std::chrono::duration<double> total_duration_sec = loop_end_time - loop_start_time;
    double avg_fps_total = (frame_count > 0) ? (frame_count / total_duration_sec.count()) : 0;
    double avg_detect_time_ms = (frame_count > 0) ? (total_detection_time_ms / frame_count) : 0;
    double avg_track_time_ms = (frame_count > 0) ? (total_tracking_time_ms / frame_count) : 0;
    
    std::cout << "========================================" << std::endl;
    std::cout << "--- 性能评估 (" << (USE_QUANTIZED_MODEL ? "INT8 - 量化" : "FP32 - 未量化") << ") ---" << std::endl;
    std::cout << "总处理帧数: " << frame_count << " 帧" << std::endl;
    std::cout << "总耗时: " << total_duration_sec.count() << " 秒" << std::endl;
    std::cout << "平均总吞吐率 (FPS): " << avg_fps_total << std::endl;
    std::cout << "-----------------------------------" << std::endl;
    std::cout << "平均YOLOX检测耗时: " << avg_detect_time_ms << " 毫秒/帧" << std::endl;
    std::cout << "使用量化ReID模型" << std :: endl;
    std::cout << "平均DeepSORT跟踪耗时: " << avg_track_time_ms << " 毫秒/帧" << std::endl;
    std::cout << "平均总AI处理耗时: " << (avg_detect_time_ms + avg_track_time_ms) << " 毫秒/帧" << std::endl;
    std::cout << "========================================" << std::endl;


    // --- 9. 释放资源 ---
    cap.release(); //
    writer.release(); //

    // --- 10. 全局ACL销毁 ---
    aclFinalize(); //
    std::cout << "ACL 全局销毁成功" << std::endl;
    return 0; //
}