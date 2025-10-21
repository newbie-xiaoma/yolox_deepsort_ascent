#include <iostream>
#include <string>
#include <vector>
#include <map> // 用于绘图时的颜色映射

// OpenCV
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

// ACL
#include "acl/acl.h"

// YOLOX 检测器
#include "detector/yolox_detector.h" // 包含 Detection 结构体

// DeepSORT 跟踪器
#include "tracker/deepsort_tracker.h" // 包含 DeepSORT 跟踪器

// *** TrackedObject 结构体定义 ***
// (根据您的定义，它现在在 main.cpp 中是已知的，
// 可能是通过 deepsort_tracker.h 间接包含的)
// struct TrackedObject
// {
//     int left;
//     int top;
//     int right;
//     int bottom;
//     int class_id;
//     float prob;
//     int track_id;
// };
// (假设 deepsort_tracker.h 已经包含了这个结构体)


// COCO 类别名称 (保持不变)
static std::vector<std::string> g_classes = {
    "person", "bicycle", "car", "motorbike ", "aeroplane ", "bus ", "train", "truck ", "boat", "traffic light",
    "fire hydrant", "stop sign ", "parking meter", "bench", "bird", "cat", "dog ", "horse ", "sheep", "cow", "elephant",
    "bear", "zebra ", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife ",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza ", "donut", "cake", "chair", "sofa",
    "pottedplant", "bed", "diningtable", "toilet ", "tvmonitor", "laptop	", "mouse	", "remote ", "keyboard ", "cell phone", "microwave ",
    "oven ", "toaster", "sink", "refrigerator ", "book", "clock", "vase", "scissors ", "teddy bear ", "hair drier", "toothbrush "};

// *** 修正：绘图函数，使其能够绘制 TrackedObject ***
void draw_tracks(cv::Mat& image, const std::vector<TrackedObject>& tracks) {
    if (tracks.empty()) {
        return;
    }

    // 为不同 Track ID 生成随机但固定的颜色
    static std::map<int, cv::Scalar> track_colors;

    for (const auto& track : tracks) {
        int track_id = track.track_id; //

        // 获取或生成颜色
        if (track_colors.find(track_id) == track_colors.end()) {
            // 生成基于 ID 的伪随机颜色
            cv::RNG rng(track_id);
            track_colors[track_id] = cv::Scalar(rng.uniform(0, 255), rng.uniform(0, 255), rng.uniform(0, 255));
        }
        cv::Scalar color = track_colors[track_id];

        // *** 修正：使用 left, top, right, bottom 成员 ***
        cv::Point pt1(track.left, track.top);
        cv::Point pt2(track.right, track.bottom);
        int thickness = 2;

        // 绘制矩形框
        cv::rectangle(image, pt1, pt2, color, thickness);

        // 构建标签文本 (ID + 类别)
        std::string label = "ID: " + std::to_string(track_id);
        if (track.class_id >= 0 && track.class_id < g_classes.size()) {
             label = g_classes[track.class_id] + " " + label;
        }
        
        // 计算文本放置位置
        int baseline = 0;
        cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::Point text_origin = cv::Point(pt1.x, pt1.y - label_size.height - baseline);
        if (text_origin.y < 0) {
            text_origin.y = pt1.y + thickness + label_size.height; 
        }

        // 绘制文本背景
        cv::rectangle(image, text_origin + cv::Point(0, baseline),
                      text_origin + cv::Point(label_size.width, -label_size.height),
                      color, cv::FILLED);
        // 绘制文本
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

    // --- 2. 初始化 YOLOX 检测器 ---
    int model_width = 640;
    int model_height = 640;
    float conf_thresh = 0.1f;
    float nms_thresh = 0.45f;
    YoloxDetector detector(model_width, model_height, conf_thresh, nms_thresh);

    std::string yolox_om_path = "../models/yolox_s.om";
    int device_id = 0; // 假设使用 0 号设备

    if (!detector.init(yolox_om_path, device_id)) {
        std::cerr << "YOLOX 检测器初始化失败 (检查路径: " << yolox_om_path << ")" << std::endl;
        aclFinalize();
        return -1;
    }
    std::cout << "YOLOX 检测器初始化成功。" << std::endl;


    // --- 3. 初始化 DeepSORT 跟踪器 ---
    std::string reid_om_path = "../models/osnet_x0_25_market1501.om"; // 假设 Re-ID 模型路径
    
    // DeepSORT 超参数
    float max_cosine_distance = 0.2f;
    int nn_budget = 100;
    float max_iou_distance = 0.7f;
    int max_age = 30;
    int n_init = 3;
    
    // 构造函数 (根据 deepsort_tracker.h)
    DeepSortTracker tracker(
        reid_om_path,
        max_cosine_distance, 
        nn_budget, 
        max_iou_distance, 
        max_age, 
        n_init,
        device_id // 传入设备ID
    );
    std::cout << "DeepSORT 跟踪器初始化成功。" << std::endl;


    // --- 4. 打开视频文件 ---
    std::string video_path = "../data/videos/test.mp4";
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "错误: 无法打开视频文件: " << video_path << std::endl;
        aclFinalize();
        return -1;
    }
    std::cout << "测试视频打开成功: " << video_path << std::endl;

    // --- 5. 创建视频写入器 ---
    int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    std::string output_video_path = "tracking_result.mp4";
    cv::VideoWriter writer(output_video_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, cv::Size(frame_width, frame_height));

    if (!writer.isOpened()) {
        std::cerr << "错误: 无法创建视频写入器！路径: " << output_video_path << std::endl;
        cap.release();
        aclFinalize();
        return -1;
    }
    std::cout << "视频写入器创建成功，将保存到: " << output_video_path << std::endl;


    // --- 6. 循环处理视频帧 ---
    cv::Mat frame;
    int frame_count = 0;
    std::cout << "开始处理视频帧..." << std::endl;

    while (true) {
        cap >> frame; // 读取一帧
        if (frame.empty()) {
            std::cout << "视频处理完成 (读取到空帧)。" << std::endl;
            break;
        }

        // (步骤 A) 获取检测结果 (YOLOX)
        std::vector<Detection> detections = detector.detect(frame);
        
        // (可选) 过滤掉非 'person' 类别
        std::vector<Detection> person_detections;
        for (const auto& det : detections) {
            if (det.class_id == 2) { // 0 对应 g_classes 中的 "person"
                person_detections.push_back(det);
            }
        }

        // (步骤 B) 更新 DeepSORT 跟踪器
        
        // 1. 定义用于接收结果的
        std::vector<TrackedObject> tracked_objects; // (这个结构体由您提供)

        // 2. 调用 3 参数版本的 update
        tracker.update(frame, person_detections, tracked_objects);

        // (步骤 C) 
        if (frame_count % 30 == 0) { // 每 30 帧打印一次日志
            std::cout << "  [帧 " << frame_count << "] 检测到 " << person_detections.size() 
                      << " 个目标, 活跃轨迹: " << tracked_objects.size() << " 个。" << std::endl;
        }

        // (步骤 D) 在当前帧上绘制跟踪结果
        draw_tracks(frame, tracked_objects); // 传入 tracked_objects

        // (步骤 E) 将处理后的帧写入输出视频
        writer.write(frame);

        frame_count++;
    } // *** 修复：这里是 while 循环的结束 '}' ***

    std::cout << "========================================" << std::endl;
    std::cout << "视频处理结束，总共处理了 " << frame_count << " C 帧。" << std::endl;
    std::cout << "结果已保存到: " << output_video_path << std::endl;
    std::cout << "========================================" << std::endl;


    // --- 7. 释放资源 ---
    cap.release();
    writer.release();
    // YOLOX 和 Tracker 的析构函数会自动释放资源

    // --- 8. 全局ACL销毁 ---
    aclFinalize();
    std::cout << "ACL 全局销毁成功" << std::endl;

    return 0;
} // *** 修复：这里是 main 函数的结束 '}' ***