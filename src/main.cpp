// 在你的 src/main.cpp 中
#include "detector/yolox_detector.h" // 包含 Detection 结构体的定义
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp> // 用于绘制矩形和文本
#include <opencv2/videoio.hpp> // *** 用于视频读写 ***
#include "acl/acl.h"
#include <vector> // 用于 std::vector
#include <string> // 用于 std::string
#include <iostream> // *** 用于 std::cout, std::cerr ***

// *** 从 res_sender.cpp 复制过来的 COCO 类别名称 ***
static std::vector<std::string> g_classes = {
    "person", "bicycle", "car", "motorbike ", "aeroplane ", "bus ", "train", "truck ", "boat", "traffic light",
    "fire hydrant", "stop sign ", "parking meter", "bench", "bird", "cat", "dog ", "horse ", "sheep", "cow", "elephant",
    "bear", "zebra ", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife ",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza ", "donut", "cake", "chair", "sofa",
    "pottedplant", "bed", "diningtable", "toilet ", "tvmonitor", "laptop	", "mouse	", "remote ", "keyboard ", "cell phone", "microwave ",
    "oven ", "toaster", "sink", "refrigerator ", "book", "clock", "vase", "scissors ", "teddy bear ", "hair drier", "toothbrush "};

// *** 用于绘制结果的辅助函数 (来自 res_sender.cpp 逻辑) ***
void draw_detections(cv::Mat& image, const std::vector<Detection>& detections) {
    if (detections.empty()) {
        // std::cout << "没有检测到目标，无法绘制。" << std::endl; // 在视频中太吵了
        return;
    }
    for (const auto& det : detections) {
        // 确保 class_id 在 g_classes 范围内
        if (det.class_id < 0 || det.class_id >= g_classes.size()) {
            std::cerr << "警告: 检测到无效的 class_id: " << det.class_id << std::endl;
            continue;
        }
        if (det.class_id!=0 && det.class_id!=2){
            return;
        }

        // 定义框和颜色
        cv::Point pt1(static_cast<int>(det.x1), static_cast<int>(det.y1));
        cv::Point pt2(static_cast<int>(det.x2), static_cast<int>(det.y2));
        cv::Scalar color(0, 255, 0); // 绿色
        int thickness = 2;

        // 绘制矩形框
        cv::rectangle(image, pt1, pt2, color, thickness);

        // 构建标签文本
        std::string label = g_classes[det.class_id] + ": " + cv::format("%.2f", det.score);

        // 计算文本放置位置
        int baseline = 0;
        cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::Point text_origin = cv::Point(pt1.x, pt1.y - label_size.height - baseline);
        // 确保文本不会画到图像外面
        if (text_origin.y < 0) {
            text_origin.y = pt1.y + thickness + label_size.height; // 如果上方空间不够，画在框内部下方
        }
        if (text_origin.x + label_size.width > image.cols) {
            text_origin.x = image.cols - label_size.width; // 防止文本超出右边界
        }
         if (text_origin.x < 0) {
            text_origin.x = 0; // 防止文本超出左边界
        }
        
        // 绘制文本
        cv::putText(image, label, text_origin, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
    }
     // std::cout << "已在图像上绘制 " << detections.size() << " 个检测框。" << std::endl;
}

int main() {
    // --- 1. 全局ACL初始化 ---
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "ACL 全局初始化失败! ret=" << ret << std::endl;
        return -1;
    }
    std::cout << "ACL 全局初始化成功" << std::endl;

    // 假设你的YOLOX-S模型输入是 640x640
    int model_width = 640;
    int model_height = 640;

    // 2. 初始化检测器
    // (可以调整阈值)
    YoloxDetector detector(model_width, model_height, 0.01f, 0.45f);

    // 3. 加载 .om 模型并初始化Ascend资源
    std::string om_path = "../models/yolox_s_new.om";
    if (!detector.init(om_path, 0)) { // 0 是设备ID
        std::cerr << "检测器初始化失败 (检查路径: " << om_path << ")" << std::endl;
        aclFinalize();
        return -1;
    }
    std::cout << "检测器初始化成功。" << std::endl;


    // ===================================================================
    //                     *** 新增：图像测试 ***
    // ===================================================================
    std::cout << "\n========================================" << std::endl;
    std::cout << "--- 图像测试开始 (test.jpg) ---" << std::endl;
    
    std::string test_image_path = "../data/images/person.jpg";
    cv::Mat test_image = cv::imread(test_image_path); 
    if (test_image.empty()) {
        std::cerr << "无法加载测试图片: " << test_image_path << std::endl;
    } else {
        std::vector<Detection> img_results = detector.detect(test_image);
        std::cout << "--- [图像测试] 共找到 " << img_results.size() << " 个目标。 ---" << std::endl;
        draw_detections(test_image, img_results);
        std::string img_output_path = "test_jpg_debug_result.jpg";
        cv::imwrite(img_output_path, test_image);
        std::cout << "--- 图像测试完成, 结果保存在 " << img_output_path << " ---" << std::endl;
    }
    std::cout << "========================================\n" << std::endl;


    // ===================================================================
    //                   *** 现有：视频处理 ***
    // ===================================================================
    std::cout << "--- 视频处理开始 (test_person.mp4) ---" << std::endl;
    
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
    std::string output_video_path = "detection_video_result.mp4";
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
        cv::cvtColor(frame, frame, cv::COLOR_RGB2BGR);
        // 7. 调用detect函数获取检测结果
        std::vector<Detection> results = detector.detect(frame);

        if (frame_count % 30 == 0) { // 每 30 帧打印一次日志
            std::cout << "  [帧 " << frame_count << "] 检测到 " << results.size() << " 个目标。\"" << std::endl;
        }

        // 8. 在当前帧上绘制检测结果
        draw_detections(frame, results);

        // 9. 将处理后的帧写入输出视频
        writer.write(frame);

        frame_count++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "视频处理结束，总共处理了 " << frame_count << " 帧。" << std::endl;
    std::cout << "结果已保存到: " << output_video_path << std::endl;
    std::cout << "========================================" << std::endl;


    // --- 10. 释放资源 ---
    cap.release();
    writer.release();
    // 析构函数 ~YoloxDetector 会自动调用 unload_model

    // --- 11. 全局ACL销毁 ---
    aclFinalize();
    std::cout << "ACL 全局销毁成功" << std::endl;

    return 0;
}