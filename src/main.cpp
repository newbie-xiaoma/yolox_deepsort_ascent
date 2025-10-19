// 在你的 src/main.cpp 中
#include "detector/yolox_detector.h" // 包含 Detection 结构体的定义
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp> // 用于绘制矩形和文本
#include "acl/acl.h"
#include <vector> // 用于 std::vector
#include <string> // 用于 std::string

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
        std::cout << "没有检测到目标，无法绘制。" << std::endl;
        return;
    }
    for (const auto& det : detections) {
        // 确保 class_id 在 g_classes 范围内
        if (det.class_id < 0 || det.class_id >= g_classes.size()) {
            std::cerr << "警告: 检测到无效的 class_id: " << det.class_id << std::endl;
            continue;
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


        // (可选) 绘制文本背景
        // cv::rectangle(image, text_origin + cv::Point(0, baseline),
        //               text_origin + cv::Point(label_size.width, -label_size.height),
        //               color, cv::FILLED);

        // 绘制文本
        cv::putText(image, label, text_origin, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
    }
     std::cout << "已在图像上绘制 " << detections.size() << " 个检测框。" << std::endl;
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
    YoloxDetector detector(model_width, model_height, 0.25f, 0.45f);

    // 3. 加载 .om 模型并初始化Ascend资源
    // *** 确保你使用的是正确的相对路径 (如果你在 /run 目录运行) ***
    std::string om_path = "../models/yolox_s.om";

    if (!detector.init(om_path, 0)) { // 0 是设备ID
        std::cerr << "检测器初始化失败 (检查路径: " << om_path << ")" << std::endl;
        aclFinalize();
        return -1;
    }

    // 4. 加载一张测试图片
    // *** 确保你使用的是正确的相对路径 (如果你在 /run 目录运行) ***
    std::string test_image_path = "../data/images/test.jpg";
    cv::Mat image = cv::imread(test_image_path); // *** 这是原始图像，用于最终绘图 ***
    if (image.empty()) {
        std::cerr << "无法加载测试图片: " << test_image_path << std::endl;
        aclFinalize();
        return -1;
    }

    // 5. 调用detect函数获取检测结果
    // *** 注意：传入 detect 的是原始图像 image 的副本或直接是 image ***
    // detect 函数内部会进行预处理，不会修改原始 image
    std::vector<Detection> results = detector.detect(image);

    std::cout << "========================================" << std::endl;
    std::cout << "检测完成，共找到 " << results.size() << " 个目标。" << std::endl;
    std::cout << "========================================" << std::endl;

    // (postprocess 函数内部仍然会打印详细结果到控制台)

    // --- 6. 在原始图像上绘制检测结果 ---
    // *** 将检测结果绘制在原始 image 上 ***
    draw_detections(image, results);

    // --- 7. 保存带有检测框的图像 ---
    std::string output_path = "detection_result.jpg"; // 保存在当前运行目录下 (即 /run 目录)
    bool save_success = cv::imwrite(output_path, image);
    if (save_success) {
        std::cout << "检测结果图像已保存到: " << output_path << std::endl;
    } else {
        std::cerr << "错误: 保存检测结果图像失败！路径: " << output_path << std::endl;
    }


    // 8. 销毁检测器
    // (析构函数 ~YoloxDetector 会自动调用 unload_model)

    // --- 9. 全局ACL销毁 ---
    aclFinalize();
    std::cout << "ACL 全局销毁成功" << std::endl;

    return 0;
}