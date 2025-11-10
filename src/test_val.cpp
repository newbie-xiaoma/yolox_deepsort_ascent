#include <iostream>
#include <string>
#include <vector>
#include <fstream>      // 1. 包含文件流 (用于写入 .txt)
#include <filesystem>   // 2. 包含 C++17 filesystem (用于遍历目录)
#include <chrono>       // (可选) 用于计时

// OpenCV
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
// #include <opencv2/videoio.hpp> // 不再需要

// ACL
#include "acl/acl.h"

// YOLOX 检测器
#include "detector/yolox_detector.h" //

// *** 3. 移除所有 DeepSORT 和 package.h 的包含 ***
// #include "tracker/deepsort_tracker.h"
// #include "common/package.h" 

// *** 4. 定义 C++17 filesystem 命名空间 ***
namespace fs = std::filesystem;

// *** 5. 移除 g_classes 和 draw_tracks 函数 ***


int main() {
    // --- 1. 配置 (!!!) 请务必修改为你的 Linux 路径 (!!!) --------------------
    // 你的 .om 模型路径
    std::string yolox_om_path = "../models/yolox_s_9_quant.om"; 
    // 你的验证集图片 (e.g., .jpg) 所在的目录
    std::string images_dir = "../valdataset/images/val2017"; // 假设路径
    // 用于存放 OM 检测结果 .txt 文件的目录 (脚本会自动创建)
    std::string output_dir = "../mAP/input/detections-om-quant";
    // -------------------------------------------------------------------------
    
    // (*** 假设你已在 yolox_detector.h 中定义了 ACL_CHECK ***)
    // --- 2. 全局ACL初始化 ---
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "ACL 全局初始化失败! ret=" << ret << std::endl;
        return -1;
    }
    std::cout << "ACL 全局初始化成功" << std::endl;

    // --- 3. 初始化 YOLOX 检测器 ---
    // (必须与 Python 脚本的参数完全一致)
    int model_width = 640;
    int model_height = 640;
    float conf_thresh = 0.01f; // mAP 测试使用低阈值 (同 test_map_onnx.py)
    float nms_thresh = 0.45f;  // NMS 阈值 (同 test_map_onnx.py)
    int device_id = 0; // 假设 device_id 为 0
    
    YoloxDetector detector(model_width, model_height, conf_thresh, nms_thresh);

    if (!detector.init(yolox_om_path, device_id)) { 
        std::cerr << "YOLOX 检测器初始化失败 (检查路径: " << yolox_om_path << ")" << std::endl;
        aclFinalize();
        return -1;
    }
    std::cout << "YOLOX 检测器初始化成功。" << std::endl;

    // --- 4. 移除 DeepSORT 初始化 ---

    // --- 5. 创建输出目录 (C++17) ---
    try {
        fs::create_directories(output_dir);
        std::cout << "检测结果将保存到: " << output_dir << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "创建输出目录失败: " << e.what() << std::endl;
        aclFinalize();
        return -1;
    }

    // --- 6. 循环处理图片 ---
    std::cout << "开始处理图片..." << std::endl;
    int frame_count = 0;
    auto start_time = std::chrono::high_resolution_clock::now(); // (可选) 计时开始

    try {
        for (const auto& entry : fs::directory_iterator(images_dir)) {
            if (entry.is_regular_file()) {
                std::string img_path = entry.path().string();
                std::string file_name = entry.path().filename().string();
                
                // (只处理常见图片格式)
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower); // 转为小写
                
                if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp") {
                    continue;
                }

                cv::Mat frame = cv::imread(img_path);
                if (frame.empty()) {
                    std::cerr << "警告: 无法读取图片: " << img_path << std::endl;
                    continue;
                }

                // (步骤 A) 获取检测结果 (YOLOX)
                std::vector<Detection> detections = detector.detect(frame); 
                
                // (步骤 B) *** 核心修改: 将结果写入 .txt 文件 ***
                std::string txt_filename_base = entry.path().stem().string(); // "image001"
                std::string txt_path = output_dir + "/" + txt_filename_base + ".txt";
                
                std::ofstream out_file(txt_path);
                if (!out_file.is_open()) {
                    std::cerr << "错误: 无法创建输出文件: " << txt_path << std::endl;
                    continue;
                }

                // 写入 mAP 评估格式: <class_id> <confidence> <x_min> <y_min> <x_max> <y_max>
                for (const auto& det : detections) {
                    out_file << det.class_id << " "   //
                             << det.score << " "    //
                             << (int)det.x1 << " "       //
                             << (int)det.y1 << " "       //
                             << (int)det.x2 << " "       //
                             << (int)det.y2 << "\n";      //
                }
                out_file.close();

                frame_count++;
                if (frame_count % 100 == 0) {
                     std::cout << "  已处理 " << frame_count << " 张图片..." << std::endl;
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "遍历目录时出错: " << e.what() << std::endl;
    }

    auto end_time = std::chrono::high_resolution_clock::now(); // (可选) 计时结束
    std::chrono::duration<double> elapsed = end_time - start_time;
    double fps = (frame_count > 0) ? (frame_count / elapsed.count()) : 0;

    std::cout << "========================================" << std::endl;
    std::cout << "OM 模型 mAP 测试结束。" << std::endl;
    std::cout << "总共处理了: " << frame_count << " 帧。" << std::endl;
    std::cout << "总耗时: " << elapsed.count() << " 秒。" << std::endl;
    std::cout << "平均吞吐率 (FPS): " << fps << std::endl;
    std::cout << "结果已保存到: " << output_dir << std::endl;
    std::cout << "========================================" << std::endl;

    // --- 7. 释放资源 ---
    // (detector 析构函数会自动释放)

    // --- 8. 全局ACL销毁 ---
    aclFinalize();
    std::cout << "ACL 全局销毁成功" << std::endl;

    return 0;
}