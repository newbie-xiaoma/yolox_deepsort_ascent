#pragma once

#include <cassert>
#include <memory>
#include <string>
#include <vector>
#include <utility> // for std::pair
// *** 添加 OpenCV 头文件 ***
#include <opencv2/core/mat.hpp>
// *** 1. 添加 Eigen 包含 ***
#include <Eigen/Core>
#include <Eigen/Dense> // 包含更多 Eigen 功能, 如 Cholesky 分解等

// #include "framework/data_object.h" // 假设你的项目有这个基础类
// 如果没有，可以移除 : public GryFlux::DataObject 的继承关系
namespace GryFlux { class DataObject {}; } // 临时代替，如果需要编译通过

// *** 2. 添加 DeepSORT 需要的 Eigen 类型别名 (来自示例代码) ***
// (确保你的 CMakeLists.txt 配置了 Eigen3)
using FEATURE = Eigen::Matrix<float, 1, 512, Eigen::RowMajor>;           // 单个 ReID 特征 (1x512 行向量)
using FEATURESS = Eigen::Matrix<float, Eigen::Dynamic, 512, Eigen::RowMajor>; // 特征库 (Nx512 矩阵)

using KAL_MEAN = Eigen::Matrix<float, 1, 8, Eigen::RowMajor>;           // 卡尔曼状态均值 (1x8)
using KAL_COVA = Eigen::Matrix<float, 8, 8, Eigen::RowMajor>;           // 卡尔曼状态协方差 (8x8)
using KAL_HMEAN = Eigen::Matrix<float, 1, 4, Eigen::RowMajor>;          // 卡尔曼测量空间均值 (1x4)
using KAL_HCOVA = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>;          // 卡尔曼测量空间协方差 (4x4)
using KAL_DATA = std::pair<KAL_MEAN, KAL_COVA>;                         // 卡尔曼状态数据对
using KAL_HDATA = std::pair<KAL_HMEAN, KAL_HCOVA>;                      // 卡尔曼测量空间数据对

using DETECTBOX = Eigen::Matrix<float, 1, 4, Eigen::RowMajor>;          // 单个边界框 (1x4, 通常是 tlwh 或 xyah)
using DETECTBOXSS = Eigen::Matrix<float, Eigen::Dynamic, 4, Eigen::RowMajor>; // 多个边界框 (Nx4)

// *** 3. 添加 DeepSORT 内部使用的检测结构体 (来自示例代码) ***
struct DETECTION_ROW {
    DETECTBOX tlwh;      // 边界框 [t, l, w, h] (top, left, width, height)
    float confidence;    // 置信度
    FEATURE feature;     // ReID 特征向量

    // 构造函数 (可选, 但方便)
    DETECTION_ROW(DETECTBOX t = DETECTBOX::Zero(), float c = 0.0f, FEATURE f = FEATURE::Zero()) :
        tlwh(t), confidence(c), feature(f) {}

    // 转换函数: tlwh -> xyah (center_x, center_y, aspect_ratio, height)
    DETECTBOX to_xyah() const {
        DETECTBOX ret = tlwh;
        ret(0) += ret(2) / 2.0f; // cx = t + w/2
        ret(1) += ret(3) / 2.0f; // cy = l + h/2
        if (ret(3) != 0) { // 防止除以零
             ret(2) = ret(2) / ret(3); // a = w/h
        } else {
             ret(2) = 0; // 或者根据需要处理宽高比
        }
        // ret(3) is h (height) - 不需要改变
        return ret;
    }
};
using DETECTIONS = std::vector<DETECTION_ROW>; // 多个检测结果

// 包含类别信息的结构体 (来自 tracker.cpp update 重载)
struct CLSCONF {
    int cls;
    float conf;
    CLSCONF(int c = -1, float cf = 0.0f) : cls(c), conf(cf) {}
};
// 组合类别信息和检测信息的类型 (来自示例 deepsort.cpp)
using DETECTIONSV2 = std::pair<std::vector<CLSCONF>, DETECTIONS>;


// === 你原有的类定义 (保持不变) ===

class ImagePackage : public GryFlux::DataObject
{
public:
    ImagePackage(const cv::Mat &frame, int idx, float scale = 1.0f, int x_pad = 0, int y_pad = 0)
        : src_frame_(frame), idx_(idx), scale_(scale), x_pad_(x_pad), y_pad_(y_pad) {}
    ~ImagePackage() = default;

    const cv::Mat &get_data() const { return src_frame_; }
    cv::Mat& get_data_mutable() { return src_frame_; } // (可选) 添加一个获取可修改引用的方法, 如果需要在外部修改
    int get_id() const { return idx_; }
    int get_width() const { return src_frame_.cols; }
    int get_height() const { return src_frame_.rows; }
    float get_scale() const { return scale_; }
    int get_x_pad() const { return x_pad_; }
    int get_y_pad() const { return y_pad_; }

private:
    cv::Mat src_frame_;
    int idx_;
    float scale_;
    int x_pad_;
    int y_pad_;
};

// RunnerPackage 可能不再需要，或者需要根据 Ascend 调整
class RunnerPackage : public GryFlux::DataObject
{
public:
    // ... (保持你原有的定义) ...
    using OutputData = std::pair<std::shared_ptr<float[]>, std::size_t>;
    using GridSize = std::pair<std::size_t, std::size_t>;

    RunnerPackage(std::size_t model_width, std::size_t model_height)
        : model_width_(model_width), model_height_(model_height) {}
    ~RunnerPackage() = default;

    std::vector<OutputData> get_output() const { return rknn_output_buff_; }
    std::vector<GridSize> get_grid() const { return grid_sizes_; }
    std::size_t get_model_width() const { return model_width_; }
    std::size_t get_model_height() const { return model_height_; }

    void push_data(OutputData output_data, GridSize grid_size)
    {
        rknn_output_buff_.push_back(output_data);
        grid_sizes_.push_back(grid_size);
    }

    std::size_t size() const
    {
        assert(rknn_output_buff_.size() == grid_sizes_.size());
        return rknn_output_buff_.size();
    }

private:
    std::size_t model_width_;
    std::size_t model_height_;
    std::vector<OutputData> rknn_output_buff_;
    std::vector<GridSize> grid_sizes_;
};

// ObjectInfo 结构体 (YOLOX 输出)
// 注意：这与 yolox_detector.h 中的 Detection 结构体类似，考虑是否统一
struct ObjectInfo
{
    int left;
    int top;
    int right;
    int bottom;
    int class_id;
    float prob;
};

// ObjectPackage 封装 YOLOX 输出
class ObjectPackage : public GryFlux::DataObject
{
public:
    explicit ObjectPackage(int img_id) : img_id_(img_id) {}
    ~ObjectPackage() = default;

    std::vector<ObjectInfo> get_data() const { return objects_; }
    int get_image_id() const { return img_id_; }
    void push_data(const ObjectInfo &obj_info) { objects_.push_back(obj_info); }
    std::size_t size() const { return objects_.size(); } // (可选) 添加 size 方法

private:
    int img_id_;
    std::vector<ObjectInfo> objects_;
};

// TrackedObject 结构体 (DeepSORT 最终输出)
struct TrackedObject
{
    int left;
    int top;
    int right;
    int bottom;
    int class_id;
    float prob;
    int track_id;
};

// TrackPackage 封装 DeepSORT 最终输出
class TrackPackage : public GryFlux::DataObject
{
public:
    explicit TrackPackage(int img_id) : img_id_(img_id) {}
    ~TrackPackage() = default;

    std::vector<TrackedObject> get_data() const { return tracked_objects_; }
    std::vector<TrackedObject>& get_data_mutable() { return tracked_objects_; } // (可选) 添加获取可修改引用的方法
    int get_image_id() const { return img_id_; }
    void push_data(const TrackedObject &obj) { tracked_objects_.push_back(obj); }
    std::size_t size() const { return tracked_objects_.size(); } // (可选) 添加 size 方法

private:
    int img_id_;
    std::vector<TrackedObject> tracked_objects_;
};