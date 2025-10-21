#pragma once

#include <vector>
#include <string>
#include <memory>
#include <opencv2/opencv.hpp>
#include "../common/package.h"
#include "track.h"
#include "../utils/kalman_filter.h"
#include "../utils/nn_matching.h"
#include "reid_feature_extractor.h"
#include "../utils/linear_assignment.h"

class DeepSortTracker {
public:
    DeepSortTracker(
        const std::string& reid_model_path,
        float max_cosine_distance = 0.3f,
        int nn_budget = 100,
        float max_iou_distance = 0.7f,
        int max_age = 70,
        int n_init = 3,
        int device_id = 0
    );

    // *** 析构函数的声明在这里 ***
    ~DeepSortTracker();

    DeepSortTracker(const DeepSortTracker&) = delete;
    DeepSortTracker& operator=(const DeepSortTracker&) = delete;

    bool init();

    int get_feature_dim() const { return feature_dim_; }
    
    void update(const cv::Mat& frame, const std::vector<Detection>& detections, std::vector<TrackedObject>& tracked_objects);

    DYNAMICM gated_metric(
        std::vector<Track>& tracks,
        const DETECTIONS& dets,
        const std::vector<int>& track_indices,
        const std::vector<int>& detection_indices);

    DYNAMICM iou_cost(
        std::vector<Track>& tracks,
        const DETECTIONS& dets,
        const std::vector<int>& track_indices,
        const std::vector<int>& detection_indices);

private:
    void _match(const DETECTIONS& detections, TRACKER_MATCHD& res);
    void _initiate_track(const DETECTION_ROW& detection);
    void _initiate_track(const DETECTION_ROW& detection, CLSCONF clsConf);
    Eigen::VectorXf iou(DETECTBOX& bbox, DETECTBOXSS& candidates);

    std::string reid_model_path_;
    int device_id_;
    std::unique_ptr<ReidFeatureExtractor> reid_extractor_;
    std::unique_ptr<MyKalmanFilter> kf_;
    std::unique_ptr<NearNeighborDisMetric> metric_;
    float max_cosine_distance_;
    int nn_budget_;
    float max_iou_distance_;
    int max_age_;
    int n_init_;

    std::vector<Track> tracks_;
    int _next_idx;

    int feature_dim_;

    bool is_initialized_ = false;
};

