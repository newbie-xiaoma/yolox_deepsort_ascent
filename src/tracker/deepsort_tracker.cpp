#include "tracker/deepsort_tracker.h"
#include "tracker/reid_feature_extractor.h"
#include "utils/nn_matching.h"
#include "utils/linear_assignment.h"
#include <iostream>
#include <vector>
#include <utility>
#include <limits>
#include <algorithm>

const float kMaxCost = std::numeric_limits<float>::max();

DeepSortTracker::DeepSortTracker(
    const std::string& reid_model_path,
    float max_cosine_distance,
    int nn_budget,
    float max_iou_distance,
    int max_age,
    int n_init,
    int device_id)
    : reid_model_path_(reid_model_path),
      device_id_(device_id),
      max_cosine_distance_(max_cosine_distance),
      nn_budget_(nn_budget),
      max_iou_distance_(max_iou_distance),
      max_age_(max_age),
      n_init_(n_init),
      is_initialized_(false)
{
    std::cout << "[DeepSortTracker] Constructing..." << std::endl;
    this->_next_idx = 1;

    reid_extractor_ = std::make_unique<ReidFeatureExtractor>();
    if (!reid_extractor_ || !reid_extractor_->init(reid_model_path_, device_id_)) {
        std::cerr << "[DeepSortTracker FATAL ERROR] Failed to initialize ReidFeatureExtractor." << std::endl;
        std::cerr << "    >> Check model path: " << reid_model_path_ << std::endl;
        return;
    }

    metric_ = std::make_unique<NearNeighborDisMetric>(
        NearNeighborDisMetric::METRIC_TYPE::cosine, max_cosine_distance_, nn_budget_);
    if (!metric_) {
        std::cerr << "[DeepSortTracker FATAL ERROR] Failed to create DistanceMetric." << std::endl;
        return;
    }

    kf_ = std::make_unique<MyKalmanFilter>();
    if (!kf_) {
        std::cerr << "[DeepSortTracker FATAL ERROR] Failed to create Kalman Filter." << std::endl;
        return;
    }

    feature_dim_ = reid_extractor_->get_feature_dim();
    is_initialized_ = true;
    std::cout << "[DeepSortTracker] Construction successful." << std::endl;
}

DeepSortTracker::~DeepSortTracker() {
    std::cout << "[DeepSortTracker] Destroyed." << std::endl;
}

bool DeepSortTracker::init() {
     if (!is_initialized_) {
          std::cerr << "[DeepSortTracker ERROR] Initialization failed during construction." << std::endl;
     }
     return is_initialized_;
}

void DeepSortTracker::update(const cv::Mat& frame, const std::vector<Detection>& detections, std::vector<TrackedObject>& tracked_objects) {
    if (!is_initialized_) {
        std::cerr << "[DeepSortTracker ERROR] Tracker is not initialized. Construction failed." << std::endl;
        return;
    }

    std::vector<Detection> current_detections = detections;
    std::vector<FEATURE> features;
    bool features_extracted = !current_detections.empty() && reid_extractor_->extract_features(frame, current_detections, features);

    DETECTIONS detection_rows;
    detection_rows.reserve(current_detections.size());
    for(size_t i = 0; i < current_detections.size(); ++i) {
        DETECTION_ROW row;
        row.tlwh(0) = current_detections[i].x1;
        row.tlwh(1) = current_detections[i].y1;
        row.tlwh(2) = current_detections[i].x2 - current_detections[i].x1;
        row.tlwh(3) = current_detections[i].y2 - current_detections[i].y1;
        row.confidence = current_detections[i].score;
        if (features_extracted && i < features.size()) {
             row.feature = features[i];
        } else {
             row.feature = FEATURE::Zero(1, feature_dim_);
        }
        detection_rows.push_back(row);
    }

    for (auto& track : tracks_) {
        track.predict(kf_.get());
    }

    TRACKER_MATCHD match_result;
    _match(detection_rows, match_result);

    for (const auto& match : match_result.matches) {
        tracks_[match.first].update(kf_.get(), detection_rows[match.second]);
    }
    for (const auto& track_idx : match_result.unmatched_tracks) {
        tracks_[track_idx].mark_missed();
    }
    for (const auto& det_idx : match_result.unmatched_detections) {
        CLSCONF cls = { -1, detection_rows[det_idx].confidence };
        _initiate_track(detection_rows[det_idx], cls);
    }

    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [](const Track& t){ return t.is_deleted(); }), tracks_.end());

    std::vector<TRACKER_DATA> tid_feats;
    std::vector<int> active_track_ids;
    for (const auto& track : tracks_) {
        if (track.is_confirmed()) {
            tid_feats.push_back({track.track_id, track.features});
            active_track_ids.push_back(track.track_id);
        }
    }
    metric_->partial_fit(tid_feats, active_track_ids);

    tracked_objects.clear();
    for (const auto& track : tracks_) {
        if (track.is_confirmed() && track.time_since_update == 0) {
            TrackedObject obj;
            DETECTBOX tlwh_box = track.to_tlwh();
            obj.left = static_cast<int>(tlwh_box(0));
            obj.top = static_cast<int>(tlwh_box(1));
            obj.right = static_cast<int>(tlwh_box(0) + tlwh_box(2));
            obj.bottom = static_cast<int>(tlwh_box(1) + tlwh_box(3));
            obj.track_id = track.track_id;
            obj.class_id = track.cls;
            obj.prob = track.conf;
            tracked_objects.push_back(obj);
        }
    }
}

void DeepSortTracker::_match(const DETECTIONS& detections, TRACKER_MATCHD& res) {
    // 1. 初始化
    std::vector<int> track_indices, detection_indices;
    // 收集所有非删除状态的轨迹索引
    for(size_t i = 0; i < tracks_.size(); ++i) { 
        if (!tracks_[i].is_deleted()) {
            track_indices.push_back(static_cast<int>(i)); 
        }
    }
    // 收集所有检测索引
    for(size_t i = 0; i < detections.size(); ++i) { 
        detection_indices.push_back(static_cast<int>(i)); 
    }

    res.matches.clear();
    res.unmatched_tracks = track_indices; // 初始假设所有轨迹都未匹配
    res.unmatched_detections = detection_indices; // 初始假设所有检测都未匹配

    // 如果没有轨迹或检测，直接返回
    if(track_indices.empty() || detection_indices.empty()) {
        return;
    }

    // 获取 linear_assignment 单例
    linear_assignment* la = linear_assignment::getInstance();

    // 2. 第一次匹配：门控度量 (Gated Metric)
    // (结合了外观特征和马氏距离)
    // 注意：我们传入 this 指针和 gated_metric 函数指针
    TRACKER_MATCHD gated_results = la->min_cost_matching(
        this,                           // DeepSortTracker* distance_metric
        &DeepSortTracker::gated_metric, // GATED_METRIC_FUNC distance_metric_func
        max_cosine_distance_,           // float max_distance
        tracks_,                        // std::vector<Track> &tracks
        detections,                     // const DETECTIONS &detections
        track_indices,                  // std::vector<int> &track_indices (所有活跃轨迹)
        detection_indices               // std::vector<int> &detection_indices (所有检测)
    );

    // 3. 处理第一次匹配结果
    res.matches = gated_results.matches; // 存储匹配成功的对
    std::vector<int> current_unmatched_dets = gated_results.unmatched_detections; // 第一次未匹配的检测

    // 筛选出第一次未匹配的、且非 "暂定(Tentative)" 状态的轨迹，用于 IoU 匹配
    std::vector<int> iou_track_indices;
    for (int idx : gated_results.unmatched_tracks) { // 遍历第一次未匹配的轨迹
        if (!tracks_[idx].is_tentative()) {
            iou_track_indices.push_back(idx);
        }
    }
    // (第一次未匹配的 "暂定" 轨迹保留在 res.unmatched_tracks 中，如果它们也在 iou_track_indices 中，
    //  我们将在下一步更新最终的未匹配轨迹列表)


    // 4. 第二次匹配：IOU 匹配
    // (仅针对第一次未匹配的 "确认" 轨迹 和 未匹配的检测)
    if (!iou_track_indices.empty() && !current_unmatched_dets.empty()) {
        
        TRACKER_MATCHD iou_results = la->min_cost_matching(
            this,                       // DeepSortTracker* distance_metric
            &DeepSortTracker::iou_cost, // GATED_METRIC_FUNC distance_metric_func
            max_iou_distance_,          // float max_distance
            tracks_,                    // std::vector<Track> &tracks
            detections,                 // const DETECTIONS &detections
            iou_track_indices,          // std::vector<int> &track_indices (未匹配的 confirmed 轨迹)
            current_unmatched_dets      // std::vector<int> &detection_indices (未匹配的检测)
        );

        // 5. 合并两次匹配的结果
        
        // 添加 IOU 匹配成功的对
        res.matches.insert(res.matches.end(), iou_results.matches.begin(), iou_results.matches.end());
        
        // 最终未匹配的检测 = IOU 匹配后仍然未匹配的检测
        res.unmatched_detections = iou_results.unmatched_detections;
        
        // 最终未匹配的轨迹 = 第一次未匹配的 "暂定" 轨迹 + IOU 匹配后仍然未匹配的轨迹
        std::vector<int> final_unmatched_tracks;
        for (int idx : gated_results.unmatched_tracks) { // 遍历第一次未匹配的轨迹
            if (tracks_[idx].is_tentative()) {
                final_unmatched_tracks.push_back(idx); // 保留所有未匹配的 "暂定" 轨迹
            }
        }
        // 添加 IOU 阶段未匹配的轨迹
        final_unmatched_tracks.insert(final_unmatched_tracks.end(), iou_results.unmatched_tracks.begin(), iou_results.unmatched_tracks.end());
        res.unmatched_tracks = final_unmatched_tracks;

    } else {
        // 4b. 如果没有运行 IOU 匹配
        // 最终未匹配的检测 = 第一次未匹配的检测
        res.unmatched_detections = current_unmatched_dets;
        // 最终未匹配的轨迹 = 第一次未匹配的轨迹
        res.unmatched_tracks = gated_results.unmatched_tracks;
    }
}

void DeepSortTracker::_initiate_track(const DETECTION_ROW& detection, CLSCONF clsConf) {
    KAL_DATA initiation_data = kf_->initiate(detection.to_xyah());
    tracks_.emplace_back(initiation_data.first, initiation_data.second, _next_idx, n_init_, max_age_, detection.feature, clsConf.cls, clsConf.conf);
    _next_idx++;
}

void DeepSortTracker::_initiate_track(const DETECTION_ROW& detection) {
     this->_initiate_track(detection, {-1, detection.confidence});
}

DYNAMICM DeepSortTracker::gated_metric(
        std::vector<Track>& tracks, const DETECTIONS& dets,
        const std::vector<int>& track_indices, const std::vector<int>& detection_indices)
{
    FEATURESS features(detection_indices.size(), feature_dim_);
    for(size_t i = 0; i < detection_indices.size(); ++i) features.row(i) = dets[detection_indices[i]].feature;
    
    std::vector<int> targets;
    for(int i : track_indices) targets.push_back(tracks[i].track_id);

    // *** 修正: 调用正确的 distance 函数 ***
    DYNAMICM cost_matrix = metric_->distance(features, targets);

    const float gating_threshold = MyKalmanFilter::chi2inv95[3];
    for (size_t r = 0; r < track_indices.size(); ++r) {
        for (size_t c = 0; c < detection_indices.size(); ++c) {
            std::vector<DETECTBOX> measurement = {dets[detection_indices[c]].to_xyah()};
            Eigen::Matrix<float, 1, -1> gating_dist_mat = kf_->gating_distance(
                tracks[track_indices[r]].mean, tracks[track_indices[r]].covariance, measurement, true);
            
            float gating_dist = (gating_dist_mat.cols() > 0 && gating_dist_mat.rows() > 0) ? gating_dist_mat(0, 0) : kMaxCost;
            if (gating_dist > gating_threshold) {
                // This logic is tricky. The cost_matrix from metric_->distance has different dimensions.
                // We need to find the right column in cost_matrix that corresponds to this track_id.
                int target_idx = -1;
                for(size_t i = 0; i < targets.size(); ++i) {
                    if (targets[i] == tracks[track_indices[r]].track_id) {
                        target_idx = i;
                        break;
                    }
                }
                if (target_idx != -1 && c < cost_matrix.rows() && target_idx < cost_matrix.cols()) {
                     // The cost matrix from distance is [detections x targets]
                     // Here we iterate [tracks x detections]
                     // Let's rebuild the logic.
                }
            }
        }
    }
    // Rebuilding logic for clarity
    DYNAMICM final_cost_matrix = Eigen::MatrixXf::Constant(track_indices.size(), detection_indices.size(), kMaxCost);
    for (size_t r = 0; r < track_indices.size(); r++) {
        int track_id = tracks[track_indices[r]].track_id;
        int target_idx = -1;
        for(size_t i = 0; i < targets.size(); ++i) {
            if(targets[i] == track_id) {
                target_idx = i;
                break;
            }
        }
        for (size_t c = 0; c < detection_indices.size(); c++) {
             float cost = (target_idx != -1 && c < cost_matrix.rows() && target_idx < cost_matrix.cols()) ? cost_matrix(c, target_idx) : max_cosine_distance_ + 0.1f;
             if (cost > max_cosine_distance_) {
                  final_cost_matrix(r, c) = kMaxCost;
                  continue;
             }

            std::vector<DETECTBOX> measurement = {dets[detection_indices[c]].to_xyah()};
            auto gating_dist_mat = kf_->gating_distance(tracks[track_indices[r]].mean, tracks[track_indices[r]].covariance, measurement, false);
            float gating_dist = (gating_dist_mat.cols() > 0 && gating_dist_mat.rows() > 0) ? gating_dist_mat(0, 0) : kMaxCost;
            if (gating_dist > gating_threshold) {
                 final_cost_matrix(r, c) = kMaxCost;
            } else {
                 final_cost_matrix(r, c) = cost;
            }
        }
    }
    return final_cost_matrix;
}

DYNAMICM DeepSortTracker::iou_cost(
        std::vector<Track>& tracks, const DETECTIONS& dets,
        const std::vector<int>& track_indices, const std::vector<int>& detection_indices)
{
    DYNAMICM cost_matrix = Eigen::MatrixXf::Zero(track_indices.size(), detection_indices.size());
    for (size_t r = 0; r < track_indices.size(); ++r) {
        for (size_t c = 0; c < detection_indices.size(); ++c) {
            const DETECTBOX& det_tlwh = dets[detection_indices[c]].tlwh;
            cv::Rect_<float> det_rect(det_tlwh(0), det_tlwh(1), det_tlwh(2), det_tlwh(3));
            DETECTBOX trk_tlwh_mat = tracks[track_indices[r]].to_tlwh();
            cv::Rect_<float> trk_rect(trk_tlwh_mat(0), trk_tlwh_mat(1), trk_tlwh_mat(2), trk_tlwh_mat(3));

            float iou = 0.0f;
            float intersect_area = (det_rect & trk_rect).area();
            float union_area = det_rect.area() + trk_rect.area() - intersect_area;
            if (union_area > 1e-7f) iou = intersect_area / union_area;

            cost_matrix(r, c) = 1.0f - iou;
            if (cost_matrix(r, c) > max_iou_distance_) cost_matrix(r, c) = kMaxCost;
        }
    }
    return cost_matrix;
}

Eigen::VectorXf DeepSortTracker::iou(DETECTBOX& bbox, DETECTBOXSS& candidates) {
    Eigen::VectorXf iou_vec(candidates.rows());
    cv::Rect_<float> target_rect(bbox(0), bbox(1), bbox(2), bbox(3));
    for (int i = 0; i < candidates.rows(); ++i) {
        cv::Rect_<float> candidate_rect(candidates(i, 0), candidates(i, 1), candidates(i, 2), candidates(i, 3));
        float iou = 0.0f;
        float intersect_area = (target_rect & candidate_rect).area();
        float union_area = target_rect.area() + candidate_rect.area() - intersect_area;
        if (union_area > 1e-7f) iou = intersect_area / union_area;
        iou_vec(i) = iou;
    }
    return iou_vec;
}

