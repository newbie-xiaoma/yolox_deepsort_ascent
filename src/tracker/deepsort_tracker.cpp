#include "tracker/deepsort_tracker.h"
#include "utils/linear_assignment.h" // 包含 linear_assignment 类
#include <vector>
#include <memory>
#include <iostream>
#include <algorithm> // for std::max, std::min, std::remove_if

DeepSortTracker::DeepSortTracker(
    const std::string& reid_model_path,
    float max_cosine_distance,
    int nn_budget,
    float max_iou_distance,
    int max_age,
    int n_init,
    int device_id
) : reid_model_path_(reid_model_path),
    device_id_(device_id),
    max_cosine_distance_(max_cosine_distance),
    nn_budget_(nn_budget),
    max_iou_distance_(max_iou_distance),
    max_age_(max_age),
    n_init_(n_init),
    _next_idx(1) // 轨迹 ID 从 1 开始
{
    // *** 修正点 5: 初始化 feature_dim_ (假设 ReID 提取器有默认值或 getter) ***
    // 假设 ReidFeatureExtractor 构造函数设置了默认维度 512
    // 或者你可以从 ReidFeatureExtractor 实例获取
    reid_extractor_ = std::make_unique<ReidFeatureExtractor>(); // 使用默认尺寸和维度
    // feature_dim_ = reid_extractor_->getFeatureDim(); // 如果有 getter
    feature_dim_ = 512; // 直接使用已知值

    kf_ = std::make_unique<MyKalmanFilter>();
    metric_ = std::make_unique<NearNeighborDisMetric>(
        NearNeighborDisMetric::METRIC_TYPE::cosine, // 使用余弦距离
        max_cosine_distance_,
        nn_budget_
    );
    tracks_.clear();
    std::cout << "[DeepSortTracker] Created. ReidModel: " << reid_model_path_ << std::endl;
}

// ... 析构函数, init() ...
bool DeepSortTracker::init() {
    if (!reid_extractor_) {
        std::cerr << "[DeepSortTracker ERROR] Reid extractor is null." << std::endl;
        return false;
    }
    is_initialized_ = reid_extractor_->init(reid_model_path_, device_id_);
    return is_initialized_;
}

DeepSortTracker::~DeepSortTracker() {
    std::cout << "[DeepSortTracker] Destroyed." << std::endl;
    // unique_ptr 会自动释放 ReidFeatureExtractor, MyKalmanFilter, NearNeighborDisMetric
    // 无需手动 delete
}

void DeepSortTracker::update(const cv::Mat& frame, const std::vector<Detection>& detections_in, std::vector<TrackedObject>& tracked_objects) {
    if (!is_initialized_) {
        std::cerr << "[DeepSortTracker ERROR] Tracker is not initialized. Call init() first." << std::endl;
        tracked_objects.clear();
        return;
    }

    // --- 1. 预测现有轨迹 ---
    for (Track &track : tracks_) {
        // *** 修正点 3: 调用 predict ***
        track.predict(kf_.get()); // 调用卡尔曼预测
    }

    // ... (准备检测数据, 提取特征) ...
    DETECTIONS current_detections; // DeepSORT 内部格式
    std::vector<CLSCONF> current_clsconf; // 存储类别和置信度
    current_detections.reserve(detections_in.size());
    current_clsconf.reserve(detections_in.size());

    // 提取 ReID 特征
    std::vector<FEATURE> features;
    if (!detections_in.empty()) {
        if (!reid_extractor_->extract_features(frame, detections_in, features)) {
            std::cerr << "[DeepSortTracker WARNING] Feature extraction failed for some detections." << std::endl;
        }
        if (features.size() != detections_in.size()) {
             std::cerr << "[DeepSortTracker ERROR] Mismatch between detections (" << detections_in.size()
                       << ") and extracted features (" << features.size() << "). Aborting update." << std::endl;
             tracked_objects.clear();
             return;
        }
    }

    // 将 YOLOX 检测结果转换为 DeepSORT 内部格式
    for (size_t i = 0; i < detections_in.size(); ++i) {
        const auto& det_in = detections_in[i];
        DETECTBOX tlwh; // [top, left, width, height]
        tlwh(0) = det_in.y1;
        tlwh(1) = det_in.x1;
        tlwh(2) = det_in.x2 - det_in.x1;
        tlwh(3) = det_in.y2 - det_in.y1;

        if (tlwh(2) <= 0 || tlwh(3) <= 0) continue;

        current_detections.emplace_back(tlwh, det_in.score, features[i]);
        current_clsconf.emplace_back(det_in.class_id, det_in.score);
    }


    // --- 3. 执行匹配 ---
    TRACKER_MATCHD match_result; // *** 使用正确的类型 ***
    _match(current_detections, match_result);

    // ... (更新轨迹, 处理未匹配, 清理轨迹, 更新特征库, 准备输出) ...
        // --- 4. 更新匹配到的轨迹 ---
    for (const auto& match : match_result.matches) {
        int track_idx = match.first;
        int detection_idx = match.second;
        if (track_idx < 0 || static_cast<size_t>(track_idx) >= tracks_.size() ||
            detection_idx < 0 || static_cast<size_t>(detection_idx) >= current_detections.size()) {
            std::cerr << "[DeepSortTracker WARNING] Invalid match index: track=" << track_idx << ", det=" << detection_idx << std::endl;
            continue;
        }
        tracks_[track_idx].update(kf_.get(), current_detections[detection_idx], current_clsconf[detection_idx]);
    }

    // --- 5. 处理未匹配的轨迹 ---
    for (int track_idx : match_result.unmatched_tracks) {
         if (track_idx < 0 || static_cast<size_t>(track_idx) >= tracks_.size()) continue;
        tracks_[track_idx].mark_missed();
    }

    // --- 6. 处理未匹配的检测 (创建新轨迹) ---
    for (int detection_idx : match_result.unmatched_detections) {
         if (detection_idx < 0 || static_cast<size_t>(detection_idx) >= current_detections.size()) continue;
        _initiate_track(current_detections[detection_idx], current_clsconf[detection_idx]);
    }

    // --- 7. 清理已删除的轨迹 ---
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                [](const Track& t){ return t.is_deleted(); }),
                  tracks_.end());

    // --- 8. 更新外观度量模型 (特征库) ---
    std::vector<int> active_targets;
    std::vector<TRACKER_DATA> tid_features;
    for (Track &track : tracks_) {
        if (!track.is_confirmed()) continue;

        active_targets.push_back(track.track_id);
        if (track.features.rows() > 0) {
             tid_features.push_back(std::make_pair(track.track_id, track.features.bottomRows(1)));
        }
    }
    if (!tid_features.empty()) {
        metric_->partial_fit(tid_features, active_targets);
    }


    // --- 9. 准备输出 ---
    tracked_objects.clear();
    for (const auto& track : tracks_) {
        if (track.is_confirmed() && track.time_since_update <= 1) {
            DETECTBOX tlwh = track.to_tlwh();
            TrackedObject obj;
            obj.left = static_cast<int>(tlwh(1));
            obj.top = static_cast<int>(tlwh(0));
            obj.right = static_cast<int>(tlwh(1) + tlwh(2));
            obj.bottom = static_cast<int>(tlwh(0) + tlwh(3));
            obj.track_id = track.track_id;
            obj.class_id = track.cls;
            obj.prob = track.conf;
            tracked_objects.push_back(obj);
        }
    }

}

// --- 私有辅助函数 ---

// *** 修正点 2: 使用正确的类型 TRACKER_MATCHD ***
void DeepSortTracker::_match(const DETECTIONS& detections, TRACKER_MATCHD& res) {
    std::vector<int> confirmed_tracks;
    std::vector<int> unconfirmed_tracks;
    std::vector<int> track_indices; // 所有非删除状态轨迹的索引

    for (size_t i = 0; i < tracks_.size(); ++i) {
        if (!tracks_[i].is_deleted()) {
             track_indices.push_back(static_cast<int>(i));
             if (tracks_[i].is_confirmed()) {
                 confirmed_tracks.push_back(static_cast<int>(i));
             } else {
                 unconfirmed_tracks.push_back(static_cast<int>(i));
             }
        }
    }

    // 1. 级联匹配 (Confirmed Tracks vs All Detections)
    TRACKER_MATCHD matcha = linear_assignment::getInstance()->matching_cascade(
        this, &DeepSortTracker::gated_metric,
        this->metric_->mating_threshold,
        this->max_age_,
        this->tracks_,
        detections,
        confirmed_tracks
    );

    // 2. IoU 匹配 (Unconfirmed + Unmatched Confirmed Tracks vs Unmatched Detections)
    std::vector<int> iou_track_candidates = unconfirmed_tracks;
    for (int unmatched_idx : matcha.unmatched_tracks) {
        if (unmatched_idx < 0 || static_cast<size_t>(unmatched_idx) >= tracks_.size()) continue;
        if (tracks_[unmatched_idx].time_since_update == 1) {
            iou_track_candidates.push_back(unmatched_idx);
        }
    }

    TRACKER_MATCHD matchb = linear_assignment::getInstance()->min_cost_matching(
        this, &DeepSortTracker::iou_cost,
        this->max_iou_distance_,
        this->tracks_,
        detections,
        iou_track_candidates,
        matcha.unmatched_detections
    );

    // 3. 合并结果
    res.matches = matcha.matches;
    res.matches.insert(res.matches.end(), matchb.matches.begin(), matchb.matches.end());

    std::vector<int> final_unmatched_tracks;
     for (int unmatched_idx : matcha.unmatched_tracks) {
        if (unmatched_idx < 0 || static_cast<size_t>(unmatched_idx) >= tracks_.size()) continue;
        if (tracks_[unmatched_idx].time_since_update > 1) {
            final_unmatched_tracks.push_back(unmatched_idx);
        }
    }
    final_unmatched_tracks.insert(final_unmatched_tracks.end(),
                                  matchb.unmatched_tracks.begin(),
                                  matchb.unmatched_tracks.end());
    res.unmatched_tracks = final_unmatched_tracks;

    res.unmatched_detections = matchb.unmatched_detections;
}


void DeepSortTracker::_initiate_track(const DETECTION_ROW& detection) {
    KAL_DATA data = kf_->initiate(detection.to_xyah());
    KAL_MEAN mean = data.first;
    KAL_COVA covariance = data.second;
    tracks_.emplace_back(mean, covariance, _next_idx, n_init_, max_age_, detection.feature, -1, 0.0f);
    _next_idx++;
}

void DeepSortTracker::_initiate_track(const DETECTION_ROW& detection, CLSCONF clsConf) {
    KAL_DATA data = kf_->initiate(detection.to_xyah());
    KAL_MEAN mean = data.first;
    KAL_COVA covariance = data.second;
    tracks_.emplace_back(mean, covariance, _next_idx, n_init_, max_age_, detection.feature, clsConf.cls, clsConf.conf);
    _next_idx++;
}


// --- 代价计算函数 ---

DYNAMICM DeepSortTracker::gated_metric(
    std::vector<Track>& tracks_ref, // 使用不同名称避免歧义
    const DETECTIONS& dets,
    const std::vector<int>& track_indices,
    const std::vector<int>& detection_indices)
{
    // *** 修正点 6: 使用 this->feature_dim_ ***
    FEATURESS features(detection_indices.size(), this->feature_dim_);
    int pos = 0;
    for (int i : detection_indices) {
        if (i < 0 || static_cast<size_t>(i) >= dets.size()) continue;
        features.row(pos++) = dets[i].feature;
    }
     if (static_cast<size_t>(pos) != detection_indices.size()) {
        features.conservativeResize(pos, Eigen::NoChange);
     }

    std::vector<int> targets;
    targets.reserve(track_indices.size());
    for (int i : track_indices) {
         if (i < 0 || static_cast<size_t>(i) >= tracks_ref.size()) continue; // 使用 tracks_ref
        targets.push_back(tracks_ref[i].track_id); // 使用 tracks_ref
    }

    DYNAMICM cost_matrix = metric_->distance(features, targets);

    DYNAMICM final_cost = linear_assignment::getInstance()->gate_cost_matrix(
        kf_.get(), cost_matrix, tracks_ref, dets, track_indices, // 使用 tracks_ref
        detection_indices);

    return final_cost;
}

// ... iou_cost 和 iou 函数 (保持不变) ...
DYNAMICM DeepSortTracker::iou_cost(
    std::vector<Track>& tracks_ref, // 使用不同名称避免歧义
    const DETECTIONS& dets,
    const std::vector<int>& track_indices,
    const std::vector<int>& detection_indices)
{
    int rows = static_cast<int>(track_indices.size());
    int cols = static_cast<int>(detection_indices.size());
    DYNAMICM cost_matrix = Eigen::MatrixXf::Zero(rows, cols);

    for (int i = 0; i < rows; i++) {
        int track_idx = track_indices[i];
         if (track_idx < 0 || static_cast<size_t>(track_idx) >= tracks_ref.size()) { // 使用 tracks_ref
             cost_matrix.row(i).fill(INFTY_COST);
             continue;
        }

        if (tracks_ref[track_idx].time_since_update > 1) { // 使用 tracks_ref
            cost_matrix.row(i).fill(INFTY_COST);
            continue;
        }

        DETECTBOX bbox = tracks_ref[track_idx].to_tlwh(); // 使用 tracks_ref

        DETECTBOXSS candidates(detection_indices.size(), 4);
        int valid_candidates = 0;
        for (size_t k = 0; k < detection_indices.size(); ++k) {
             int det_idx = detection_indices[k];
             if (det_idx < 0 || static_cast<size_t>(det_idx) >= dets.size()) continue;
             candidates.row(valid_candidates++) = dets[det_idx].tlwh;
        }
         if (valid_candidates == 0) {
              cost_matrix.row(i).fill(INFTY_COST);
              continue;
         }
         candidates.conservativeResize(valid_candidates, Eigen::NoChange);


        Eigen::VectorXf iou_scores = iou(bbox, candidates);
        cost_matrix.row(i) = (1.0f - iou_scores.array()).matrix().transpose();
    }
    return cost_matrix;
}


Eigen::VectorXf DeepSortTracker::iou(DETECTBOX& bbox, DETECTBOXSS& candidates) {
    float bbox_tl_x = bbox(1);
    float bbox_tl_y = bbox(0);
    float bbox_br_x = bbox(1) + bbox(2);
    float bbox_br_y = bbox(0) + bbox(3);
    float area_bbox = bbox(2) * bbox(3);

    DETECTBOXSS candidates_tl = candidates.leftCols(2);
    DETECTBOXSS candidates_br = candidates.rightCols(2) + candidates_tl;

    int size = static_cast<int>(candidates.rows());
    Eigen::VectorXf res = Eigen::VectorXf::Zero(size);

    for (int i = 0; i < size; i++) {
        float tl_x = std::max(bbox_tl_x, candidates_tl(i, 1));
        float tl_y = std::max(bbox_tl_y, candidates_tl(i, 0));
        float br_x = std::min(bbox_br_x, candidates_br(i, 1));
        float br_y = std::min(bbox_br_y, candidates_br(i, 0));

        float w = std::max(0.0f, br_x - tl_x);
        float h = std::max(0.0f, br_y - tl_y);
        float area_intersection = w * h;

        float area_candidates = candidates(i, 2) * candidates(i, 3);
        float area_union = area_bbox + area_candidates - area_intersection;

        if (area_union > 0) {
            res(i) = area_intersection / area_union;
        } else {
            res(i) = 0.0f;
        }
    }
    return res;
}