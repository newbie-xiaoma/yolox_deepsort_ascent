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

    // 'detections' (来自 YOLOX) 是 std::vector<Detection>
    // 'current_detections' 只是一个拷贝
    std::vector<Detection> current_detections = detections;
    std::vector<FEATURE> features;
    
    // --- 1. 提取 ReID 特征 ---
    bool features_extracted = !current_detections.empty() && reid_extractor_->extract_features(frame, current_detections, features);

    // --- 2. 将 std::vector<Detection> 转换为内部用的 DETECTIONS ---
    // (注意: 这一步丢失了 class_id，我们必须在后面引用 current_detections)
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

    // --- 3. 预测所有轨迹 ---
    for (auto& track : tracks_) {
        track.predict(kf_.get());
    }

    // --- 4. 匹配 ---
    TRACKER_MATCHD match_result;
    _match(detection_rows, match_result);

    // --- 5. 更新匹配到的轨迹 ---
    for (const auto& match : match_result.matches) {
        int track_idx = match.first;
        int det_idx = match.second;

        // ==================================================================
        // *** 修正 1: 使用正确的 update 重载来传递类别信息 ***
        // 
        // 匹配 `Track::update(kf, detection_row, clsconf)`
        // 我们从 'current_detections' (原始输入) 中获取 class_id
        int class_id = current_detections[det_idx].class_id;
        float confidence = detection_rows[det_idx].confidence;
        CLSCONF cls = { class_id, confidence };

        // 调用更新了类别信息的 update
        tracks_[track_idx].update(kf_.get(), detection_rows[det_idx], cls);
        // ==================================================================
    }

    // --- 6. 更新未匹配的轨迹 (标记为丢失) ---
    for (const auto& track_idx : match_result.unmatched_tracks) {
        tracks_[track_idx].mark_missed();
    }

    // --- 7. 为未匹配的检测创建新轨迹 ---
    for (const auto& det_idx : match_result.unmatched_detections) {
        
        // ==================================================================
        // *** 修正 2: 在创建新轨迹时传递正确的 class_id ***
        // 
        // 修复了原来硬编码 class_id = -1 的 bug
        // 我们从 'current_detections' (原始输入) 中获取 class_id
        int class_id = current_detections[det_idx].class_id;
        float confidence = detection_rows[det_idx].confidence;
        CLSCONF cls = { class_id, confidence };
        
        _initiate_track(detection_rows[det_idx], cls);
        // ==================================================================
    }

    // --- 8. 移除已删除的轨迹 ---
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [](const Track& t){ return t.is_deleted(); }), tracks_.end());

    // --- 9. 更新特征库 ---
    std::vector<TRACKER_DATA> tid_feats;
    std::vector<int> active_track_ids;
    for (const auto& track : tracks_) {
        if (track.is_confirmed()) {
            tid_feats.push_back({track.track_id, track.features});
            active_track_ids.push_back(track.track_id);
        }
    }
    metric_->partial_fit(tid_feats, active_track_ids);

    // --- 10. 填充最终输出 (tracked_objects) ---
    tracked_objects.clear();

    // (调试日志)
    // if (!tracks_.empty()) {
    //     std::cout << "  [Debug Tracker] 开始填充 tracked_objects。当前共有 " << tracks_.size() << " 个轨迹。" << std::endl;
    // }

    for (const auto& track : tracks_) {
        // (调试日志)
        // std::cout << "    [Debug Track ID: " << track.track_id << "] "
        //           << "状态: " << static_cast<int>(track.state) 
        //           << ", is_deleted(): " << (track.is_deleted() ? "true" : "false")
        //           << ", time_since_update: " << track.time_since_update
        //           << std::endl;
        
        // (保持不变：输出确认的或暂定的、且刚刚更新的轨迹)
        if ( !track.is_deleted() && track.time_since_update == 0) {
            
            // (调试日志)
            // std::cout << "      >> 符合条件! 添加到 tracked_objects." << std::endl;
            
            TrackedObject obj;
            DETECTBOX tlwh_box = track.to_tlwh();
            obj.left = static_cast<int>(tlwh_box(0));
            obj.top = static_cast<int>(tlwh_box(1));
            obj.right = static_cast<int>(tlwh_box(0) + tlwh_box(2));
            obj.bottom = static_cast<int>(tlwh_box(1) + tlwh_box(3));
            obj.track_id = track.track_id;
            
            // *** 这里的 track.cls 现在是正确的 (来自修正 1 和 2) ***
            obj.class_id = track.cls;
            obj.prob = track.conf;
            
            tracked_objects.push_back(obj);
        }
    }
}

void DeepSortTracker::_match(const DETECTIONS& detections, TRACKER_MATCHD& res) {
    
    // --- 1. Get all detections ---
    std::vector<int> detection_indices; 
    for(size_t i = 0; i < detections.size(); ++i) { 
        detection_indices.push_back(static_cast<int>(i)); 
    }

    // --- 2. Split tracks into Confirmed and Tentative ---
    std::vector<int> confirmed_track_indices;
    std::vector<int> tentative_track_indices;
    for(size_t i = 0; i < tracks_.size(); ++i) { 
        if (tracks_[i].is_deleted()) continue;
        
        if (tracks_[i].is_confirmed()) {
            confirmed_track_indices.push_back(static_cast<int>(i));
        } else { // is_tentative()
            tentative_track_indices.push_back(static_cast<int>(i));
        }
    }

    // Get linear_assignment instance
    linear_assignment* la = linear_assignment::getInstance();
    
    // --- 3. First Match: Cascade (ReID + KF) for Confirmed tracks ---
    // (我们使用 matching_cascade，它会按轨迹年龄(age)进行级联匹配)
    TRACKER_MATCHD cascade_results;
    if (!confirmed_track_indices.empty() && !detection_indices.empty()) {
        cascade_results = la->matching_cascade(
            this,
            &DeepSortTracker::gated_metric, // Use gated_metric (ReID + KF)
            max_cosine_distance_,
            max_age_,                       // cascade_depth (使用 max_age 作为级联深度)
            tracks_,
            detections,
            confirmed_track_indices,        // 只匹配 confirmed 轨迹
            detection_indices             // 匹配所有 detections
        );
    } else {
        // 如果没有 confirmed 轨迹，则它们都“未匹配”
        cascade_results.unmatched_tracks = confirmed_track_indices;
        cascade_results.unmatched_detections = detection_indices;
    }

    // --- 4. 准备 IOU 匹配 ---
    // IOU 匹配的轨迹 = 所有未匹配的 Confirmed 轨迹 + 所有 Tentative 轨迹
    std::vector<int> iou_track_indices = cascade_results.unmatched_tracks;
    iou_track_indices.insert(iou_track_indices.end(), 
                             tentative_track_indices.begin(), 
                             tentative_track_indices.end());
    
    // IOU 匹配的检测 = 上一步级联匹配剩下的检测
    std::vector<int> remaining_detection_indices = cascade_results.unmatched_detections;

    // --- 5. Second Match: IOU for Tentative tracks and Unmatched Confirmed ---
    TRACKER_MATCHD iou_results;
    if (!iou_track_indices.empty() && !remaining_detection_indices.empty()) {
        
        iou_results = la->min_cost_matching(
            this,
            &DeepSortTracker::iou_cost,     // 只使用 IOU cost
            max_iou_distance_,
            tracks_,
            detections,
            iou_track_indices,              // (Unmatched Confirmed + All Tentative)
            remaining_detection_indices   // (Detections left over from cascade)
        );
    } else {
        // 如果没有轨迹或检测进行 IOU 匹配
        iou_results.unmatched_tracks = iou_track_indices;
        iou_results.unmatched_detections = remaining_detection_indices;
    }

    // --- 6. 组合最终结果 ---
    // 匹配 = 级联匹配成功的 + IOU 匹配成功的
    res.matches = cascade_results.matches;
    res.matches.insert(res.matches.end(), iou_results.matches.begin(), iou_results.matches.end());
    
    // 未匹配轨迹 = IOU 匹配后仍然未匹配的
    res.unmatched_tracks = iou_results.unmatched_tracks;
    
    // 未匹配检测 = IOU 匹配后仍然未匹配的
    res.unmatched_detections = iou_results.unmatched_detections;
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
                tracks[track_indices[r]].mean, tracks[track_indices[r]].covariance, measurement,false);
            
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
            // 不使用外观匹配
             float cost = (target_idx != -1 && c < cost_matrix.rows() && target_idx < cost_matrix.cols()) ? cost_matrix(c, target_idx) : max_cosine_distance_ + 0.1f;
             if (cost > max_cosine_distance_) {
                  final_cost_matrix(r, c) = kMaxCost;
                  continue;
             }
            // *** 修正：强制 cost 为 0.0，只依赖运动门控 ***
            // float cost = 0.0f;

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

