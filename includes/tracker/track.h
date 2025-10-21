#pragma once

#include "../common/package.h" // 包含 KAL_MEAN, KAL_COVA, FEATURE, FEATURESS, DETECTION_ROW, DETECTBOX, CLSCONF 等定义
#include "../utils/kalman_filter.h" // 包含 MyKalmanFilter 类的定义

/**
 * @brief 表示单个跟踪目标的类.
 */
class Track {
public:
    // 定义轨迹的状态
    enum class TrackState {
        Tentative = 1, // 暂定状态：刚创建，需要连续几帧匹配才能确认
        Confirmed = 2, // 确认状态：稳定的跟踪目标
        Deleted = 3    // 删除状态：长时间未匹配，将被移除
    };

    /**
     * @brief 构造函数 (不带类别信息).
     * @param mean 初始卡尔曼状态均值.
     * @param covariance 初始卡尔曼状态协方差.
     * @param track_id 分配的唯一轨迹 ID.
     * @param n_init 确认轨迹所需的连续命中次数.
     * @param max_age 轨迹标记为丢失后还能存活的最大帧数.
     * @param feature 初始的 ReID 特征向量.
     */
    Track(KAL_MEAN &mean, KAL_COVA &covariance, int track_id, int n_init, int max_age, const FEATURE &feature);

    /**
     * @brief 构造函数 (带类别信息).
     * @param mean 初始卡尔曼状态均值.
     * @param covariance 初始卡尔曼状态协方差.
     * @param track_id 分配的唯一轨迹 ID.
     * @param n_init 确认轨迹所需的连续命中次数.
     * @param max_age 轨迹标记为丢失后还能存活的最大帧数.
     * @param feature 初始的 ReID 特征向量.
     * @param cls 初始的类别 ID.
     * @param conf 初始的置信度.
     */
    Track(KAL_MEAN &mean, KAL_COVA &covariance, int track_id, int n_init, int max_age, const FEATURE &feature, int cls, float conf);

    /**
     * @brief 使用卡尔曼滤波器预测轨迹的下一状态.
     * @param kf 卡尔曼滤波器实例.
     */
    void predict(MyKalmanFilter *kf); // 注意: 示例代码拼写为 predit, 这里保持一致

    /**
     * @brief 使用匹配到的检测框更新轨迹状态.
     * @param kf 卡尔曼滤波器实例.
     * @param detection 匹配到的检测结果 (包含边界框和特征).
     */
    void update(MyKalmanFilter * const kf, const DETECTION_ROW &detection);

    /**
     * @brief 使用匹配到的检测框和类别信息更新轨迹状态.
     * @param kf 卡尔曼滤波器实例.
     * @param detection 匹配到的检测结果 (包含边界框和特征).
     * @param pair_det 匹配到的检测结果的类别和置信度.
     */
    void update(MyKalmanFilter * const kf, const DETECTION_ROW &detection, CLSCONF pair_det);

    /**
     * @brief 标记轨迹在本帧未匹配到.
     * 根据状态和 time_since_update 更新轨迹状态 (可能变为 Deleted).
     */
    void mark_missed();

    /**
     * @brief 检查轨迹是否处于确认状态.
     */
    bool is_confirmed() const;

    /**
     * @brief 检查轨迹是否处于删除状态.
     */
    bool is_deleted() const;

    /**
     * @brief 检查轨迹是否处于暂定状态.
     */
    bool is_tentative() const;

    /**
     * @brief 将卡尔曼状态均值转换为 [t, l, w, h] 格式的边界框.
     * @return 返回 DETECTBOX 格式的边界框.
     */
    DETECTBOX to_tlwh() const;

    // --- 公有成员变量 (根据 track.cpp 的访问方式设定为 public) ---
    // (通常建议设为 private 或 protected，通过 getter 访问，但这里遵循示例)
    KAL_MEAN mean;           // 卡尔曼状态均值 [cx, cy, a, h, vx, vy, va, vh]
    KAL_COVA covariance;     // 卡尔曼状态协方差 (8x8)
    int track_id;          // 唯一轨迹 ID
    int hits;              // 连续匹配到的次数
    int age;               // 轨迹存在的总帧数
    int time_since_update; // 最后一次更新距今的帧数
    TrackState state;        // 轨迹状态 (Tentative, Confirmed, Deleted)
    FEATURESS features;      // 特征库 (存储历史特征向量)
    int cls;               // 关联的类别 ID (可选)
    float conf;            // 关联的置信度 (可选)

private:
    /**
     * @brief 向特征库中添加一个新的特征向量.
     * (这个方法在示例 track.cpp 中被调用, 设为 private 辅助函数)
     * @param f 要添加的特征向量.
     */
    void featuresAppendOne(const FEATURE &f);

    // --- 私有成员变量 ---
    int _n_init;           // 确认轨迹所需的命中数阈值
    int _max_age;          // 最大允许丢失的帧数
};