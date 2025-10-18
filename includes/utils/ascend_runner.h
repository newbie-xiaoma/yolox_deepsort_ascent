#pragma once

#include <string>
#include <vector>
#include <memory>
// #include <map> // 不需要 map
#include "acl/acl.h"
#include "acl/acl_mdl.h"

// AscendBuffer 结构体不再需要

/**
 * @brief 通用的昇腾模型推理封装类 (单输入单输出)
 */
class AscendRunner {
public:
    AscendRunner(const std::string& model_path, int device_id = 0);
    ~AscendRunner();

    bool is_inited() const { return is_inited_; }

    /**
     * @brief 执行同步推理 (单输入单输出)
     * @param input_data 指向准备好的输入数据 (Host 内存)
     * @param input_size 输入数据的总字节大小
     * @param output_data 用于接收推理结果的 vector (Host 内存, float)
     * @return true 如果推理成功, 否则 false
     */
    bool run(const void* input_data, size_t input_size, std::vector<float>& output_data); // 单 I/O 版本

    // --- 公共 Getter 函数 ---
    size_t get_num_model_inputs() const;
    size_t get_num_model_outputs() const;
    size_t get_model_input_size_bytes(size_t index = 0) const;
    size_t get_model_output_size_bytes(size_t index = 0) const;

    // 获取第一个（也是唯一一个）输出的大小 (字节)
    size_t get_output_size() const; // 不带参数

private:
    bool init_acl(int device_id);
    bool load_model(const std::string& model_path);
    bool setup_model_io(); // 分配单 I/O 缓冲区
    void deinit();

    // ACL
    int32_t device_id_ = 0;
    aclrtContext context_ = nullptr;
    aclrtStream stream_ = nullptr;
    uint32_t model_id_ = 0;
    aclmdlDesc* model_desc_ = nullptr; // 保持 private

    // 模型 I/O (单 I/O)
    aclmdlDataset* input_dataset_ = nullptr;
    aclmdlDataset* output_dataset_ = nullptr;
    void* input_buf_ = nullptr;
    void* output_buf_ = nullptr;
    void* output_host_ptr_ = nullptr;

    size_t input_size_ = 0;  // 第一个输入的大小 (字节)
    size_t output_size_ = 0; // 第一个输出的大小 (字节)

    bool is_inited_ = false;

    // friend class YoloxDetector; // 移除友元
};