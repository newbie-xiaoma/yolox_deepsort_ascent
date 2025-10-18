#pragma once

#include <string>
#include <vector>
#include <memory>
#include <map>
#include "acl/acl.h"
#include "acl/acl_mdl.h"

/**
 * @brief 封装一个输入/输出缓冲区的结构体
 */
struct AscendBuffer {
    void* device_ptr = nullptr; // Device 内存
    void* host_ptr = nullptr;   // Host 内存 (Pinned)
    size_t size = 0;
};

/**
 * @brief 通用的昇腾模型推理封装类 (支持多I/O)
 */
class AscendRunner {
public:
    AscendRunner(const std::string& model_path, int device_id = 0);
    ~AscendRunner();

    bool is_inited() const { return is_inited_; }

    /**
     * @brief [核心] 执行同步推理
     * @param inputs map<size_t, AscendBuffer>, key 是输入索引, value 是数据
     * @param outputs map<size_t, AscendBuffer>, key 是输出索引, value 是用于接收数据的缓冲区
     * @return true 如果推理成功, 否则 false
     */
    bool run(const std::map<size_t, AscendBuffer>& inputs,
             std::map<size_t, AscendBuffer>& outputs);

    // --- Helper functions to get model info ---
    size_t get_num_inputs() const { return num_inputs_; }
    size_t get_num_outputs() const { return num_outputs_; }
    size_t get_input_size(size_t index) const;
    size_t get_output_size(size_t index) const;

    /**
     * @brief 准备输入缓冲区
     * (Host -> Device 拷贝将在 run() 中执行)
     */
    bool setup_input_buffers(std::map<size_t, AscendBuffer>& inputs) const;
    
    /**
     * @brief 准备输出缓冲区
     * (Device -> Host 拷贝将在 run() 中执行)
     */
    bool setup_output_buffers(std::map<size_t, AscendBuffer>& outputs) const;


private:
    bool init_acl(int device_id);
    bool load_model(const std::string& model_path);
    bool setup_model_io(); // 这个函数现在只获取信息
    void deinit();
    void destroy_buffer_map(std::map<size_t, AscendBuffer>& buffers) const;


    // ACL
    int32_t device_id_ = 0;
    aclrtContext context_ = nullptr;
    aclrtStream stream_ = nullptr;
    uint32_t model_id_ = 0;
    aclmdlDesc* model_desc_ = nullptr;

    // 模型 I/O
    aclmdlDataset* input_dataset_ = nullptr;
    aclmdlDataset* output_dataset_ = nullptr;

    size_t num_inputs_ = 0;
    size_t num_outputs_ = 0;
    std::vector<size_t> input_sizes_;
    std::vector<size_t> output_sizes_;

    bool is_inited_ = false;
};