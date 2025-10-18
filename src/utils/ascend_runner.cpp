#include "utils/ascend_runner.h"
#include <iostream>

// ... (日志和 ACL_CHECK 宏保持不变) ...
#define LOG_ERROR(fmt, ...) fprintf(stderr, "[ERROR] " fmt "\n", ##__VA_ARGS__)
#define LOG_INFO(fmt, ...)  fprintf(stdout, "[INFO] " fmt "\n", ##__VA_ARGS__)
#define ACL_CHECK(ret) \
    do { \
        if (ret != ACL_SUCCESS) { \
            LOG_ERROR("ACL Error: %d at %s:%d", ret, __FILE__, __LINE__); \
            return false; \
        } \
    } while (0)


AscendRunner::AscendRunner(const std::string& model_path, int device_id) 
    : device_id_(device_id) {
    
    if (!init_acl(device_id)) {
        LOG_ERROR("Failed to initialize ACL.");
        return;
    }

    if (!load_model(model_path)) {
        LOG_ERROR("Failed to load model %s", model_path.c_str());
        return;
    }

    if (!setup_model_io()) {
        LOG_ERROR("Failed to set up model I/O info.");
        return;
    }

    LOG_INFO("AscendRunner initialized successfully. Model: %s", model_path.c_str());
    is_inited_ = true;
}

AscendRunner::~AscendRunner() {
    deinit();
}

// ... init_acl 和 load_model 保持不变 ...
bool AscendRunner::init_acl(int device_id) {
    ACL_CHECK(aclInit(nullptr));
    LOG_INFO("ACL init success.");
    ACL_CHECK(aclrtSetDevice(device_id));
    LOG_INFO("Set device %d success.", device_id);
    ACL_CHECK(aclrtCreateContext(&context_, device_id));
    LOG_INFO("Create context success.");
    ACL_CHECK(aclrtCreateStream(&stream_));
    LOG_INFO("Create stream success.");
    return true;
}

bool AscendRunner::load_model(const std::string& model_path) {
    ACL_CHECK(aclmdlLoadFromFile(model_path.c_str(), &model_id_));
    LOG_INFO("Load model %s success. Model ID: %u", model_path.c_str(), model_id_);
    model_desc_ = aclmdlCreateDesc();
    if (model_desc_ == nullptr) {
        LOG_ERROR("Failed to create model description.");
        return false;
    }
    ACL_CHECK(aclmdlGetDesc(model_desc_, model_id_));
    LOG_INFO("Get model description success.");
    return true;
}


// [修改] setup_model_io
bool AscendRunner::setup_model_io() {
    num_inputs_ = aclmdlGetNumInputs(model_desc_);
    num_outputs_ = aclmdlGetNumOutputs(model_desc_);

    LOG_INFO("Model has %zu inputs and %zu outputs.", num_inputs_, num_outputs_);

    for (size_t i = 0; i < num_inputs_; ++i) {
        size_t size = aclmdlGetInputSizeByIndex(model_desc_, i);
        input_sizes_.push_back(size);
        LOG_INFO("Input %zu size: %zu bytes", i, size);
    }

    for (size_t i = 0; i < num_outputs_; ++i) {
        size_t size = aclmdlGetOutputSizeByIndex(model_desc_, i);
        output_sizes_.push_back(size);
        LOG_INFO("Output %zu size: %zu bytes", i, size);
    }

    // 创建空的 dataset
    input_dataset_ = aclmdlCreateDataset();
    output_dataset_ = aclmdlCreateDataset();
    if (!input_dataset_ || !output_dataset_) {
        LOG_ERROR("Failed to create datasets.");
        return false;
    }
    
    return true;
}

// [新增] 帮助函数
size_t AscendRunner::get_input_size(size_t index) const {
    if (index >= input_sizes_.size()) return 0;
    return input_sizes_[index];
}

size_t AscendRunner::get_output_size(size_t index) const {
    if (index >= output_sizes_.size()) return 0;
    return output_sizes_[index];
}

// [新增] 销毁缓冲区
void AscendRunner::destroy_buffer_map(std::map<size_t, AscendBuffer>& buffers) const {
    for (auto& pair : buffers) {
        if (pair.second.device_ptr) aclrtFree(pair.second.device_ptr);
        if (pair.second.host_ptr) aclrtFreeHost(pair.second.host_ptr);
    }
    buffers.clear();
}

// [新增] setup_input_buffers
bool AscendRunner::setup_input_buffers(std::map<size_t, AscendBuffer>& inputs) const {
    for (size_t i = 0; i < num_inputs_; ++i) {
        AscendBuffer buffer;
        buffer.size = input_sizes_[i];
        // 分配 Device 内存
        ACL_CHECK(aclrtMalloc(&buffer.device_ptr, buffer.size, ACL_MEM_MALLOC_HUGE_FIRST));
        // 不分配 Host 内存, 因为 Host 数据是外部传入的
        inputs[i] = buffer;
    }
    return true;
}

// [新增] setup_output_buffers
bool AscendRunner::setup_output_buffers(std::map<size_t, AscendBuffer>& outputs) const {
    for (size_t i = 0; i < num_outputs_; ++i) {
        AscendBuffer buffer;
        buffer.size = output_sizes_[i];
        // 分配 Device 内存
        ACL_CHECK(aclrtMalloc(&buffer.device_ptr, buffer.size, ACL_MEM_MALLOC_HUGE_FIRST));
        // 分配 Host 内存 (Pinned)
        ACL_CHECK(aclrtMallocHost(&buffer.host_ptr, buffer.size));
        outputs[i] = buffer;
    }
    return true;
}


// [修改] run
bool AscendRunner::run(const std::map<size_t, AscendBuffer>& inputs,
                     std::map<size_t, AscendBuffer>& outputs) {
    if (!is_inited_) {
        LOG_ERROR("Runner is not initialized.");
        return false;
    }

    // 1. [修复] 清空 input dataset (兼容旧版本)
    // 销毁 dataset 中上一轮的所有 data buffers
    for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(input_dataset_); ++i) {
        auto data_buf = aclmdlGetDatasetBuffer(input_dataset_, i);
        // 销毁 buffer, 这会自动将其从 dataset 中移除
        aclDestroyDataBuffer(data_buf);
    }
    // aclmdlClearDataset(input_dataset_); // <-- 替换这一行

    // 重新为 input_dataset_ 添加 buffer
    for (size_t i = 0; i < num_inputs_; ++i) {
        const auto& buffer = inputs.at(i);
        // H2D 拷贝
        ACL_CHECK(aclrtMemcpy(buffer.device_ptr, buffer.size, buffer.host_ptr, buffer.size, ACL_MEMCPY_HOST_TO_DEVICE));
        LOG_INFO("H2D copy for input %zu success.", i);
        // 添加到 dataset
        auto data_buf = aclCreateDataBuffer(buffer.device_ptr, buffer.size);
        ACL_CHECK(aclmdlAddDatasetBuffer(input_dataset_, data_buf));
    }

    // 2. [修复] 清空 output dataset (兼容旧版本)
    // 销毁 dataset 中上一轮的所有 data buffers
    for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(output_dataset_); ++i) {
        auto data_buf = aclmdlGetDatasetBuffer(output_dataset_, i);
        aclDestroyDataBuffer(data_buf);
    }
    // aclmdlClearDataset(output_dataset_); // <-- 替换这一行

    // 重新为 output_dataset_ 添加 buffer
    for (size_t i = 0; i < num_outputs_; ++i) {
        const auto& buffer = outputs.at(i);
        // 添加到 dataset
        auto data_buf = aclCreateDataBuffer(buffer.device_ptr, buffer.size);
        ACL_CHECK(aclmdlAddDatasetBuffer(output_dataset_, data_buf));
    }

    // 3. 执行模型 (同步)
    ACL_CHECK(aclmdlExecute(model_id_, input_dataset_, output_dataset_));
    LOG_INFO("Model execute success.");

    // 4. D2H 拷贝
    for (size_t i = 0; i < num_outputs_; ++i) {
        const auto& buffer = outputs.at(i);
        ACL_CHECK(aclrtMemcpy(buffer.host_ptr, buffer.size, buffer.device_ptr, buffer.size, ACL_MEMCPY_DEVICE_TO_HOST));
        LOG_INFO("D2H copy for output %zu success.", i);
    }
    
    // 5. [修改] 释放 databuffer 的逻辑已经移到函数开头, 这里不再需要
    
    return true;
}

// [修改] deinit
void AscendRunner::deinit() {
    if (!is_inited_) return;
    LOG_INFO("Deinitializing AscendRunner...");

    // 注意: AscendRunner 不再拥有 buffers,
    // buffers 的生命周期由 YoloxDetector 管理。
    
    if (input_dataset_) aclmdlDestroyDataset(input_dataset_);
    if (output_dataset_) aclmdlDestroyDataset(output_dataset_);

    if (model_desc_) aclmdlDestroyDesc(model_desc_);
    if (model_id_ > 0) aclmdlUnload(model_id_);
    
    if (stream_) aclrtDestroyStream(stream_);
    if (context_) aclrtDestroyContext(context_);
    aclrtResetDevice(device_id_);
    aclFinalize();
    LOG_INFO("AscendRunner deinitialized.");

    is_inited_ = false;
}