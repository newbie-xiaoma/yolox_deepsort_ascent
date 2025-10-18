#include "utils/ascend_runner.h"
#include <iostream>
#include <cstring> // For memcpy

// 简易日志宏, 方便调试
#define LOG_ERROR(fmt, ...) fprintf(stderr, "[ERROR] " fmt "\n", ##__VA_ARGS__)
#define LOG_INFO(fmt, ...)  fprintf(stdout, "[INFO] " fmt "\n", ##__VA_ARGS__)
#define LOG_WARN(fmt, ...)  fprintf(stdout, "[WARN] " fmt "\n", ##__VA_ARGS__) // <--- 确认这一行在这里

// ACL 错误检查宏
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

    if (!setup_model_io()) { // 调用单 I/O 版本 setup
        LOG_ERROR("Failed to set up model I/O buffers.");
        return;
    }

    LOG_INFO("AscendRunner initialized successfully. Model: %s", model_path.c_str());
    is_inited_ = true;
}

AscendRunner::~AscendRunner() {
    deinit();
}

// init_acl (带参数修复警告)
bool AscendRunner::init_acl(int device_id) {
    ACL_CHECK(aclInit(nullptr));
    LOG_INFO("ACL init success.");
    ACL_CHECK(aclrtSetDevice(device_id));
    LOG_INFO("Set device %d success.", device_id); // 添加 device_id
    ACL_CHECK(aclrtCreateContext(&context_, device_id));
    LOG_INFO("Create context success.");
    ACL_CHECK(aclrtCreateStream(&stream_));
    LOG_INFO("Create stream success.");
    return true;
}

// load_model (不变)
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

// setup_model_io (单 I/O 版本)
bool AscendRunner::setup_model_io() {
    input_size_ = aclmdlGetInputSizeByIndex(model_desc_, 0);
    LOG_INFO("Model input size (index 0): %zu bytes", input_size_);

    output_size_ = aclmdlGetOutputSizeByIndex(model_desc_, 0);
    LOG_INFO("Model output size (index 0): %zu bytes", output_size_);
    if (output_size_ == 0 && get_num_model_outputs() > 0) {
        LOG_ERROR("Output size reported by model is zero. Cannot proceed.");
        return false;
    }

    // 分配 Device 内存
    if (input_size_ > 0) { // 仅当大小有效时分配
        ACL_CHECK(aclrtMalloc(&input_buf_, input_size_, ACL_MEM_MALLOC_HUGE_FIRST));
        LOG_INFO("Allocated device input buffer.");
    } else {
        LOG_WARN("Input size is 0, skipping device input buffer allocation (check model/ATC).");
        input_buf_ = nullptr; // 明确设为 nullptr
    }

    ACL_CHECK(aclrtMalloc(&output_buf_, output_size_, ACL_MEM_MALLOC_HUGE_FIRST));
    LOG_INFO("Allocated device output buffer.");

    // 分配 Host 内存
    ACL_CHECK(aclrtMallocHost(&output_host_ptr_, output_size_));
    LOG_INFO("Allocated host output buffer (pinned).");

    // 创建输入 dataset
    input_dataset_ = aclmdlCreateDataset();
    if (!input_dataset_) { LOG_ERROR("Create input dataset failed."); return false; }
    // 注意：即使 input_size_ 为 0，也创建一个 buffer (size 为 0)，以满足 API 要求
    aclDataBuffer* input_data_buf = aclCreateDataBuffer(input_buf_, input_size_);
    if (!input_data_buf) { LOG_ERROR("Create input data buffer failed."); return false; }
    ACL_CHECK(aclmdlAddDatasetBuffer(input_dataset_, input_data_buf));

    // 创建输出 dataset
    output_dataset_ = aclmdlCreateDataset();
    if (!output_dataset_) { LOG_ERROR("Create output dataset failed."); return false; }
    aclDataBuffer* output_data_buf = aclCreateDataBuffer(output_buf_, output_size_);
    if (!output_data_buf) { LOG_ERROR("Create output data buffer failed."); return false; }
    ACL_CHECK(aclmdlAddDatasetBuffer(output_dataset_, output_data_buf));

    return true;
}

// run (单 I/O 版本)
bool AscendRunner::run(const void* input_data, size_t input_size, std::vector<float>& output_data) {
    if (!is_inited_) {
        LOG_ERROR("Runner is not initialized.");
        return false;
    }
    // 检查输入大小是否与模型（或分配的缓冲区）匹配
    // 如果 input_size_ 为 0 (例如动态输入)，则跳过大小检查
    if (input_size_ > 0 && input_size != input_size_) {
        // 允许输入小于缓冲区大小，但不允许大于
        if (input_size > input_size_) {
            LOG_ERROR("Input data size (%zu) exceeds allocated buffer size (%zu).", input_size, input_size_);
            return false;
        } else {
             LOG_WARN("Input data size (%zu) is less than model expected size (%zu). Ensure this is intended.", input_size, input_size_);
             // 如果需要，这里可能需要更新 input_dataset_ 中 buffer 的实际大小
             // aclUpdateDataBuffer(...) 但对于简单情况可能不需要
        }
    }
     if (input_size == 0 && input_size_ != 0) { // 输入为0但模型需要输入
        LOG_ERROR("Input data size is zero, but model expects %zu bytes.", input_size_);
        return false;
    }
    // 如果两者都为0，则允许（例如某些特殊模型）


    // 1. 拷贝数据: Host -> Device (仅当有输入缓冲区时)
    if (input_buf_ && input_size > 0) {
        ACL_CHECK(aclrtMemcpy(input_buf_, input_size, input_data, input_size, ACL_MEMCPY_HOST_TO_DEVICE));
        LOG_INFO("H2D copy success (%zu bytes).", input_size);
    } else if (input_size > 0 && !input_buf_) {
         LOG_ERROR("Input data provided but no device input buffer allocated.");
         return false;
    } else {
         LOG_INFO("Skipping H2D copy (input size is 0 or no input buffer).");
    }


    // 2. 执行模型 (同步)
    ACL_CHECK(aclmdlExecute(model_id_, input_dataset_, output_dataset_));
    LOG_INFO("Model execute success.");

    // 3. 拷贝数据: Device -> Host
    ACL_CHECK(aclrtMemcpy(output_host_ptr_, output_size_, output_buf_, output_size_, ACL_MEMCPY_DEVICE_TO_HOST));
    LOG_INFO("D2H copy success (%zu bytes).", output_size_);

    // 4. 将 Pinned Host Memory 上的数据拷贝到 std::vector
    size_t float_count = output_size_ / sizeof(float);
    if (output_size_ % sizeof(float) != 0) {
         LOG_WARN("Output size (%zu) is not perfectly divisible by sizeof(float). Truncating.", output_size_);
         float_count = output_size_ / sizeof(float); // 截断
    }
    output_data.resize(float_count);
    memcpy(output_data.data(), output_host_ptr_, float_count * sizeof(float));
    LOG_INFO("Output copied to vector. Float count: %zu", float_count);

    return true;
}

// deinit (单 I/O 版本)
void AscendRunner::deinit() {
    if (!is_inited_) return;
    LOG_INFO("Deinitializing AscendRunner...");

    if (output_host_ptr_) { aclrtFreeHost(output_host_ptr_); output_host_ptr_ = nullptr; }
    if (output_buf_) { aclrtFree(output_buf_); output_buf_ = nullptr; }
    if (input_buf_) { aclrtFree(input_buf_); input_buf_ = nullptr; } // 释放输入缓冲区

    // 安全地销毁 dataset 和 buffer
    if (input_dataset_) {
        aclDataBuffer* buf = aclmdlGetDatasetBuffer(input_dataset_, 0); // 假设只有一个 buffer
        aclmdlDestroyDataset(input_dataset_); input_dataset_ = nullptr;
        if (buf) aclDestroyDataBuffer(buf);
    }
    if (output_dataset_) {
        aclDataBuffer* buf = aclmdlGetDatasetBuffer(output_dataset_, 0); // 假设只有一个 buffer
        aclmdlDestroyDataset(output_dataset_); output_dataset_ = nullptr;
        if (buf) aclDestroyDataBuffer(buf);
    }

    if (model_desc_) { aclmdlDestroyDesc(model_desc_); model_desc_ = nullptr; }
    if (model_id_ > 0) { aclmdlUnload(model_id_); model_id_ = 0; }

    if (stream_) { aclrtDestroyStream(stream_); stream_ = nullptr; }
    if (context_) { aclrtDestroyContext(context_); context_ = nullptr; }
    if (device_id_ >= 0) { aclrtResetDevice(device_id_); device_id_ = -1; }
    aclFinalize();
    LOG_INFO("AscendRunner deinitialized.");

    is_inited_ = false;
}


// --- Getter 函数实现 ---
size_t AscendRunner::get_num_model_inputs() const {
    if (!is_inited_ || !model_desc_) return 0;
    return aclmdlGetNumInputs(model_desc_);
}

size_t AscendRunner::get_num_model_outputs() const {
     if (!is_inited_ || !model_desc_) return 0;
    return aclmdlGetNumOutputs(model_desc_);
}

size_t AscendRunner::get_model_input_size_bytes(size_t index) const {
    if (!is_inited_ || !model_desc_ || index >= get_num_model_inputs()) return 0;
    return aclmdlGetInputSizeByIndex(model_desc_, index);
}

size_t AscendRunner::get_model_output_size_bytes(size_t index) const {
     if (!is_inited_ || !model_desc_ || index >= get_num_model_outputs()) return 0;
    return aclmdlGetOutputSizeByIndex(model_desc_, index);
}

size_t AscendRunner::get_output_size() const {
    return output_size_; // 返回成员变量
}