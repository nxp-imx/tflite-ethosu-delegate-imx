/*
 * Copyright 2025 NXP
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "ethosu_regor_converter.h"
#include "ethosu_delegate_utils.h"

#include <cstring>
#include <sstream>

namespace tflite {
namespace ethosu {

RegorConverter::RegorConverter() : initialized_(false), context_(0) {
    // Constructor - initialization is deferred to first use
}

RegorConverter::~RegorConverter() {
    if (initialized_) {
        regor_destroy(context_);
        context_ = 0;
        initialized_ = false;
    }
}

RegorConverter *RegorConverter::GetSingleton() {
    static RegorConverter singleton;
    return &singleton;
}

bool RegorConverter::Initialize() {
    if (initialized_) {
        return true;
    }

    // Create regor context for Ethos-U65 (for i.MX93)
    int result = regor_create(&context_, REGOR_ARCH_ETHOSU65);
    if (result != 1) {
        last_error_ = "Failed to create regor context for Ethos-U65";
        return false;
    }

    // Set system configuration
    std::string sys_config = BuildSystemConfig();
    result = regor_set_system_config(context_, sys_config.c_str(), sys_config.size());
    if (result != 1) {
        last_error_ = "Failed to set system config";
        regor_destroy(context_);
        context_ = 0;
        return false;
    }

    // Set compiler options
    std::string compiler_opts = BuildCompilerOptions();
    result = regor_set_compiler_options(context_, compiler_opts.c_str(), compiler_opts.size());
    if (result != 1) {
        last_error_ = "Failed to set compiler options";
        regor_destroy(context_);
        context_ = 0;
        return false;
    }

    initialized_ = true;
    return true;
}

std::string RegorConverter::BuildSystemConfig() const {
    std::string config = R"(
[architecture]
macs=256
cores=1

[vela]
system_config_name=Ethos_U65_High_End
memory_mode_name=Dedicated_Sram_384KB

; System Configuration for Ethos-U65 High-End: SRAM (16 GB/s) and DRAM (3.75 GB/s)
[System_Config.Ethos_U65_High_End]
core_clock=1e9
axi0_port=Sram
axi1_port=Dram
Sram_clock_scale=1.0
Sram_burst_length=32
Sram_read_latency=32
Sram_write_latency=32
Sram_max_reads=16
Sram_max_writes=16
Dram_clock_scale=0.234375
Dram_burst_length=128
Dram_read_latency=500
Dram_write_latency=250
Dram_max_reads=24
Dram_max_writes=12

; Memory Mode: Dedicated SRAM 384KB - SRAM (384KB) is only for use by Ethos-U
; Non-SRAM memory is assumed to be read-writeable
[Memory_Mode.Dedicated_Sram_384KB]
const_mem_area=Axi1
arena_mem_area=Axi1
cache_mem_area=Axi0
arena_cache_size=393216
)";
    return config;
}

std::string RegorConverter::BuildCompilerOptions() const {
    std::string opts = R"(
[compiler]
output_format=TFLite
cop_format=COP1

[scheduler]
optimize=Performance
arena_size_limit=393216
cpu_tensor_alignment=16
)";
    return opts;
}

std::unique_ptr<ModelT> RegorConverter::convert(TfLiteContext* context,
                                                 const TfLiteDelegateParams* params) {
    // Use the existing PrepareModel function to create ModelT from TFLite context
    auto model = PrepareModel(context, params);
    if (!model) {
        last_error_ = "Failed to prepare model from context";
        return nullptr;
    }

    return convert(model.get());
}

std::unique_ptr<ModelT> RegorConverter::convert(ModelT* model) {
    if (!model) {
        last_error_ = "Null model pointer";
        return nullptr;
    }

    if (!initialized_) {
        if (!Initialize()) {
            return nullptr;
        }
    }

    // Pack model into FlatBuffer
    flatbuffers::FlatBufferBuilder fbb;
    flatbuffers::Offset<tflite::Model> root = tflite::Model::Pack(fbb, model);
    tflite::FinishModelBuffer(fbb, root);
    uint32_t size = fbb.GetSize();
    const uint8_t* buff = fbb.GetBufferPointer();

    // Clear output buffer
    output_buffer_.clear();

    // Set callback argument
    int result = regor_set_callback_arg(context_, this);
    if (result != 1) {
        last_error_ = "Failed to set callback argument";
        return nullptr;
    }

    // Compile with regor
    result = regor_compile(context_, REGOR_INPUTFORMAT_TFLITE, buff, size, WriteCallback);
    if (result != 1) {
        // Get error message
        size_t error_size = 0;
        regor_get_error(context_, nullptr, &error_size);
        if (error_size > 0) {
            std::vector<char> error_buf(error_size);
            regor_get_error(context_, error_buf.data(), &error_size);
            last_error_ = std::string(error_buf.data(), error_size);
        } else {
            last_error_ = "Regor compilation failed";
        }
        return nullptr;
    }

    // Check if output was generated
    if (output_buffer_.empty()) {
        last_error_ = "Regor compilation produced no output";
        return nullptr;
    }

    // Unpack output back to ModelT
    const tflite::Model* compiled_model = tflite::GetModel(output_buffer_.data());
    if (!compiled_model) {
        last_error_ = "Failed to parse compiled model output";
        return nullptr;
    }

    return std::unique_ptr<ModelT>(compiled_model->UnPack());
}

size_t RegorConverter::WriteCallback(void* user_arg, const void* data, size_t size) {
    if (!user_arg || !data || size == 0) {
        return 0;
    }

    RegorConverter* converter = static_cast<RegorConverter*>(user_arg);
    const uint8_t* byte_data = static_cast<const uint8_t*>(data);
    converter->output_buffer_.insert(converter->output_buffer_.end(),
                                     byte_data, byte_data + size);
    return size;
}

}  // namespace ethosu
}  // namespace tflite
