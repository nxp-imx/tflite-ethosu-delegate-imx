/*
 * Copyright 2025 NXP
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#ifndef TENSORFLOW_LITE_DELEGATES_ETHOSU_REGOR_CONVERTER_H_
#define TENSORFLOW_LITE_DELEGATES_ETHOSU_REGOR_CONVERTER_H_

#include "flatbuffers/flexbuffers.h"

#include "tensorflow/lite/context_util.h"
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/kernels/internal/optimized/optimized_ops.h"
#include "tensorflow/lite/schema/schema_generated.h"

extern "C" {
#include "regor.h"
}

namespace tflite {
namespace ethosu {

class RegorConverter {
public:
    ~RegorConverter();
    static RegorConverter *GetSingleton();

    std::unique_ptr<ModelT> convert(TfLiteContext* context,
                    const TfLiteDelegateParams* params);
    std::unique_ptr<ModelT> convert(ModelT* model);

    const std::string& GetLastError() const { return last_error_; }

private:
    RegorConverter();

    regor_context_t CreateContext();
    std::string BuildSystemConfig() const;
    std::string BuildCompilerOptions() const;
    static void LogCallback(const void* data, size_t size);
    static size_t WriteCallback(void* user_arg, const void* data, size_t size);

    std::string last_error_;
    std::vector<uint8_t> output_buffer_;
};

} //namespace ethosu
} //namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_ETHOSU_REGOR_CONVERTER_H_
