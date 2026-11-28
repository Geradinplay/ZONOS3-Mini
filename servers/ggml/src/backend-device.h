// Backend device selection shared by the model loaders.
#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <string>

// Dynamic builds ship CPU, CUDA and Vulkan next to the executable.  Loading is
// best-effort: a machine without the CUDA driver or Vulkan runtime still loads
// the CPU backend and can run with --backend cpu.
static inline void zonos3_backend_load_dynamic() {
    static const bool loaded = []() {
        ggml_backend_load_all();
        return true;
    }();
    (void) loaded;
}

static inline std::string & zonos3_backend_requested() {
    static std::string value = "auto";
    return value;
}

static inline int & zonos3_backend_device_index() {
    static int value = 0;
    return value;
}

static inline std::string zonos3_backend_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    return value;
}

static inline std::string zonos3_backend_of_device(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg ? zonos3_backend_lower(ggml_backend_reg_name(reg)) : std::string();
}

static inline ggml_backend_dev_t zonos3_backend_find_device(const std::string & backend, int ordinal) {
    int found = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (zonos3_backend_of_device(dev) != backend) continue;
        if (found++ == ordinal) return dev;
    }
    return nullptr;
}

static inline void zonos3_backend_print_devices(FILE * out = stdout) {
    zonos3_backend_load_dynamic();
    fprintf(out, "Loaded GGML devices:\n");
    std::map<std::string, int> ordinals;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const std::string backend = zonos3_backend_of_device(dev);
        const int ordinal = ordinals[backend]++;
        fprintf(out, "  [%zu] backend=%s device=%d name=%s description=%s\n", i,
                backend.c_str(), ordinal, ggml_backend_dev_name(dev),
                ggml_backend_dev_description(dev));
    }
}

static inline bool zonos3_backend_configure(const std::string & requested, int device, std::string & error) {
    zonos3_backend_load_dynamic();
    const std::string backend = zonos3_backend_lower(requested);
    if (backend != "auto" && backend != "cpu" && backend != "cuda" && backend != "vulkan") {
        error = "--backend must be auto, cpu, cuda or vulkan";
        return false;
    }
    if (device < 0) {
        error = "--device must be zero or greater";
        return false;
    }
    if (backend != "auto" && !zonos3_backend_find_device(backend, device)) {
        error = "backend '" + backend + "' device " + std::to_string(device) + " is not available";
        return false;
    }
    zonos3_backend_requested() = backend;
    zonos3_backend_device_index() = device;
    return true;
}

// --gpu picks a discrete GPU, else an integrated one, else the CPU. ggml reports
// unified-memory GPUs (AMD APUs and Intel iGPUs on Vulkan, for example) as IGPU
// rather than GPU, so asking for GPU alone silently falls back to the CPU there.
static inline ggml_backend_dev_t zonos3_backend_device(bool use_gpu) {
    zonos3_backend_load_dynamic();
    const std::string & requested = zonos3_backend_requested();
    if (!use_gpu || requested == "cpu") {
        return zonos3_backend_find_device("cpu", 0);
    }
    if (requested == "cuda" || requested == "vulkan") {
        return zonos3_backend_find_device(requested, zonos3_backend_device_index());
    }

    ggml_backend_dev_t dev = nullptr;
    int ordinal = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t candidate = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(candidate);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (ordinal++ == zonos3_backend_device_index()) { dev = candidate; break; }
    }
    ordinal = 0;
    if (!dev) for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t candidate = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(candidate) != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        if (ordinal++ == zonos3_backend_device_index()) { dev = candidate; break; }
    }
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return dev;
}

static inline bool zonos3_backend_is_gpu(ggml_backend_dev_t dev) {
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}
