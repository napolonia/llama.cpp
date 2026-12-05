#include "llama.h"

#include "arg.h"
#include "common.h"
#include "fit.h"
#include "log.h"
#include "mtmd.h"

#include <cinttypes>
#include <map>
#include <string>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

// Print the multimodal projector's no-allocation backend memory estimate.
// Rows are tagged so consumers can distinguish projector allocations from
// the main model rows emitted by common_fit_print().
static void print_mmproj_memory(const common_params & params) {
    if (params.mmproj.path.empty()) {
        return;
    }

    mtmd_context_params mmproj_params = mtmd_context_params_default();
    mmproj_params.use_gpu          = params.mmproj_use_gpu;
    mmproj_params.device           = params.mmproj_device;
    mmproj_params.print_timings    = false;
    mmproj_params.n_threads        = params.cpuparams.n_threads;
    mmproj_params.flash_attn_type  = params.flash_attn_type;
    mmproj_params.warmup           = params.warmup;
    mmproj_params.image_min_tokens = params.image_min_tokens;
    mmproj_params.image_max_tokens = params.image_max_tokens;
    mmproj_params.batch_max_tokens = params.mtmd_batch_max_tokens;

    const mtmd_memory_usage usage = mtmd_get_memory_usage(
            params.mmproj.path.c_str(), mmproj_params);
    if (usage.backend_mem_usage.empty()) {
        LOG_WRN("%s: could not estimate memory for mmproj '%s'; projector rows are omitted\n",
                __func__, params.mmproj.path.c_str());
        return;
    }

    // MTMD represents the CPU compute backend with a null device pointer,
    // while CPU-resident model weights may be keyed by the registered CPU
    // device. Normalize both (and other host-backed devices) to one Host row.
    std::map<std::string, size_t> totals_by_device;
    for (const auto & [device, size] : usage.backend_mem_usage) {
        std::string device_name = "Host";
        if (device != nullptr) {
            const auto device_type = ggml_backend_dev_type(device);
            const bool uses_host_memory =
                    device_type == GGML_BACKEND_DEVICE_TYPE_CPU ||
                    device_type == GGML_BACKEND_DEVICE_TYPE_IGPU ||
                    device_type == GGML_BACKEND_DEVICE_TYPE_ACCEL;
            if (!uses_host_memory) {
                device_name = ggml_backend_dev_name(device);
            }
        }
        totals_by_device[device_name] += size;
    }

    for (const auto & [device_name, size] : totals_by_device) {
        printf("MMProj %s %zu\n", device_name.c_str(), size / 1024 / 1024);
    }
}

// satisfies -Wmissing-declarations
int llama_fit_params(int argc, char ** argv);

int llama_fit_params(int argc, char ** argv) {
    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_FIT_PARAMS)) {
        return 1;
    }

    const bool has_mmproj =
            !params.mmproj.path.empty() || !params.mmproj.url.empty();
    if (!params.fit_params_print && has_mmproj) {
        LOG_ERR("%s: --mmproj is supported only with --fit-print on; normal fit mode does not account for projector memory\n",
                __func__);
        return 1;
    }
    if (params.fit_params_print && params.mmproj.path.empty() &&
            !params.mmproj.url.empty()) {
        LOG_ERR("%s: estimate-only projector reporting requires a local --mmproj file path\n",
                __func__);
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (!params.fit_params_print) {
        const common_params_fit_status status = common_fit_params(params.model.get_paths(), &mparams, &cparams,
                params.tensor_split, params.tensor_buft_overrides.data(), params.fit_params_target.data(), params.fit_params_min_ctx,
                nullptr,
                params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR);
        if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            LOG_ERR("%s: failed to fit CLI arguments to free memory, exiting...\n", __func__);
            exit(1);
        }

        LOG_INF("%s: printing fitted CLI arguments to stdout...\n", __func__);
        common_log_flush(common_log_main());
        printf("-c %" PRIu32 " -ngl %" PRIi32, cparams.n_ctx, mparams.n_gpu_layers);

        size_t nd = llama_max_devices();
        while (nd > 1 && mparams.tensor_split[nd - 1] == 0.0f) {
            nd--;
        }
        if (nd > 1) {
            for (size_t id = 0; id < nd; id++) {
                if (id == 0) {
                    printf(" -ts ");
                }
                printf("%s%" PRIu32, id > 0 ? "," : "", uint32_t(mparams.tensor_split[id]));
            }
        }

        const size_t ntbo = llama_max_tensor_buft_overrides();
        bool any_tbo = false;
        for (size_t itbo = 0; itbo < ntbo && mparams.tensor_buft_overrides[itbo].pattern != nullptr; itbo++) {
            if (itbo == 0) {
                printf(" -ot \"");
            }
            printf("%s%s=%s", itbo > 0 ? "," : "", mparams.tensor_buft_overrides[itbo].pattern, ggml_backend_buft_name(mparams.tensor_buft_overrides[itbo].buft));
            any_tbo = true;
        }
        printf("%s\n", any_tbo ? "\"" : "");
    } else {
        LOG_INF("%s: printing estimated memory in MiB to stdout (main-model breakdown and optional MMProj totals) ...\n", __func__);
        common_log_flush(common_log_main());

        common_fit_print(params.model.get_paths(), &mparams, &cparams);
        print_mmproj_memory(params);
    }

    return 0;
}
