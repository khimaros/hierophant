#include "hf_cache.h"

#include "arg.h"
#include "common.h"
#include "download.h"

static const char * TOKEN_ENV     = "HF_TOKEN";
static const char * OFFLINE_ENV   = "LLAMA_ARG_OFFLINE";
static const char * LAZY_MODE_ENV = "LLAMA_ARG_LAZY_MODE";
static const char * CPU_MOE_ENV   = "LLAMA_ARG_CPU_MOE";

static std::string env(const char * name) {
    const char * v = getenv(name);
    return v ? v : "";
}

static llama_lazy_mode parse_lazy_mode(const std::string & value) {
    if (value.empty() || value == "auto") {
        return LLAMA_LAZY_MODE_AUTO;
    }
    if (value == "on") {
        return LLAMA_LAZY_MODE_ON;
    }
    if (value == "off") {
        return LLAMA_LAZY_MODE_OFF;
    }
    fatal("invalid --lazy-mode '%s' (expected auto, on, or off)", value.c_str());
}

// llama-server's -hf path, through the same calls: plan from the hub (from the
// cache when offline or unreachable), download what is missing, load shard 1.
static model_source resolve_hf(const args & a) {
    common_params params;
    params.model.hf_repo = a.str("--hf-repo");
    params.model.hf_file = a.str("--hf-file");
    params.hf_token      = a.str("--hf-token", env(TOKEN_ENV));
    params.offline       = a.has("--offline") || !env(OFFLINE_ENV).empty();
    std::string repo;
    try {
        repo = common_download_split_repo_tag(params.model.hf_repo).first;
    } catch (const std::exception & e) {
        fatal("--hf-repo %s: %s", params.model.hf_repo.c_str(), e.what());
    }
    auto handler = common_models_handler_init(params, LLAMA_EXAMPLE_COMMON);
    common_models_handler_apply(handler, params);
    if (params.model.path.empty()) {
        fatal("%s%s%s not found%s", params.model.hf_repo.c_str(), params.model.hf_file.empty() ? "" : " ",
              params.model.hf_file.c_str(), params.offline ? " in the cache (--offline)" : "");
    }
    return { params.model.path, repo, handler.plan.primary.path };
}

model_source resolve_model(const args & a) {
    return a.has("--hf-repo") ? resolve_hf(a) : model_source{ a.need("-m"), "", "" };
}

llama_model * load_model(const args & a) {
    llama_backend_init();
    auto mparams         = llama_model_default_params();
    mparams.n_gpu_layers = a.i32("-ngl", mparams.n_gpu_layers);
    mparams.lazy_mode    = parse_lazy_mode(a.str("--lazy-mode", env(LAZY_MODE_ENV)));
    std::vector<llama_model_tensor_buft_override> overrides;
    if (a.has(ARG_CPU_MOE) || !env(CPU_MOE_ENV).empty()) {
        overrides.push_back(llm_ffn_exps_cpu_override());
        overrides.push_back({ nullptr, nullptr });
        mparams.tensor_buft_overrides = overrides.data();
        mparams.load_mode             = LLAMA_LOAD_MODE_MMAP;
        mparams.use_extra_bufts       = false;
        mparams.no_host               = true;
    }
    llama_model * model = llama_model_load_from_file(resolve_model(a).path.c_str(), mparams);
    if (!model) {
        fatal("failed to load model");
    }
    return model;
}
