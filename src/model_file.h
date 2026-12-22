#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// a tensor inside a memory-mapped gguf, viewed as rows of ne[0] values.
struct tensor_ref {
    std::string     name;
    ggml_type       type;
    int64_t         ne[4];
    const uint8_t * data;
    const float *   scale       = nullptr; // companion .scale tensor, if present (e.g. nvfp4, f8_e4m3)
    int64_t         scale_ne[2] = { 0, 0 };

    int64_t n_rows() const { return ne[1] * ne[2] * ne[3]; }

    size_t row_size() const { return ggml_row_size(type, ne[0]); }

    int n_dims() const { return ne[3] > 1 ? 4 : ne[2] > 1 ? 3 : ne[1] > 1 ? 2 : 1; }

    // multiplier from the companion .scale tensor for this row, or 1 if unscaled.
    float row_scale(int64_t row) const;

    // dequantize one row with ggml's own reference routines, applying any companion scale.
    void dequantize_row(int64_t row, float * out) const;
};

// a (possibly split) gguf model, mapped read-only. metadata comes from shard 1.
struct model_file {
    std::string             path;
    std::vector<tensor_ref> tensors;

    explicit model_file(const std::string & path);
    ~model_file();

    const tensor_ref * find(const std::string & name) const;
    std::string        get_str(const std::string & key, const std::string & def = "") const;
    int64_t            get_int(const std::string & key, int64_t def = -1) const;

    std::string arch() const { return get_str("general.architecture"); }

    int64_t n_embd() const { return get_int(arch() + ".embedding_length"); }

    // trunk layers only, excluding trailing nextn MTP draft blocks (matches llama_hparams::n_layer).
    int64_t n_layer() const {
        const int64_t all   = get_int(arch() + ".block_count");
        const int64_t nextn = get_int(arch() + ".nextn_predict_layers", 0);
        return all > 0 && nextn > 0 && nextn < all ? all - nextn : all;
    }

  private:
    struct shard;
    std::vector<std::unique_ptr<shard>> shards;
};
