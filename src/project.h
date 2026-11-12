#pragma once

#include "ggml-backend.h"
#include "model_file.h"

#include <string>
#include <vector>

using vecs = std::vector<std::vector<float>>;

// r^T W for every 2D slice of a weight tensor (one d_in vector per expert) and
// each direction r. rows are dequantized here with ggml's own routines, which
// know every quant type; the product, which is nearly all the work, runs on a
// ggml device: a GPU when there is one.
struct projector {
    // device "" picks a GPU, then an integrated GPU, then the CPU
    projector(const std::string & device, int n_threads);
    ~projector();

    std::string name() const;
    vecs        slices(const tensor_ref & t, const vecs & rs) const;

  private:
    ggml_backend_t backend;
    int            n_threads;

    std::vector<float> product(const std::vector<float> & w,
                               const std::vector<float> & r,
                               int64_t                    d_in,
                               int64_t                    d_out,
                               int64_t                    k,
                               int64_t                    n) const;
};
