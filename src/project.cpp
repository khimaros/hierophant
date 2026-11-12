#include "project.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "util.h"

// dequantized weights per graph; the device holds about three times this
static const size_t CHUNK_BYTES = (size_t) 512 << 20;

// the device types tried in turn when none is named
static const enum ggml_backend_dev_type PREFERRED[] = { GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU,
                                                        GGML_BACKEND_DEVICE_TYPE_CPU };

static std::string device_names() {
    std::string out;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        out += std::string(out.empty() ? "" : ", ") + ggml_backend_dev_name(ggml_backend_dev_get(i));
    }
    return out;
}

static ggml_backend_dev_t pick(const std::string & name) {
    if (!name.empty()) {
        ggml_backend_dev_t d = ggml_backend_dev_by_name(name.c_str());
        if (!d) {
            fatal("no device '%s'; there are: %s", name.c_str(), device_names().c_str());
        }
        return d;
    }
    for (auto type : PREFERRED) {
        if (ggml_backend_dev_t d = ggml_backend_dev_by_type(type)) {
            return d;
        }
    }
    fatal("ggml has no devices");
}

projector::projector(const std::string & device, int n_threads) : n_threads(n_threads) {
    ggml_backend_dev_t d = pick(device);
    backend              = ggml_backend_dev_init(d, nullptr);
    if (!backend) {
        fatal("failed to start device '%s'", ggml_backend_dev_name(d));
    }
    if (ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, n_threads);
    }
}

projector::~projector() {
    ggml_backend_free(backend);
}

std::string projector::name() const {
    return ggml_backend_name(backend);
}

// A[s] = R[s]^T W[s] for n slices at once: w is [d_in, d_out, n] and r is
// [d_out, k, n], both ne[0] fastest; the result is [d_in, k, n]. each direction
// is its own product: a device picks its kernel by the number of columns, and a
// direction must come out the same bytes however many share the pass, since a
// search keys its results by an adapter's sha256.
std::vector<float> projector::product(const std::vector<float> & w,
                                      const std::vector<float> & r,
                                      int64_t                    d_in,
                                      int64_t                    d_out,
                                      int64_t                    k,
                                      int64_t                    n) const {
    ggml_init_params           params = { ggml_tensor_overhead() * (4 + 3 * k) + ggml_graph_overhead(), nullptr, true };
    ggml_context *             ctx    = ggml_init(params);
    ggml_tensor *              wt     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, d_out, n);
    ggml_tensor *              rt     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_out, k, n);
    // mul_mat sums over ne[0], so W turns to put d_out there
    ggml_tensor *              turned = ggml_cont(ctx, ggml_transpose(ctx, wt));
    ggml_cgraph *              graph  = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> as;
    for (int64_t c = 0; c < k; c++) {
        ggml_tensor * col = ggml_cont(ctx, ggml_view_3d(ctx, rt, d_out, 1, n, rt->nb[1], rt->nb[2], c * rt->nb[1]));
        as.push_back(ggml_mul_mat(ctx, turned, col));
        ggml_build_forward_expand(graph, as.back());
        if (!ggml_backend_supports_op(backend, as.back())) {
            fatal("device %s cannot run this projection; try --device CPU", name().c_str());
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fatal("device %s has no room for a %lld-slice projection", name().c_str(), (long long) n);
    }
    ggml_backend_tensor_set(wt, w.data(), 0, ggml_nbytes(wt));
    ggml_backend_tensor_set(rt, r.data(), 0, ggml_nbytes(rt));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        fatal("projection failed on %s", name().c_str());
    }
    std::vector<float> out(d_in * k * n), col(d_in * n);
    for (int64_t c = 0; c < k; c++) {
        ggml_backend_tensor_get(as[c], col.data(), 0, ggml_nbytes(as[c]));
        for (int64_t s = 0; s < n; s++) {
            std::copy(col.begin() + s * d_in, col.begin() + (s + 1) * d_in, out.begin() + (s * k + c) * d_in);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

vecs projector::slices(const tensor_ref & t, const vecs & rs) const {
    const int64_t d_in = t.ne[0], d_out = t.ne[1], n_slices = t.ne[2], k = (int64_t) rs.size();
    const int64_t per = std::max<int64_t>(1, CHUNK_BYTES / (d_in * d_out * sizeof(float)));
    vecs          out(k, std::vector<float>(n_slices * d_in));
    for (int64_t s0 = 0; s0 < n_slices; s0 += per) {
        const int64_t      n = std::min(per, n_slices - s0);
        std::vector<float> w(n * d_out * d_in), r(n * k * d_out);
        parallel_for(n * d_out, n_threads, [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; i++) {
                t.dequantize_row(s0 * d_out + i, &w[i * d_in]);
            }
        });
        for (int64_t s = 0; s < n; s++) {
            for (int64_t c = 0; c < k; c++) {
                std::copy(rs[c].begin(), rs[c].end(), r.begin() + (s * k + c) * d_out);
            }
        }
        const auto a = product(w, r, d_in, d_out, k, n);
        for (int64_t s = 0; s < n; s++) {
            for (int64_t c = 0; c < k; c++) {
                std::copy(a.begin() + (s * k + c) * d_in, a.begin() + (s * k + c + 1) * d_in,
                          out[c].begin() + (s0 + s) * d_in);
            }
        }
    }
    return out;
}
