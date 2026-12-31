#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml-cpu.h>

#include <cmath>

// test-backend-ops skips pairs rejected by the CPU reference. Check the
// capability directly and compare the result to an explicitly widened RHS.
static void check(ggml_backend_t cpu, bool indexed, ggml_type lhs, ggml_type rhs, bool supported) {
    ggml_context_ptr ctx(ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}));
    GGML_ASSERT(ctx);
    auto * a = ggml_new_tensor_3d(ctx.get(), lhs, 64, 8, indexed ? 2 : 1);
    auto * b = ggml_new_tensor_3d(ctx.get(), rhs, 64, 2, 3);
    auto * ids = indexed ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 3) : nullptr;
    auto mul = [&](ggml_tensor * x) {
        return indexed ? ggml_mul_mat_id(ctx.get(), a, x, ids) : ggml_mul_mat(ctx.get(), a, x);
    };
    auto * out = mul(b);
    GGML_ASSERT(ggml_backend_supports_op(cpu, out) == supported);
    if (!supported) {
        return;
    }

    auto * wide = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 64, 2, 3);
    auto * ref = mul(wide);
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, out);
    ggml_build_forward_expand(graph, ref);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
    GGML_ASSERT(buf);
    for (int i = 0; i < ggml_nelements(a); ++i) {
        ggml_set_f32_1d(a, i, (i % 13 - 6)/8.0f);
    }
    for (int i = 0; i < ggml_nelements(b); ++i) {
        ggml_set_f32_1d(b, i, (i % 17 - 8)/7.0f);
        ggml_set_f32_1d(wide, i, ggml_get_f32_1d(b, i));
    }
    if (indexed) {
        for (int i = 0; i < ggml_nelements(ids); ++i) {
            ggml_set_i32_1d(ids, i, i % 2);
        }
    }
    GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    for (int i = 0; i < ggml_nelements(out); ++i) {
        GGML_ASSERT(std::fabs(ggml_get_f32_1d(out, i) - ggml_get_f32_1d(ref, i)) < 1e-5f);
    }

    b->nb[0] *= 2;
    GGML_ASSERT(!ggml_backend_supports_op(cpu, out));
    b->nb[0] /= 2;
    if (!indexed) {
        ggml_mul_mat_set_hint(out, GGML_HINT_SRC0_IS_HADAMARD);
        ggml_mul_mat_set_hint(ref, GGML_HINT_SRC0_IS_HADAMARD);
        GGML_ASSERT(!ggml_backend_supports_op(cpu, out));
        GGML_ASSERT(ggml_backend_supports_op(cpu, ref));
    }
}

int main() {
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    GGML_ASSERT(cpu);
    ggml_backend_cpu_set_n_threads(cpu.get(), 2);
    for (bool indexed : {false, true}) {
        for (auto rhs : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
            check(cpu.get(), indexed, GGML_TYPE_F16,  rhs, true);
            check(cpu.get(), indexed, GGML_TYPE_F32,  rhs, true);
            check(cpu.get(), indexed, GGML_TYPE_Q4_0, rhs, false);
        }
        check(cpu.get(), indexed, GGML_TYPE_Q8_1, GGML_TYPE_F32, false);
    }
}
