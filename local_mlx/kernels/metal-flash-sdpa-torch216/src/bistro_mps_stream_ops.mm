// Objective-C++ PyTorch 2.16 MPS stream & Metal FlashAttention shim.
// Uses stream->commandEncoder() directly inside queue-label-guarded
// dispatch_sync(stream->queue(), ...), matching triton-ext's metal_torch.mm
// pattern without calling endKernelCoalescing() or forced torch::mps::commit().

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>

#include <ATen/ATen.h>
#include <ATen/mps/MPSStream.h>
#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/extension.h>
#include <torch/headeronly/version.h>

#include <mutex>
#include <string>

namespace py = pybind11;

namespace {

static inline id<MTLBuffer> mtl_buffer_from_tensor(const at::TensorBase& t) {
    return __builtin_bit_cast(id<MTLBuffer>, t.storage().data());
}

template <typename Fn>
static void run_on_mps_queue(dispatch_queue_t q, Fn&& fn) {
    const char* cur = dispatch_queue_get_label(DISPATCH_CURRENT_QUEUE_LABEL);
    const char* tgt = dispatch_queue_get_label(q);
    if (cur && tgt && cur == tgt) {
        fn();
    } else {
        dispatch_sync(q, ^{ fn(); });
    }
}

static id<MTLComputePipelineState> copy_pipeline(id<MTLDevice> dev) {
    static std::once_flag once;
    static id<MTLComputePipelineState> pso = nil;
    static std::string err_msg;
    std::call_once(once, [&]() {
        NSString* src = @R"(
            #include <metal_stdlib>
            using namespace metal;
            kernel void bistro_copy_u32(
                device const uint* src [[buffer(0)]],
                device uint* dst [[buffer(1)]],
                constant uint& n_words [[buffer(2)]],
                uint gid [[thread_position_in_grid]]) {
                if (gid < n_words) {
                    dst[gid] = src[gid];
                }
            }
        )";
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            err_msg = err ? [[err localizedDescription] UTF8String] : "newLibraryWithSource failed";
            return;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"bistro_copy_u32"];
        if (!fn) {
            err_msg = "newFunctionWithName failed";
            return;
        }
        pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            err_msg = err ? [[err localizedDescription] UTF8String] : "newComputePipelineStateWithFunction failed";
        }
    });
    if (!pso) {
        throw std::runtime_error("Metal pipeline init failed: " + err_msg);
    }
    return pso;
}

} // namespace

static py::dict abi_info() {
    py::dict d;
    d["torch_version_major"] = TORCH_VERSION_MAJOR;
    d["torch_version_minor"] = TORCH_VERSION_MINOR;
    d["torch_version_patch"] = TORCH_VERSION_PATCH;
    d["cxx20"] = (__cplusplus >= 202002L);
    d["avoids_forced_commit"] = true;
    d["avoids_end_kernel_coalescing"] = true;
    return d;
}

static bool safe_stream_copy_smoke(const at::Tensor& dst, const at::Tensor& src) {
    if (!dst.is_mps() || !src.is_mps()) {
        throw std::runtime_error("safe_stream_copy_smoke requires MPS tensors");
    }
    if (!dst.is_contiguous() || !src.is_contiguous()) {
        throw std::runtime_error("safe_stream_copy_smoke requires contiguous tensors");
    }
    if (dst.nbytes() != src.nbytes()) {
        throw std::runtime_error("safe_stream_copy_smoke tensor byte sizes differ");
    }
    if ((src.nbytes() % 4) != 0) {
        throw std::runtime_error("safe_stream_copy_smoke expects 4-byte multiple payload");
    }
    uint32_t n_words = static_cast<uint32_t>(src.nbytes() / 4);
    if (n_words == 0) {
        return true;
    }

    auto* stream = at::mps::getCurrentMPSStream();
    if (!stream) {
        throw std::runtime_error("getCurrentMPSStream() returned null");
    }
    id<MTLDevice> dev = stream->device();
    id<MTLComputePipelineState> pso = copy_pipeline(dev);
    id<MTLBuffer> sbuf = mtl_buffer_from_tensor(src);
    id<MTLBuffer> dbuf = mtl_buffer_from_tensor(dst);
    NSUInteger soff = static_cast<NSUInteger>(src.storage_offset() * src.element_size());
    NSUInteger doff = static_cast<NSUInteger>(dst.storage_offset() * dst.element_size());

    run_on_mps_queue(stream->queue(), [&]() {
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        [enc setBuffer:sbuf offset:soff atIndex:0];
        [enc setBuffer:dbuf offset:doff atIndex:1];
        [enc setBytes:&n_words length:sizeof(uint32_t) atIndex:2];
        NSUInteger tg = std::min<NSUInteger>(256, [pso maxTotalThreadsPerThreadgroup]);
        [enc dispatchThreads:MTLSizeMake(n_words, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    });
    return true;
}

static py::dict probe_mfa_ffi(const std::string& dylib_path) {
    py::dict out;
    void* handle = dlopen(dylib_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    out["loaded"] = (handle != nullptr);
    if (!handle) {
        const char* err = dlerror();
        out["error"] = err ? std::string(err) : "dlopen failed";
        return out;
    }
    using create_fn = int (*)(void**);
    using destroy_fn = void (*)(void*);
    using supported_fn = bool (*)(void);
    using encode_fn = void*;
    auto f_supported = reinterpret_cast<supported_fn>(dlsym(handle, "mfa_is_device_supported"));
    auto f_create = reinterpret_cast<create_fn>(dlsym(handle, "mfa_create_context"));
    auto f_destroy = reinterpret_cast<destroy_fn>(dlsym(handle, "mfa_destroy_context"));
    auto f_encode = reinterpret_cast<encode_fn>(dlsym(handle, "mfa_attention_encode_mtl"));
    out["has_encode_mtl"] = (f_encode != nullptr);
    out["has_create_context"] = (f_create != nullptr);
    out["device_supported"] = f_supported ? f_supported() : false;
    if (f_create && f_destroy) {
        void* ctx = nullptr;
        int rc = f_create(&ctx);
        out["create_context_rc"] = rc;
        if (ctx) {
            f_destroy(ctx);
        }
    }
    dlclose(handle);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Bistro torch 2.16 MPS stream-safe Objective-C++ ABI & Metal FlashAttention shim";
    m.def("abi_info", &abi_info, "Report compiled PyTorch header version and C++20 status");
    m.def("safe_stream_copy_smoke", &safe_stream_copy_smoke,
          "Dispatch a Metal compute pass on PyTorch's MPS stream without endKernelCoalescing or forced commit",
          py::arg("dst"), py::arg("src"));
    m.def("probe_mfa_ffi", &probe_mfa_ffi,
          "Inspect and safely probe libMFAFFI.dylib symbols via dlopen",
          py::arg("dylib_path"));
}
