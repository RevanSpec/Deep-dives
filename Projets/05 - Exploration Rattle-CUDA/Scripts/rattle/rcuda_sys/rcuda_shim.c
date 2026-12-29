// rcuda_shim.c — Thin Voie-A C shim for Rattle-CUDA via WSL2/Linux CUDA Driver API (libcuda.so.1)
// + lazy dlopen of libcublas.so.13 for cuBLAS SGEMM / FP16 Tensor Cores.
// Dynamically loads /usr/lib/wsl/lib/libcuda.so.1 once via dlopen/dlsym (zero stub linkage).

#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* CUevent;
typedef void* CUgraph;
typedef void* CUgraphExec;
typedef uint64_t CUdeviceptr;

typedef CUresult (*cuInit_t)(unsigned int);
typedef CUresult (*cuDeviceGetCount_t)(int*);
typedef CUresult (*cuDeviceGet_t)(CUdevice*, int);
typedef CUresult (*cuCtxCreate_v2_t)(CUcontext*, unsigned int, CUdevice);
typedef CUresult (*cuCtxDestroy_v2_t)(CUcontext);
typedef CUresult (*cuCtxSynchronize_t)(void);
typedef CUresult (*cuModuleLoadData_t)(CUmodule*, const void*);
typedef CUresult (*cuModuleGetFunction_t)(CUfunction*, CUmodule, const char*);
typedef CUresult (*cuModuleUnload_t)(CUmodule);
typedef CUresult (*cuMemAlloc_v2_t)(CUdeviceptr*, size_t);
typedef CUresult (*cuMemFree_v2_t)(CUdeviceptr);
typedef CUresult (*cuMemAllocAsync_t)(CUdeviceptr*, size_t, CUstream);
typedef CUresult (*cuMemFreeAsync_t)(CUdeviceptr, CUstream);
typedef CUresult (*cuMemHostAlloc_t)(void**, size_t, unsigned int);
typedef CUresult (*cuMemFreeHost_t)(void*);
typedef CUresult (*cuMemGetInfo_v2_t)(size_t*, size_t*);
typedef CUresult (*cuMemsetD8_v2_t)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*cuMemsetD8Async_t)(CUdeviceptr, unsigned char, size_t, CUstream);
typedef CUresult (*cuMemcpyHtoD_v2_t)(CUdeviceptr, const void*, size_t);
typedef CUresult (*cuMemcpyDtoH_v2_t)(void*, CUdeviceptr, size_t);
typedef CUresult (*cuMemcpyHtoDAsync_v2_t)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*cuMemcpyDtoHAsync_v2_t)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*cuMemcpyDtoDAsync_v2_t)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*cuLaunchKernel_t)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**
);
typedef CUresult (*cuStreamCreate_t)(CUstream*, unsigned int);
typedef CUresult (*cuStreamSynchronize_t)(CUstream);
typedef CUresult (*cuStreamDestroy_v2_t)(CUstream);
typedef CUresult (*cuStreamWaitEvent_t)(CUstream, CUevent, unsigned int);
typedef CUresult (*cuStreamBeginCapture_v2_t)(CUstream, int);
typedef CUresult (*cuStreamEndCapture_t)(CUstream, CUgraph*);
typedef CUresult (*cuGraphInstantiateWithFlags_t)(CUgraphExec*, CUgraph, uint64_t);
typedef CUresult (*cuGraphUpload_t)(CUgraphExec, CUstream);
typedef CUresult (*cuGraphLaunch_t)(CUgraphExec, CUstream);
typedef CUresult (*cuGraphExecDestroy_t)(CUgraphExec);
typedef CUresult (*cuGraphDestroy_t)(CUgraph);
typedef CUresult (*cuEventCreate_t)(CUevent*, unsigned int);
typedef CUresult (*cuEventRecord_t)(CUevent, CUstream);
typedef CUresult (*cuEventSynchronize_t)(CUevent);
typedef CUresult (*cuEventElapsedTime_v2_t)(float*, CUevent, CUevent);
typedef CUresult (*cuEventDestroy_v2_t)(CUevent);

// cuBLAS typedefs (lazy-loaded only when rcuda_cublas_create is called)
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef cublasStatus_t (*cublasCreate_v2_t)(cublasHandle_t*);
typedef cublasStatus_t (*cublasDestroy_v2_t)(cublasHandle_t);
typedef cublasStatus_t (*cublasSetStream_v2_t)(cublasHandle_t, CUstream);
typedef cublasStatus_t (*cublasSgemm_v2_t)(
    cublasHandle_t, int, int, int, int, int,
    const float*, const float*, int,
    const float*, int,
    const float*, float*, int
);
typedef cublasStatus_t (*cublasGemmEx_t)(
    cublasHandle_t, int, int, int, int, int,
    const void*, const void*, int, int,
    const void*, int, int,
    const void*, void*, int, int,
    int, int
);

static void* g_libcuda = NULL;
static cuInit_t p_cuInit = NULL;
static cuDeviceGetCount_t p_cuDeviceGetCount = NULL;
static cuDeviceGet_t p_cuDeviceGet = NULL;
static cuCtxCreate_v2_t p_cuCtxCreate = NULL;
static cuCtxDestroy_v2_t p_cuCtxDestroy = NULL;
static cuCtxSynchronize_t p_cuCtxSynchronize = NULL;
static cuModuleLoadData_t p_cuModuleLoadData = NULL;
static cuModuleGetFunction_t p_cuModuleGetFunction = NULL;
static cuModuleUnload_t p_cuModuleUnload = NULL;
static cuMemAlloc_v2_t p_cuMemAlloc = NULL;
static cuMemFree_v2_t p_cuMemFree = NULL;
static cuMemAllocAsync_t p_cuMemAllocAsync = NULL;
static cuMemFreeAsync_t p_cuMemFreeAsync = NULL;
static cuMemHostAlloc_t p_cuMemHostAlloc = NULL;
static cuMemFreeHost_t p_cuMemFreeHost = NULL;
static cuMemGetInfo_v2_t p_cuMemGetInfo = NULL;
static cuMemsetD8_v2_t p_cuMemsetD8 = NULL;
static cuMemsetD8Async_t p_cuMemsetD8Async = NULL;
static cuMemcpyHtoD_v2_t p_cuMemcpyHtoD = NULL;
static cuMemcpyDtoH_v2_t p_cuMemcpyDtoH = NULL;
static cuMemcpyHtoDAsync_v2_t p_cuMemcpyHtoDAsync = NULL;
static cuMemcpyDtoHAsync_v2_t p_cuMemcpyDtoHAsync = NULL;
static cuMemcpyDtoDAsync_v2_t p_cuMemcpyDtoDAsync = NULL;
static cuLaunchKernel_t p_cuLaunchKernel = NULL;
static cuStreamCreate_t p_cuStreamCreate = NULL;
static cuStreamSynchronize_t p_cuStreamSynchronize = NULL;
static cuStreamDestroy_v2_t p_cuStreamDestroy = NULL;
static cuStreamWaitEvent_t p_cuStreamWaitEvent = NULL;
static cuStreamBeginCapture_v2_t p_cuStreamBeginCapture = NULL;
static cuStreamEndCapture_t p_cuStreamEndCapture = NULL;
static cuGraphInstantiateWithFlags_t p_cuGraphInstantiateWithFlags = NULL;
static cuGraphUpload_t p_cuGraphUpload = NULL;
static cuGraphLaunch_t p_cuGraphLaunch = NULL;
static cuGraphExecDestroy_t p_cuGraphExecDestroy = NULL;
static cuGraphDestroy_t p_cuGraphDestroy = NULL;
static cuEventCreate_t p_cuEventCreate = NULL;
static cuEventRecord_t p_cuEventRecord = NULL;
static cuEventSynchronize_t p_cuEventSynchronize = NULL;
static cuEventElapsedTime_v2_t p_cuEventElapsedTime = NULL;
static cuEventDestroy_v2_t p_cuEventDestroy = NULL;

static void* g_libcublas_lt = NULL;
static void* g_libcublas = NULL;
static cublasCreate_v2_t p_cublasCreate = NULL;
static cublasDestroy_v2_t p_cublasDestroy = NULL;
static cublasSetStream_v2_t p_cublasSetStream = NULL;
static cublasSgemm_v2_t p_cublasSgemm = NULL;
static cublasGemmEx_t p_cublasGemmEx = NULL;

#define LOAD_SYM(dst, name) do { \
    dst = dlsym(g_libcuda, name); \
    if (!dst) { fprintf(stderr, "rcuda: missing symbol %s\n", name); return -100; } \
} while (0)

int32_t rcuda_init(uint32_t flags) {
    if (!g_libcuda) {
        g_libcuda = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOW);
        if (!g_libcuda) {
            g_libcuda = dlopen("libcuda.so.1", RTLD_NOW);
        }
        if (!g_libcuda) {
            fprintf(stderr, "rcuda: dlopen libcuda.so.1 failed: %s\n", dlerror());
            return -1;
        }
        LOAD_SYM(p_cuInit, "cuInit");
        LOAD_SYM(p_cuDeviceGetCount, "cuDeviceGetCount");
        LOAD_SYM(p_cuDeviceGet, "cuDeviceGet");
        LOAD_SYM(p_cuCtxCreate, "cuCtxCreate_v2");
        LOAD_SYM(p_cuCtxDestroy, "cuCtxDestroy_v2");
        LOAD_SYM(p_cuCtxSynchronize, "cuCtxSynchronize");
        LOAD_SYM(p_cuModuleLoadData, "cuModuleLoadData");
        LOAD_SYM(p_cuModuleGetFunction, "cuModuleGetFunction");
        LOAD_SYM(p_cuModuleUnload, "cuModuleUnload");
        LOAD_SYM(p_cuMemAlloc, "cuMemAlloc_v2");
        LOAD_SYM(p_cuMemFree, "cuMemFree_v2");
        p_cuMemAllocAsync = (cuMemAllocAsync_t)dlsym(g_libcuda, "cuMemAllocAsync");
        p_cuMemFreeAsync = (cuMemFreeAsync_t)dlsym(g_libcuda, "cuMemFreeAsync");
        LOAD_SYM(p_cuMemHostAlloc, "cuMemHostAlloc");
        LOAD_SYM(p_cuMemFreeHost, "cuMemFreeHost");
        p_cuMemGetInfo = (cuMemGetInfo_v2_t)dlsym(g_libcuda, "cuMemGetInfo_v2");
        LOAD_SYM(p_cuMemsetD8, "cuMemsetD8_v2");
        LOAD_SYM(p_cuMemsetD8Async, "cuMemsetD8Async");
        LOAD_SYM(p_cuMemcpyHtoD, "cuMemcpyHtoD_v2");
        LOAD_SYM(p_cuMemcpyDtoH, "cuMemcpyDtoH_v2");
        LOAD_SYM(p_cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
        LOAD_SYM(p_cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
        LOAD_SYM(p_cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2");
        LOAD_SYM(p_cuLaunchKernel, "cuLaunchKernel");
        LOAD_SYM(p_cuStreamCreate, "cuStreamCreate");
        LOAD_SYM(p_cuStreamSynchronize, "cuStreamSynchronize");
        LOAD_SYM(p_cuStreamDestroy, "cuStreamDestroy_v2");
        LOAD_SYM(p_cuStreamWaitEvent, "cuStreamWaitEvent");
        LOAD_SYM(p_cuStreamBeginCapture, "cuStreamBeginCapture_v2");
        LOAD_SYM(p_cuStreamEndCapture, "cuStreamEndCapture");
        LOAD_SYM(p_cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
        LOAD_SYM(p_cuGraphUpload, "cuGraphUpload");
        LOAD_SYM(p_cuGraphLaunch, "cuGraphLaunch");
        LOAD_SYM(p_cuGraphExecDestroy, "cuGraphExecDestroy");
        LOAD_SYM(p_cuGraphDestroy, "cuGraphDestroy");
        LOAD_SYM(p_cuEventCreate, "cuEventCreate");
        LOAD_SYM(p_cuEventRecord, "cuEventRecord");
        LOAD_SYM(p_cuEventSynchronize, "cuEventSynchronize");
        p_cuEventElapsedTime = (cuEventElapsedTime_v2_t)dlsym(g_libcuda, "cuEventElapsedTime_v2");
        if (!p_cuEventElapsedTime) {
            LOAD_SYM(p_cuEventElapsedTime, "cuEventElapsedTime");
        }
        LOAD_SYM(p_cuEventDestroy, "cuEventDestroy_v2");
    }
    return (int32_t)p_cuInit(flags);
}

int32_t rcuda_device_count(void) {
    int cnt = 0;
    CUresult r = p_cuDeviceGetCount(&cnt);
    return (r == 0) ? (int32_t)cnt : -(int32_t)r - 1000;
}

uint64_t rcuda_ctx_create(uint32_t flags, int32_t ordinal) {
    CUdevice dev = 0;
    CUresult r = p_cuDeviceGet(&dev, ordinal);
    if (r != 0) return 0;
    CUcontext ctx = NULL;
    r = p_cuCtxCreate(&ctx, flags, dev);
    if (r != 0) return 0;
    return (uint64_t)(uintptr_t)ctx;
}

int32_t rcuda_ctx_destroy(uint64_t ctx) {
    return (int32_t)p_cuCtxDestroy((CUcontext)(uintptr_t)ctx);
}

int32_t rcuda_ctx_sync(void) {
    return (int32_t)p_cuCtxSynchronize();
}

uint64_t rcuda_stream_create(uint32_t flags) {
    CUstream st = NULL;
    CUresult r = p_cuStreamCreate(&st, flags);
    if (r != 0) return 0;
    return (uint64_t)(uintptr_t)st;
}

int32_t rcuda_stream_sync(uint64_t stream) {
    return (int32_t)p_cuStreamSynchronize((CUstream)(uintptr_t)stream);
}

int32_t rcuda_stream_destroy(uint64_t stream) {
    return (int32_t)p_cuStreamDestroy((CUstream)(uintptr_t)stream);
}

int32_t rcuda_stream_wait_event(uint64_t stream, uint64_t ev, uint32_t flags) {
    return (int32_t)p_cuStreamWaitEvent((CUstream)(uintptr_t)stream, (CUevent)(uintptr_t)ev, flags);
}

uint64_t rcuda_event_create(uint32_t flags) {
    CUevent ev = NULL;
    CUresult r = p_cuEventCreate(&ev, flags);
    if (r != 0) return 0;
    return (uint64_t)(uintptr_t)ev;
}

int32_t rcuda_event_record(uint64_t ev, uint64_t stream) {
    return (int32_t)p_cuEventRecord((CUevent)(uintptr_t)ev, (CUstream)(uintptr_t)stream);
}

int32_t rcuda_event_sync(uint64_t ev) {
    return (int32_t)p_cuEventSynchronize((CUevent)(uintptr_t)ev);
}

float rcuda_event_elapsed_ms(uint64_t ev_start, uint64_t ev_end) {
    float ms = 0.0f;
    p_cuEventElapsedTime(&ms, (CUevent)(uintptr_t)ev_start, (CUevent)(uintptr_t)ev_end);
    return ms;
}

int32_t rcuda_event_destroy(uint64_t ev) {
    return (int32_t)p_cuEventDestroy((CUevent)(uintptr_t)ev);
}

uint64_t rcuda_module_load_ptx(const uint8_t* ptx, size_t len) {
    char* buf = (char*)malloc(len + 1);
    if (!buf) return 0;
    memcpy(buf, ptx, len);
    buf[len] = '\0';
    CUmodule mod = NULL;
    CUresult r = p_cuModuleLoadData(&mod, buf);
    free(buf);
    if (r != 0) {
        fprintf(stderr, "rcuda: cuModuleLoadData failed: %d\n", r);
        return 0;
    }
    return (uint64_t)(uintptr_t)mod;
}

uint64_t rcuda_module_load_ptx_file(const uint8_t* path, size_t path_len) {
    char pbuf[1024];
    if (path_len >= sizeof(pbuf)) return 0;
    memcpy(pbuf, path, path_len);
    pbuf[path_len] = '\0';
    FILE* f = fopen(pbuf, "rb");
    if (!f) {
        fprintf(stderr, "rcuda: cannot open PTX file %s\n", pbuf);
        return 0;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        return 0;
    }
    char* buf = (char*)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return 0;
    }
    size_t nread = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[nread] = '\0';
    CUmodule mod = NULL;
    CUresult r = p_cuModuleLoadData(&mod, buf);
    free(buf);
    if (r != 0) {
        fprintf(stderr, "rcuda: cuModuleLoadData(%s) failed: %d\n", pbuf, r);
        return 0;
    }
    return (uint64_t)(uintptr_t)mod;
}

uint64_t rcuda_module_get_func(uint64_t mod, const uint8_t* name, size_t len) {
    char buf[256];
    if (len >= sizeof(buf)) return 0;
    memcpy(buf, name, len);
    buf[len] = '\0';
    CUfunction fn = NULL;
    CUresult r = p_cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)mod, buf);
    if (r != 0) {
        fprintf(stderr, "rcuda: cuModuleGetFunction(%s) failed: %d\n", buf, r);
        return 0;
    }
    return (uint64_t)(uintptr_t)fn;
}

int32_t rcuda_module_unload(uint64_t mod) {
    return (int32_t)p_cuModuleUnload((CUmodule)(uintptr_t)mod);
}

uint64_t rcuda_mem_alloc(size_t bytes) {
    CUdeviceptr dptr = 0;
    CUresult r = p_cuMemAlloc(&dptr, bytes);
    if (r != 0) return 0;
    return (uint64_t)dptr;
}

uint64_t rcuda_mem_alloc_zero(size_t bytes) {
    CUdeviceptr dptr = 0;
    CUresult r = p_cuMemAlloc(&dptr, bytes);
    if (r != 0) return 0;
    if (bytes > 0) {
        r = p_cuMemsetD8(dptr, 0, bytes);
        if (r != 0) {
            p_cuMemFree(dptr);
            return 0;
        }
    }
    return (uint64_t)dptr;
}

int32_t rcuda_mem_free(uint64_t dptr) {
    if (dptr == 0) return 0;
    return (int32_t)p_cuMemFree((CUdeviceptr)dptr);
}

uint64_t rcuda_mem_alloc_async(size_t bytes, uint64_t stream) {
    CUdeviceptr dptr = 0;
    CUresult r;
    if (p_cuMemAllocAsync) {
        r = p_cuMemAllocAsync(&dptr, bytes, (CUstream)(uintptr_t)stream);
    } else {
        r = p_cuMemAlloc(&dptr, bytes);
    }
    if (r != 0) return 0;
    return (uint64_t)dptr;
}

int32_t rcuda_mem_free_async(uint64_t dptr, uint64_t stream) {
    if (dptr == 0) return 0;
    if (p_cuMemFreeAsync) {
        return (int32_t)p_cuMemFreeAsync((CUdeviceptr)dptr, (CUstream)(uintptr_t)stream);
    }
    return (int32_t)p_cuMemFree((CUdeviceptr)dptr);
}

uint64_t rcuda_mem_get_free_bytes(void) {
    if (!p_cuMemGetInfo) return 0;
    size_t free_b = 0, total_b = 0;
    if (p_cuMemGetInfo(&free_b, &total_b) != 0) return 0;
    return (uint64_t)free_b;
}

int32_t rcuda_memset_zero_async(uint64_t dptr, size_t bytes, uint64_t stream) {
    if (bytes == 0) return 0;
    if (stream != 0) {
        return (int32_t)p_cuMemsetD8Async((CUdeviceptr)dptr, 0, bytes, (CUstream)(uintptr_t)stream);
    }
    return (int32_t)p_cuMemsetD8((CUdeviceptr)dptr, 0, bytes);
}

// ---------- Pinned (page-locked) host memory ----------

uint64_t rcuda_pinned_alloc(size_t bytes, uint32_t flags) {
    void* ptr = NULL;
    CUresult r = p_cuMemHostAlloc(&ptr, bytes, flags);
    if (r != 0) return 0;
    return (uint64_t)(uintptr_t)ptr;
}

int32_t rcuda_pinned_free(uint64_t hptr) {
    if (hptr == 0) return 0;
    return (int32_t)p_cuMemFreeHost((void*)(uintptr_t)hptr);
}

int32_t rcuda_pinned_copy_from_f32(uint64_t hptr, const float* src, size_t len) {
    if (hptr == 0) return -1;
    memcpy((void*)(uintptr_t)hptr, src, len * sizeof(float));
    return 0;
}

int32_t rcuda_pinned_copy_to_f32(float* dst, size_t len, uint64_t hptr) {
    if (hptr == 0) return -1;
    memcpy(dst, (const void*)(uintptr_t)hptr, len * sizeof(float));
    return 0;
}

int32_t rcuda_htod_pinned_async(uint64_t dst_dev, uint64_t src_host_ptr, size_t bytes, uint64_t stream) {
    return (int32_t)p_cuMemcpyHtoDAsync(
        (CUdeviceptr)dst_dev, (const void*)(uintptr_t)src_host_ptr, bytes, (CUstream)(uintptr_t)stream
    );
}

int32_t rcuda_dtoh_pinned_async(uint64_t dst_host_ptr, uint64_t src_dev, size_t bytes, uint64_t stream) {
    return (int32_t)p_cuMemcpyDtoHAsync(
        (void*)(uintptr_t)dst_host_ptr, (CUdeviceptr)src_dev, bytes, (CUstream)(uintptr_t)stream
    );
}

// ---------- Typed H2D / D2H / D2D transfers ----------

#define DEFINE_HTOD_DTOH(sfx, ctype) \
int32_t rcuda_htod_##sfx(uint64_t dst, const ctype* src, size_t len, uint64_t stream) { \
    size_t bytes = len * sizeof(ctype); \
    if (stream != 0) { \
        return (int32_t)p_cuMemcpyHtoDAsync((CUdeviceptr)dst, src, bytes, (CUstream)(uintptr_t)stream); \
    } \
    return (int32_t)p_cuMemcpyHtoD((CUdeviceptr)dst, src, bytes); \
} \
int32_t rcuda_dtoh_##sfx(ctype* dst, size_t len, uint64_t src, uint64_t stream) { \
    size_t bytes = len * sizeof(ctype); \
    if (stream != 0) { \
        return (int32_t)p_cuMemcpyDtoHAsync(dst, (CUdeviceptr)src, bytes, (CUstream)(uintptr_t)stream); \
    } \
    return (int32_t)p_cuMemcpyDtoH(dst, (CUdeviceptr)src, bytes); \
}

DEFINE_HTOD_DTOH(u8, uint8_t)
DEFINE_HTOD_DTOH(u16, uint16_t)
DEFINE_HTOD_DTOH(i32, int32_t)
DEFINE_HTOD_DTOH(u32, uint32_t)
DEFINE_HTOD_DTOH(u64, uint64_t)
DEFINE_HTOD_DTOH(f32, float)
DEFINE_HTOD_DTOH(f64, double)

int32_t rcuda_dtod_async(uint64_t dst, uint64_t src, size_t bytes, uint64_t stream) {
    return (int32_t)p_cuMemcpyDtoDAsync((CUdeviceptr)dst, (CUdeviceptr)src, bytes, (CUstream)(uintptr_t)stream);
}

// ---------- CUDA Graphs ----------

int32_t rcuda_stream_begin_capture(uint64_t stream, uint32_t mode) {
    return (int32_t)p_cuStreamBeginCapture((CUstream)(uintptr_t)stream, (int)mode);
}

uint64_t rcuda_stream_end_capture_and_instantiate(uint64_t stream) {
    CUgraph graph = NULL;
    CUresult r = p_cuStreamEndCapture((CUstream)(uintptr_t)stream, &graph);
    if (r != 0 || !graph) return 0;
    CUgraphExec exec = NULL;
    r = p_cuGraphInstantiateWithFlags(&exec, graph, 0);
    p_cuGraphDestroy(graph);
    if (r != 0 || !exec) return 0;
    r = p_cuGraphUpload(exec, (CUstream)(uintptr_t)stream);
    if (r != 0) {
        p_cuGraphExecDestroy(exec);
        return 0;
    }
    return (uint64_t)(uintptr_t)exec;
}

int32_t rcuda_graph_launch(uint64_t exec, uint64_t stream) {
    return (int32_t)p_cuGraphLaunch((CUgraphExec)(uintptr_t)exec, (CUstream)(uintptr_t)stream);
}

int32_t rcuda_graph_exec_destroy(uint64_t exec) {
    if (exec == 0) return 0;
    return (int32_t)p_cuGraphExecDestroy((CUgraphExec)(uintptr_t)exec);
}

// ---------- Generic zero-alloc kernel launcher (up to 24 args, 1D/2D/3D, smem) ----------

struct RcKernelArgs {
    uint64_t slots[24];
    uint32_t count;
    uint32_t _pad;
};

int32_t rcuda_launch_generic(
    uint64_t func,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t shared_mem,
    uint64_t stream,
    const struct RcKernelArgs* a
) {
    void* params[24];
    uint64_t local[24];
    uint32_t n = a->count > 24 ? 24 : a->count;
    for (uint32_t i = 0; i < n; ++i) {
        local[i] = a->slots[i];
        params[i] = &local[i];
    }
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, gy, gz, bx, by, bz, shared_mem,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

// ---------- Lazy cuBLAS (SGEMM FP32 + GemmEx FP16 Tensor Cores) ----------

static int load_cublas_once(void) {
    if (g_libcublas) return 0;
    const char* lt_paths[] = {
        "/home/odin/ComfyUI/venv/lib/python3.14/site-packages/nvidia/cu13/lib/libcublasLt.so.13",
        "/home/odin/.venvs/lab02_gpu/lib/python3.14/site-packages/nvidia/cu13/lib/libcublasLt.so.13",
        "libcublasLt.so.13",
        "libcublasLt.so.12",
        "libcublasLt.so",
        NULL
    };
    for (int i = 0; lt_paths[i] && !g_libcublas_lt; ++i) {
        g_libcublas_lt = dlopen(lt_paths[i], RTLD_NOW | RTLD_GLOBAL);
    }
    const char* blas_paths[] = {
        "/home/odin/ComfyUI/venv/lib/python3.14/site-packages/nvidia/cu13/lib/libcublas.so.13",
        "/home/odin/.venvs/lab02_gpu/lib/python3.14/site-packages/nvidia/cu13/lib/libcublas.so.13",
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so",
        NULL
    };
    for (int i = 0; blas_paths[i] && !g_libcublas; ++i) {
        g_libcublas = dlopen(blas_paths[i], RTLD_NOW);
    }
    if (!g_libcublas) {
        fprintf(stderr, "rcuda: dlopen libcublas failed: %s\n", dlerror());
        return -1;
    }
    p_cublasCreate = (cublasCreate_v2_t)dlsym(g_libcublas, "cublasCreate_v2");
    p_cublasDestroy = (cublasDestroy_v2_t)dlsym(g_libcublas, "cublasDestroy_v2");
    p_cublasSetStream = (cublasSetStream_v2_t)dlsym(g_libcublas, "cublasSetStream_v2");
    p_cublasSgemm = (cublasSgemm_v2_t)dlsym(g_libcublas, "cublasSgemm_v2");
    p_cublasGemmEx = (cublasGemmEx_t)dlsym(g_libcublas, "cublasGemmEx");
    if (!p_cublasCreate || !p_cublasDestroy || !p_cublasSetStream || !p_cublasSgemm || !p_cublasGemmEx) {
        fprintf(stderr, "rcuda: missing cuBLAS symbol\n");
        return -2;
    }
    return 0;
}

struct RcGemmArgs {
    int32_t transa;
    int32_t transb;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t lda;
    int32_t ldb;
    int32_t ldc;
    float alpha;
    float beta;
    uint64_t a;
    uint64_t b;
    uint64_t c;
};

uint64_t rcuda_cublas_create(uint64_t stream) {
    if (load_cublas_once() != 0) return 0;
    cublasHandle_t h = NULL;
    if (p_cublasCreate(&h) != 0 || !h) return 0;
    if (stream != 0) {
        p_cublasSetStream(h, (CUstream)(uintptr_t)stream);
    }
    return (uint64_t)(uintptr_t)h;
}

int32_t rcuda_cublas_set_stream(uint64_t handle, uint64_t stream) {
    if (!p_cublasSetStream || handle == 0) return -1;
    return (int32_t)p_cublasSetStream((cublasHandle_t)(uintptr_t)handle, (CUstream)(uintptr_t)stream);
}

int32_t rcuda_cublas_destroy(uint64_t handle) {
    if (!p_cublasDestroy || handle == 0) return 0;
    return (int32_t)p_cublasDestroy((cublasHandle_t)(uintptr_t)handle);
}

int32_t rcuda_cublas_sgemm(uint64_t handle, const struct RcGemmArgs* g) {
    float alpha = g->alpha;
    float beta = g->beta;
    return (int32_t)p_cublasSgemm(
        (cublasHandle_t)(uintptr_t)handle,
        g->transa, g->transb,
        g->m, g->n, g->k,
        &alpha,
        (const float*)(uintptr_t)g->a, g->lda,
        (const float*)(uintptr_t)g->b, g->ldb,
        &beta,
        (float*)(uintptr_t)g->c, g->ldc
    );
}

// FP16 inputs/outputs, FP32 accumulation on Tensor Cores (CUDA_R_16F=2, CUBLAS_COMPUTE_32F=68, TENSOR_OP=99)
int32_t rcuda_cublas_gemm_f16_acc32(uint64_t handle, const struct RcGemmArgs* g) {
    float alpha = g->alpha;
    float beta = g->beta;
    return (int32_t)p_cublasGemmEx(
        (cublasHandle_t)(uintptr_t)handle,
        g->transa, g->transb,
        g->m, g->n, g->k,
        &alpha,
        (const void*)(uintptr_t)g->a, 2, g->lda,
        (const void*)(uintptr_t)g->b, 2, g->ldb,
        &beta,
        (void*)(uintptr_t)g->c, 2, g->ldc,
        68, 99
    );
}

// FP16 inputs/outputs, FP16 accumulation on Tensor Cores (CUDA_R_16F=2, CUBLAS_COMPUTE_16F=64, TENSOR_OP=99)
int32_t rcuda_cublas_gemm_f16_acc16(uint64_t handle, const struct RcGemmArgs* g) {
    uint16_t alpha_h = (g->alpha == 1.0f) ? 0x3C00u : 0x0000u;
    uint16_t beta_h  = (g->beta  == 1.0f) ? 0x3C00u : 0x0000u;
    return (int32_t)p_cublasGemmEx(
        (cublasHandle_t)(uintptr_t)handle,
        g->transa, g->transb,
        g->m, g->n, g->k,
        &alpha_h,
        (const void*)(uintptr_t)g->a, 2, g->lda,
        (const void*)(uintptr_t)g->b, 2, g->ldb,
        &beta_h,
        (void*)(uintptr_t)g->c, 2, g->ldc,
        64, 99
    );
}

// ---------- Binary float32 file reader (for EX13 HDR PSNR reference) ----------

int32_t rcuda_file_read_f32(const uint8_t* path, size_t path_len, float* dst, size_t len) {
    char pbuf[1024];
    if (path_len >= sizeof(pbuf)) return -1;
    memcpy(pbuf, path, path_len);
    pbuf[path_len] = '\0';
    FILE* f = fopen(pbuf, "rb");
    if (!f) return -2;
    size_t got = fread(dst, sizeof(float), len, f);
    fclose(f);
    return (got == len) ? 0 : -3;
}

// ---------- Fixed-arity kernel launchers preserved for LAB-05 compatibility ----------

int32_t rcuda_launch_3ptr_u32(
    uint64_t func, uint32_t gx, uint32_t bx, uint64_t stream,
    uint64_t p0, uint64_t p1, uint64_t p2, uint32_t n
) {
    void* params[4] = { &p0, &p1, &p2, &n };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, 1, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

struct Ex02Args {
    uint64_t y_in;
    uint64_t x;
    uint64_t y_out;
    uint64_t alpha;
    uint64_t beta;
    uint64_t gamma;
    uint64_t scale_ptr;
    int32_t step_k;
    int32_t n;
};

int32_t rcuda_launch_ex02(
    uint64_t func, uint32_t gx, uint32_t bx, uint64_t stream,
    const struct Ex02Args* a
) {
    uint64_t p0 = a->y_in, p1 = a->x, p2 = a->y_out;
    uint64_t p3 = a->alpha, p4 = a->beta, p5 = a->gamma, p6 = a->scale_ptr;
    int32_t k = a->step_k, n = a->n;
    void* params[9] = { &p0, &p1, &p2, &p3, &p4, &p5, &p6, &k, &n };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, 1, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

struct Ex10WriteArgs {
    uint64_t k_tab;
    uint64_t v_tab;
    uint64_t k_pool;
    uint64_t v_pool;
    uint64_t tab_idx;
    uint64_t phys_blk;
    uint64_t blk_off;
    float layer_scale;
    int32_t layer_idx;
    int32_t n_tokens;
    int32_t _pad;
};

int32_t rcuda_launch_ex10_write(
    uint64_t func, uint32_t gx, uint32_t gy, uint32_t bx, uint64_t stream,
    const struct Ex10WriteArgs* a
) {
    uint64_t p0 = a->k_tab, p1 = a->v_tab, p2 = a->k_pool, p3 = a->v_pool;
    uint64_t p4 = a->tab_idx, p5 = a->phys_blk, p6 = a->blk_off;
    float sc = a->layer_scale;
    int32_t li = a->layer_idx, nt = a->n_tokens;
    void* params[10] = { &p0, &p1, &p2, &p3, &p4, &p5, &p6, &sc, &li, &nt };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, gy, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

struct Ex10AttnArgs {
    uint64_t q_tab;
    uint64_t k_pool;
    uint64_t v_pool;
    uint64_t tab_idx;
    uint64_t block_table;
    uint64_t ctx_lens;
    uint64_t req_ids;
    uint64_t out;
    uint64_t req_sum;
    uint64_t req_l2;
    float layer_scale;
    float inv_sqrt_d;
    int32_t layer_idx;
    int32_t max_blks;
    int32_t pool_blocks;
    int32_t accum_stats;
};

int32_t rcuda_launch_ex10_attn(
    uint64_t func, uint32_t gx, uint32_t gy, uint32_t bx, uint64_t stream,
    const struct Ex10AttnArgs* a
) {
    uint64_t p0 = a->q_tab, p1 = a->k_pool, p2 = a->v_pool, p3 = a->tab_idx;
    uint64_t p4 = a->block_table, p5 = a->ctx_lens, p6 = a->req_ids;
    uint64_t p7 = a->out, p8 = a->req_sum, p9 = a->req_l2;
    float sc = a->layer_scale, isd = a->inv_sqrt_d;
    int32_t li = a->layer_idx, mb = a->max_blks, pb = a->pool_blocks, acc = a->accum_stats;
    void* params[16] = { &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, &p8, &p9, &sc, &isd, &li, &mb, &pb, &acc };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, gy, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

int32_t rcuda_launch_ex11_gen_mat(
    uint64_t func, uint32_t gx, uint32_t bx, uint64_t stream,
    uint64_t out, uint64_t n, uint64_t mul, uint64_t seed_off, float scale
) {
    void* params[5] = { &out, &n, &mul, &seed_off, &scale };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, 1, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

int32_t rcuda_launch_1ptr(uint64_t func, uint32_t gx, uint32_t bx, uint64_t stream, uint64_t p0) {
    void* params[1] = { &p0 };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, 1, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

int32_t rcuda_launch_2ptr(uint64_t func, uint32_t gx, uint32_t bx, uint64_t stream, uint64_t p0, uint64_t p1) {
    void* params[2] = { &p0, &p1 };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, 1, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

int32_t rcuda_launch_2ptr_i32(
    uint64_t func, uint32_t gx, uint32_t bx, uint64_t stream,
    uint64_t p0, uint64_t p1, int32_t a0
) {
    void* params[3] = { &p0, &p1, &a0 };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, 1, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

int32_t rcuda_launch_3ptr_i32(
    uint64_t func, uint32_t gx, uint32_t bx, uint64_t stream,
    uint64_t p0, uint64_t p1, uint64_t p2, int32_t a0
) {
    void* params[4] = { &p0, &p1, &p2, &a0 };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, 1, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

int32_t rcuda_launch_4ptr_3i32(
    uint64_t func, uint32_t gx, uint32_t gy, uint32_t bx, uint64_t stream,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    int32_t a0, int32_t a1, int32_t a2
) {
    void* params[7] = { &p0, &p1, &p2, &p3, &a0, &a1, &a2 };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, gy, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

int32_t rcuda_launch_5ptr(
    uint64_t func, uint32_t gx, uint32_t gy, uint32_t bx, uint64_t stream,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4
) {
    void* params[5] = { &p0, &p1, &p2, &p3, &p4 };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, gy, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

struct Ex11RopeArgs {
    uint64_t q;
    uint64_t k;
    uint64_t v;
    uint64_t k_cache;
    uint64_t v_cache;
    uint64_t cos_tab;
    uint64_t sin_tab;
    uint64_t pos_ptr;
};

int32_t rcuda_launch_ex11_rope(
    uint64_t func, uint32_t gx, uint32_t gy, uint32_t bx, uint64_t stream,
    const struct Ex11RopeArgs* a
) {
    uint64_t p0 = a->q, p1 = a->k, p2 = a->v, p3 = a->k_cache;
    uint64_t p4 = a->v_cache, p5 = a->cos_tab, p6 = a->sin_tab, p7 = a->pos_ptr;
    void* params[8] = { &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7 };
    return (int32_t)p_cuLaunchKernel(
        (CUfunction)(uintptr_t)func, gx, gy, 1, bx, 1, 1, 0,
        (CUstream)(uintptr_t)stream, params, NULL
    );
}

// ---------- Host /proc/self/status RSS & HWM reader ----------

static uint64_t read_status_kb(const char* prefix) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t plen = strlen(prefix);
    uint64_t val = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, prefix, plen) == 0) {
            val = strtoull(line + plen, NULL, 10);
            break;
        }
    }
    fclose(f);
    return val;
}

uint64_t rcuda_vm_rss_kb(void) {
    return read_status_kb("VmRSS:");
}

uint64_t rcuda_vm_hwm_kb(void) {
    return read_status_kb("VmHWM:");
}
