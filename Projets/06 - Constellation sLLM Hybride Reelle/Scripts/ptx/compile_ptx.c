#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

typedef void* nvrtcProgram;
typedef int nvrtcResult;
typedef nvrtcResult (*nvrtcCreateProgram_t)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
typedef nvrtcResult (*nvrtcCompileProgram_t)(nvrtcProgram, int, const char* const*);
typedef nvrtcResult (*nvrtcGetPTXSize_t)(nvrtcProgram, size_t*);
typedef nvrtcResult (*nvrtcGetPTX_t)(nvrtcProgram, char*);
typedef nvrtcResult (*nvrtcGetProgramLogSize_t)(nvrtcProgram, size_t*);
typedef nvrtcResult (*nvrtcGetProgramLog_t)(nvrtcProgram, char*);
typedef nvrtcResult (*nvrtcDestroyProgram_t)(nvrtcProgram*);
typedef nvrtcResult (*nvrtcVersion_t)(int*, int*);

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <libnvrtc.so> <in.cu> <out.ptx> [include_dir]\n", argv[0]);
        return 1;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 2;
    }
    nvrtcVersion_t p_ver = (nvrtcVersion_t)dlsym(h, "nvrtcVersion");
    int maj = 0, min = 0;
    if (p_ver) {
        p_ver(&maj, &min);
        fprintf(stderr, "NVRTC version: %d.%d\n", maj, min);
    }

    FILE* f = fopen(argv[2], "rb");
    if (!f) { perror("fopen in"); return 3; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* src = (char*)malloc((size_t)sz + 1);
    if (fread(src, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read\n");
        fclose(f);
        free(src);
        return 3;
    }
    src[sz] = '\0';
    fclose(f);

    nvrtcCreateProgram_t p_create = (nvrtcCreateProgram_t)dlsym(h, "nvrtcCreateProgram");
    nvrtcCompileProgram_t p_compile = (nvrtcCompileProgram_t)dlsym(h, "nvrtcCompileProgram");
    nvrtcGetPTXSize_t p_ptx_sz = (nvrtcGetPTXSize_t)dlsym(h, "nvrtcGetPTXSize");
    nvrtcGetPTX_t p_ptx = (nvrtcGetPTX_t)dlsym(h, "nvrtcGetPTX");
    nvrtcGetProgramLogSize_t p_log_sz = (nvrtcGetProgramLogSize_t)dlsym(h, "nvrtcGetProgramLogSize");
    nvrtcGetProgramLog_t p_log = (nvrtcGetProgramLog_t)dlsym(h, "nvrtcGetProgramLog");
    nvrtcDestroyProgram_t p_destroy = (nvrtcDestroyProgram_t)dlsym(h, "nvrtcDestroyProgram");

    nvrtcProgram prog = NULL;
    int r = p_create(&prog, src, argv[2], 0, NULL, NULL);
    if (r != 0) { fprintf(stderr, "nvrtcCreateProgram failed: %d\n", r); return 4; }

    const char* opts[4];
    int n_opts = 0;
    opts[n_opts++] = "--gpu-architecture=compute_86";
    char inc_opt[512];
    if (argc >= 5 && argv[4][0] != '\0') {
        snprintf(inc_opt, sizeof(inc_opt), "-I%s", argv[4]);
        opts[n_opts++] = inc_opt;
    }

    r = p_compile(prog, n_opts, opts);
    size_t lsz = 0;
    p_log_sz(prog, &lsz);
    if (lsz > 1) {
        char* log = (char*)malloc(lsz);
        p_log(prog, log);
        fprintf(stderr, "NVRTC log:\n%s\n", log);
        free(log);
    }
    if (r != 0) { fprintf(stderr, "nvrtcCompileProgram failed: %d\n", r); return 5; }

    size_t psz = 0;
    p_ptx_sz(prog, &psz);
    char* ptx = (char*)malloc(psz);
    p_ptx(prog, ptx);

    FILE* out = fopen(argv[3], "wb");
    if (!out) { perror("fopen out"); return 6; }
    fwrite(ptx, 1, (psz > 0 && ptx[psz - 1] == '\0') ? psz - 1 : psz, out);
    fclose(out);
    fprintf(stderr, "Compiled %s -> %s (%zu bytes)\n", argv[2], argv[3], psz);

    p_destroy(&prog);
    free(ptx);
    free(src);
    return 0;
}
