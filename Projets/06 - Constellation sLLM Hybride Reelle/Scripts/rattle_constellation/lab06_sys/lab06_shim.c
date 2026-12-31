// lab06_shim.c — Thin Voie-A C shim for Rattle proved-o3 in LAB-06:
//   1. FFI dlopen bridge into Rust cdylib (liblab06_ffi_cdylib.so) — zero-copy in-process
//   2. POSIX SHM (/dev/shm) atomic ring-buffer worker bridge
//   3. Unix Domain Socket (AF_UNIX SOCK_STREAM) binary worker bridge
//   4. mmap file loader (GGUF / SafeTensors) + posix_fadvise
//   5. Monotonic ns clock & /proc/self/status RSS/HWM reader

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static inline long lab06_futex_wait(uint32_t* addr, uint32_t expected) {
    return syscall(SYS_futex, addr, FUTEX_WAIT, expected, NULL, NULL, 0);
}

static inline long lab06_futex_wake(uint32_t* addr, int count) {
    return syscall(SYS_futex, addr, FUTEX_WAKE, count, NULL, NULL, 0);
}

// ============================================================================
// 1. FFI in-process bridge into Rust cdylib (liblab06_ffi_cdylib.so)
// ============================================================================

typedef uint64_t (*rust_noop_t)(uint64_t);
typedef uint64_t (*rust_stage_work_t)(const float*, float*, size_t, uint32_t);
typedef float (*rust_dot_f32_t)(const float*, const float*, size_t);

static void* g_rust_lib = NULL;
static rust_noop_t p_rust_noop = NULL;
static rust_stage_work_t p_rust_stage_work = NULL;
static rust_dot_f32_t p_rust_dot_f32 = NULL;

int32_t lab06_ffi_load(const uint8_t* path, size_t path_len) {
    char pbuf[1024];
    if (path_len == 0 || path_len >= sizeof(pbuf)) return -1;
    memcpy(pbuf, path, path_len);
    pbuf[path_len] = '\0';
    g_rust_lib = dlopen(pbuf, RTLD_NOW | RTLD_LOCAL);
    if (!g_rust_lib) {
        fprintf(stderr, "lab06_ffi_load(%s) failed: %s\n", pbuf, dlerror());
        return -2;
    }
    p_rust_noop = (rust_noop_t)dlsym(g_rust_lib, "lab06_rust_noop");
    p_rust_stage_work = (rust_stage_work_t)dlsym(g_rust_lib, "lab06_rust_stage_work");
    p_rust_dot_f32 = (rust_dot_f32_t)dlsym(g_rust_lib, "lab06_rust_dot_f32");
    if (!p_rust_noop || !p_rust_stage_work || !p_rust_dot_f32) {
        fprintf(stderr, "lab06_ffi_load: missing symbols\n");
        return -3;
    }
    return 0;
}

uint64_t lab06_ffi_noop(uint64_t x) {
    return p_rust_noop ? p_rust_noop(x) : 0;
}

uint64_t lab06_ffi_stage_work(
    const float* in_ptr, size_t in_len,
    float* out_ptr, size_t out_len,
    size_t n, uint32_t work_iters
) {
    if (!p_rust_stage_work || n > in_len || n > out_len) return 0;
    return p_rust_stage_work(in_ptr, out_ptr, n, work_iters);
}

float lab06_ffi_dot_f32(
    const float* a_ptr, size_t a_len,
    const float* b_ptr, size_t b_len,
    size_t n
) {
    if (!p_rust_dot_f32 || n > a_len || n > b_len) return 0.0f;
    return p_rust_dot_f32(a_ptr, b_ptr, n);
}

// ============================================================================
// 1b. Real Master Constellation FFI Bridge (Rattle proved-o3 -> Rust cdylib)
// ============================================================================

typedef int32_t (*const_init_t)(const uint8_t*, size_t, const uint8_t*, size_t);
typedef int32_t (*const_encode_t)(size_t, float*, size_t);
typedef int32_t (*const_exec_dgpu_t)(size_t, size_t, size_t, double*, size_t);
typedef void (*const_free_t)(void);

static void* g_const_lib = NULL;
static const_init_t p_const_init = NULL;
static const_encode_t p_const_encode = NULL;
static const_exec_dgpu_t p_const_exec_dgpu = NULL;
static const_free_t p_const_free = NULL;

int32_t lab06_const_ffi_load(const uint8_t* path, size_t path_len) {
    char pbuf[1024];
    if (path_len == 0 || path_len >= sizeof(pbuf)) return -1;
    memcpy(pbuf, path, path_len);
    pbuf[path_len] = '\0';
    g_const_lib = dlopen(pbuf, RTLD_NOW | RTLD_LOCAL);
    if (!g_const_lib) {
        fprintf(stderr, "lab06_const_ffi_load(%s) failed: %s\n", pbuf, dlerror());
        return -2;
    }
    p_const_init = (const_init_t)dlsym(g_const_lib, "lab06_const_init");
    p_const_encode = (const_encode_t)dlsym(g_const_lib, "lab06_const_encode_minilm");
    p_const_exec_dgpu = (const_exec_dgpu_t)dlsym(g_const_lib, "lab06_const_exec_dgpu");
    p_const_free = (const_free_t)dlsym(g_const_lib, "lab06_const_free");
    if (!p_const_init || !p_const_encode || !p_const_exec_dgpu || !p_const_free) {
        fprintf(stderr, "lab06_const_ffi_load: missing constellation symbols\n");
        return -3;
    }
    return 0;
}

int32_t lab06_const_ffi_init(
    const uint8_t* models_dir, size_t models_len,
    const uint8_t* ptx_path, size_t ptx_len
) {
    if (!p_const_init) return -1;
    return p_const_init(models_dir, models_len, ptx_path, ptx_len);
}

int32_t lab06_const_ffi_encode(size_t q_idx, float* out_emb, size_t out_len) {
    if (!p_const_encode || out_len < 384) return -1;
    return p_const_encode(q_idx, out_emb, out_len);
}

int32_t lab06_const_ffi_exec_dgpu(
    size_t q_idx, size_t route, size_t gen_tokens,
    double* out_stats, size_t out_len
) {
    if (!p_const_exec_dgpu || out_len < 3) return -1;
    return p_const_exec_dgpu(q_idx, route, gen_tokens, out_stats, out_len);
}

void lab06_const_ffi_free(void) {
    if (p_const_free) p_const_free();
}

// ============================================================================
// 2. POSIX SHM ring-buffer (matches lab06_common::ShmHeader bit-for-bit)
// ============================================================================

#define SHM_HEADER_SIZE 64
#define SHM_MAX_FLOATS 524288
#define SHM_TOTAL_BYTES (SHM_HEADER_SIZE + SHM_MAX_FLOATS * 4 * 2)

typedef struct {
    _Atomic uint64_t seq_req;
    _Atomic uint64_t seq_resp;
    _Atomic uint64_t cmd;
    _Atomic uint64_t n_floats;
    _Atomic uint64_t work_iters;
    _Atomic uint64_t checksum;
    _Atomic uint64_t worker_ns;
    _Atomic uint64_t _pad;
} Lab06ShmHeader;

static uint8_t* g_shm_ptr = NULL;

int32_t lab06_shm_attach(const uint8_t* name, size_t name_len) {
    char nbuf[256];
    if (name_len == 0 || name_len >= sizeof(nbuf)) return -1;
    memcpy(nbuf, name, name_len);
    nbuf[name_len] = '\0';
    int fd = shm_open(nbuf, O_RDWR, 0600);
    if (fd < 0) return -2;
    void* p = mmap(NULL, SHM_TOTAL_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return -3;
    g_shm_ptr = (uint8_t*)p;
    return 0;
}

// Waits for seq_req != seen_seq, fills meta[0]=seq, meta[1]=cmd, meta[2]=n_floats, meta[3]=work_iters
uint64_t lab06_shm_wait_req(uint64_t seen_seq, uint64_t* meta, size_t meta_len) {
    if (!g_shm_ptr || meta_len < 4) return 0;
    Lab06ShmHeader* h = (Lab06ShmHeader*)g_shm_ptr;
    uint32_t spins = 0;
    uint64_t cur = 0;
    for (;;) {
        cur = atomic_load_explicit(&h->seq_req, memory_order_acquire);
        if (cur != seen_seq) break;
        if (++spins < 2000) {
            __builtin_ia32_pause();
        } else {
            sched_yield();
        }
    }
    meta[0] = cur;
    meta[1] = atomic_load_explicit(&h->cmd, memory_order_relaxed);
    meta[2] = atomic_load_explicit(&h->n_floats, memory_order_relaxed);
    meta[3] = atomic_load_explicit(&h->work_iters, memory_order_relaxed);
    return cur;
}

int32_t lab06_shm_read_in(float* dst, size_t dst_len, size_t n) {
    if (!g_shm_ptr || n > dst_len || n > SHM_MAX_FLOATS) return -1;
    memcpy(dst, g_shm_ptr + SHM_HEADER_SIZE, n * sizeof(float));
    return 0;
}

int32_t lab06_shm_commit_resp(
    const float* src, size_t src_len, size_t n,
    uint64_t seq, uint64_t checksum, uint64_t worker_ns
) {
    if (!g_shm_ptr || n > src_len || n > SHM_MAX_FLOATS) return -1;
    if (n > 0) {
        memcpy(g_shm_ptr + SHM_HEADER_SIZE + SHM_MAX_FLOATS * 4, src, n * sizeof(float));
    }
    Lab06ShmHeader* h = (Lab06ShmHeader*)g_shm_ptr;
    atomic_store_explicit(&h->checksum, checksum, memory_order_relaxed);
    atomic_store_explicit(&h->worker_ns, worker_ns, memory_order_relaxed);
    atomic_store_explicit(&h->seq_resp, seq, memory_order_release);
    return 0;
}

// Hybrid spin-then-futex wait: spins briefly (`spin_iters` pauses) for sub-us bursts,
// then sleeps cleanly in kernel via FUTEX_WAIT (0% CPU, zero core stolen from Rayon!).
// Uses lower 32 bits of seq_req as futex word and `_pad` bit 0 as worker_sleeping flag.
uint64_t lab06_shm_wait_req_futex(uint64_t seen_seq, uint64_t* meta, size_t meta_len, uint32_t spin_iters) {
    if (!g_shm_ptr || meta_len < 4) return 0;
    Lab06ShmHeader* h = (Lab06ShmHeader*)g_shm_ptr;
    uint32_t spins = 0;
    uint64_t cur = 0;
    for (;;) {
        cur = atomic_load_explicit(&h->seq_req, memory_order_acquire);
        if (cur != seen_seq) break;
        if (spins < spin_iters) {
            ++spins;
            __builtin_ia32_pause();
        } else {
            // Announce sleeping before re-checking seq_req (classic Dekker/futex protocol)
            atomic_fetch_or_explicit(&h->_pad, 1ULL, memory_order_seq_cst);
            cur = atomic_load_explicit(&h->seq_req, memory_order_acquire);
            if (cur != seen_seq) {
                atomic_fetch_and_explicit(&h->_pad, ~1ULL, memory_order_relaxed);
                break;
            }
            lab06_futex_wait((uint32_t*)&h->seq_req, (uint32_t)seen_seq);
            atomic_fetch_and_explicit(&h->_pad, ~1ULL, memory_order_relaxed);
            spins = 0;
        }
    }
    meta[0] = cur;
    meta[1] = atomic_load_explicit(&h->cmd, memory_order_relaxed);
    meta[2] = atomic_load_explicit(&h->n_floats, memory_order_relaxed);
    meta[3] = atomic_load_explicit(&h->work_iters, memory_order_relaxed);
    return cur;
}

int32_t lab06_shm_commit_resp_futex(
    const float* src, size_t src_len, size_t n,
    uint64_t seq, uint64_t checksum, uint64_t worker_ns
) {
    if (!g_shm_ptr || n > src_len || n > SHM_MAX_FLOATS) return -1;
    if (n > 0) {
        memcpy(g_shm_ptr + SHM_HEADER_SIZE + SHM_MAX_FLOATS * 4, src, n * sizeof(float));
    }
    Lab06ShmHeader* h = (Lab06ShmHeader*)g_shm_ptr;
    atomic_store_explicit(&h->checksum, checksum, memory_order_relaxed);
    atomic_store_explicit(&h->worker_ns, worker_ns, memory_order_relaxed);
    atomic_store_explicit(&h->seq_resp, seq, memory_order_seq_cst);
    // Wake client only if client announced sleeping (bit 1 of _pad)
    if (atomic_load_explicit(&h->_pad, memory_order_seq_cst) & 2ULL) {
        lab06_futex_wake((uint32_t*)&h->seq_resp, 1);
    }
    return 0;
}

void lab06_shm_detach(void) {
    if (g_shm_ptr) {
        munmap(g_shm_ptr, SHM_TOTAL_BYTES);
        g_shm_ptr = NULL;
    }
}

// ============================================================================
// 3. Unix Domain Socket (AF_UNIX SOCK_STREAM) binary server
// ============================================================================

static int read_exact_fd(int fd, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t r = read(fd, p + got, len - got);
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int write_exact_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t w = write(fd, p + sent, len - sent);
        if (w <= 0) return -1;
        sent += (size_t)w;
    }
    return 0;
}

int32_t lab06_uds_listen(const uint8_t* path, size_t path_len) {
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    if (path_len == 0 || path_len >= sizeof(addr.sun_path)) return -1;
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, path_len);
    addr.sun_path[path_len] = '\0';
    unlink(addr.sun_path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -2;
    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -3;
    }
    if (listen(fd, 8) != 0) {
        close(fd);
        return -4;
    }
    return fd;
}

int32_t lab06_uds_accept(int32_t listen_fd) {
    int conn = accept(listen_fd, NULL, NULL);
    return conn >= 0 ? conn : -1;
}

// Reads 24B header + n*4 float bytes; writes meta[0]=cmd, meta[1]=work_iters, meta[2]=n_floats
int32_t lab06_uds_recv_req(int32_t conn_fd, uint64_t* meta, size_t meta_len, float* dst, size_t dst_len) {
    if (meta_len < 3) return -1;
    uint8_t hdr[24];
    if (read_exact_fd(conn_fd, hdr, 24) != 0) return -2;
    uint32_t cmd, work_iters, n_floats;
    memcpy(&cmd, hdr + 0, 4);
    memcpy(&work_iters, hdr + 4, 4);
    memcpy(&n_floats, hdr + 8, 4);
    meta[0] = (uint64_t)cmd;
    meta[1] = (uint64_t)work_iters;
    meta[2] = (uint64_t)n_floats;
    if (cmd == 99) return 1;
    if ((size_t)n_floats > dst_len) return -3;
    if (n_floats > 0) {
        if (read_exact_fd(conn_fd, dst, (size_t)n_floats * 4) != 0) return -4;
    }
    return 0;
}

int32_t lab06_uds_send_resp(
    int32_t conn_fd, uint32_t cmd, uint32_t worker_ns, uint64_t checksum,
    const float* src, size_t src_len, size_t n
) {
    if (n > src_len) return -1;
    uint8_t hdr[24];
    uint32_t n32 = (uint32_t)n;
    uint32_t flags = 0;
    memcpy(hdr + 0, &cmd, 4);
    memcpy(hdr + 4, &worker_ns, 4);
    memcpy(hdr + 8, &n32, 4);
    memcpy(hdr + 12, &flags, 4);
    memcpy(hdr + 16, &checksum, 8);
    if (write_exact_fd(conn_fd, hdr, 24) != 0) return -2;
    if (n > 0) {
        if (write_exact_fd(conn_fd, src, n * 4) != 0) return -3;
    }
    return 0;
}

void lab06_fd_close(int32_t fd) {
    if (fd >= 0) close(fd);
}

// ============================================================================
// 4. mmap file loader (GGUF / SafeTensors) + posix_fadvise
// ============================================================================

typedef struct {
    uint8_t* ptr;
    size_t len;
    int fd;
} MmapSlot;

#define MAX_MMAP_SLOTS 16
static MmapSlot g_mmaps[MAX_MMAP_SLOTS];

// advice: 0=NORMAL, 1=SEQUENTIAL, 2=WILLNEED, 3=DONTNEED_THEN_MMAP
int32_t lab06_mmap_open(const uint8_t* path, size_t path_len, int32_t advice) {
    char pbuf[1024];
    if (path_len == 0 || path_len >= sizeof(pbuf)) return -1;
    memcpy(pbuf, path, path_len);
    pbuf[path_len] = '\0';

    int slot = -1;
    for (int i = 0; i < MAX_MMAP_SLOTS; ++i) {
        if (!g_mmaps[i].ptr) { slot = i; break; }
    }
    if (slot < 0) return -2;

    int fd = open(pbuf, O_RDONLY);
    if (fd < 0) return -3;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -4;
    }
    size_t sz = (size_t)st.st_size;
    if (advice == 3) {
        posix_fadvise(fd, 0, (off_t)sz, POSIX_FADV_DONTNEED);
    }
    void* p = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        close(fd);
        return -5;
    }
    if (advice == 1) madvise(p, sz, MADV_SEQUENTIAL);
    else if (advice == 2) madvise(p, sz, MADV_WILLNEED);
    g_mmaps[slot].ptr = (uint8_t*)p;
    g_mmaps[slot].len = sz;
    g_mmaps[slot].fd = fd;
    return slot;
}

uint64_t lab06_mmap_size(int32_t slot) {
    if (slot < 0 || slot >= MAX_MMAP_SLOTS || !g_mmaps[slot].ptr) return 0;
    return (uint64_t)g_mmaps[slot].len;
}

int32_t lab06_mmap_read(int32_t slot, uint64_t offset, uint8_t* dst, size_t dst_len, size_t n) {
    if (slot < 0 || slot >= MAX_MMAP_SLOTS || !g_mmaps[slot].ptr) return -1;
    if (n > dst_len || offset > g_mmaps[slot].len || n > g_mmaps[slot].len - offset) return -2;
    memcpy(dst, g_mmaps[slot].ptr + offset, n);
    return 0;
}

void lab06_mmap_close(int32_t slot) {
    if (slot < 0 || slot >= MAX_MMAP_SLOTS || !g_mmaps[slot].ptr) return;
    munmap(g_mmaps[slot].ptr, g_mmaps[slot].len);
    close(g_mmaps[slot].fd);
    g_mmaps[slot].ptr = NULL;
    g_mmaps[slot].len = 0;
    g_mmaps[slot].fd = -1;
}

// ============================================================================
// 5. Utilities (clock_gettime monotonic ns, stdout flush, RSS/HWM)
// ============================================================================

uint64_t lab06_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void lab06_flush_stdout(void) {
    fflush(stdout);
}

uint64_t lab06_vm_rss_kb(void) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t val = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, "%lu", &val);
            break;
        }
    }
    fclose(f);
    return val;
}

uint64_t lab06_vm_hwm_kb(void) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t val = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            sscanf(line + 6, "%lu", &val);
            break;
        }
    }
    fclose(f);
    return val;
}
