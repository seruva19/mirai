/* cuFile ABI: https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-specification.html */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <stdint.h>

struct mirai_gds_batch_op {
    int32_t file_slot, flags;
    uint64_t devptr_base, file_offset, devptr_offset, size;
};

struct mirai_gds_batch_event {
    int32_t op_index, status;
    int64_t ret;
};

_Static_assert(sizeof(struct mirai_gds_batch_op) == 40, "GDS operation ABI");
_Static_assert(sizeof(struct mirai_gds_batch_event) == 16, "GDS event ABI");

#ifdef __linux__
#include <dlfcn.h>
#include <stdlib.h>
#include <sys/types.h>
#include <time.h>

enum { MAX_OPS = 128, MAX_FILES = 1024, ALIGNMENT = 4096 };
enum { CU_BATCH = 1, CU_FD = 1, CU_READ = 0, CU_ALLOW_COMPAT = 1, CU_FORCE_COMPAT = 2 };
enum { CU_PLATFORM_NOT_SUPPORTED = 5007, CU_DEVICE_NOT_SUPPORTED = 5009,
       CU_DRIVER_ALREADY_OPEN = 5026 };

struct cu_error { int err, cuda_err; };
struct cu_descr {
    int type;
    union { int fd; void *handle; } handle;
    const void *fs_ops;
};
struct cu_properties {
    struct {
        unsigned major, minor;
        size_t poll_threshold, max_direct_io;
        unsigned status, control;
    } nvfs;
    unsigned features, device_cache, buffer_cache, pinned_memory;
    unsigned max_batch_io_size, max_batch_io_timeout_msecs;
};
struct cu_params {
    int mode;
    union {
        struct { void *base; off_t file_offset, dev_offset; size_t size; } batch;
    } u;
    void *file;
    int opcode;
    void *cookie;
};
struct cu_event { void *cookie; int status; size_t ret; };

struct batch {
    void *library, *queue;
    struct cu_error (*driver_close)(void);
    struct cu_error (*register_file)(void **, struct cu_descr *);
    void (*deregister_file)(void *);
    struct cu_error (*setup)(void **, unsigned int);
    struct cu_error (*submit)(void *, unsigned, struct cu_params *, unsigned);
    struct cu_error (*status)(void *, unsigned, unsigned *, struct cu_event *, struct timespec *);
    struct cu_error (*cancel)(void *);
    void (*destroy)(void *);
    void *files[MAX_FILES];
    int file_count, depth, count, pending, driver_open, compat, poisoned;
    uint64_t native_limit;
    unsigned char completed[MAX_OPS];
    struct cu_params params[MAX_OPS];
};

int mirai_gds_batch_close(void *handle)
{
    struct batch *b = handle;
    if (!b)
        return 0;
    if (b->pending || b->poisoned)
        return -EBUSY;
    if (b->queue)
        b->destroy(b->queue);
    for (int i = 0; i < b->file_count; ++i)
        b->deregister_file(b->files[i]);
    /* A failed driver close can leave other cuFile sessions active. */
    if (b->library && (!b->driver_open || !b->driver_close().err))
        dlclose(b->library);
    free(b);
    return 0;
}

int mirai_gds_batch_open(int depth, int allow_compat, void **out, int *out_compat)
{
    if (!out || !out_compat)
        return -EINVAL;
    *out = NULL;
    *out_compat = 0;
    if (depth < 2 || depth > MAX_OPS || (allow_compat != 0 && allow_compat != 1))
        return -EINVAL;
    if (sizeof(void *) != 8 || sizeof(off_t) != 8)
        return -EOPNOTSUPP;
    struct batch *b = calloc(1, sizeof(*b));
    if (!b)
        return -ENOMEM;
    int error = -ENOENT;
    b->library = dlopen("libcufile.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!b->library)
        b->library = dlopen("libcufile.so", RTLD_NOW | RTLD_LOCAL);
    if (!b->library)
        goto fail;
    struct cu_error (*driver_open)(void);
    struct cu_error (*properties)(struct cu_properties *);
    error = -ENOSYS;
#define LOAD(dst, symbol) do { \
    (dst) = dlsym(b->library, symbol); \
    if (!(dst)) goto fail; \
} while (0)
    LOAD(driver_open, "cuFileDriverOpen");
    b->driver_close = dlsym(b->library, "cuFileDriverClose_v2");
    if (!b->driver_close)
        LOAD(b->driver_close, "cuFileDriverClose");
    LOAD(properties, "cuFileDriverGetProperties");
    LOAD(b->register_file, "cuFileHandleRegister");
    LOAD(b->deregister_file, "cuFileHandleDeregister");
    LOAD(b->setup, "cuFileBatchIOSetUp");
    LOAD(b->submit, "cuFileBatchIOSubmit");
    LOAD(b->status, "cuFileBatchIOGetStatus");
    LOAD(b->cancel, "cuFileBatchIOCancel");
    LOAD(b->destroy, "cuFileBatchIODestroy");
#undef LOAD
    int open_status = driver_open().err;
    error = -EIO;
    if (open_status == CU_PLATFORM_NOT_SUPPORTED || open_status == CU_DEVICE_NOT_SUPPORTED) {
        error = -EOPNOTSUPP;
        goto fail;
    }
    if (open_status && open_status != CU_DRIVER_ALREADY_OPEN)
        goto fail;
    b->driver_open = !open_status;
    union {
        struct cu_properties value;
        uint64_t reserved[128];
    } props = {0};
    if (properties(&props.value).err)
        goto fail;
    struct cu_error (*get_bool)(int, _Bool *) = dlsym(b->library, "cuFileGetParameterBool");
    _Bool force_compat = 0;
    if (!get_bool && !allow_compat) {
        error = -ENOSYS;
        goto fail;
    }
    int force_known = get_bool && !get_bool(CU_FORCE_COMPAT, &force_compat).err;
    int native_ready = props.value.nvfs.status != 0;
    int requested_native = !allow_compat;
    int compat_fallback_allowed = !!(props.value.nvfs.control & (1u << CU_ALLOW_COMPAT));
    b->compat = (force_known && force_compat) || (!native_ready && compat_fallback_allowed);
    error = -EOPNOTSUPP;
    if ((requested_native && (!force_known || b->compat || compat_fallback_allowed)) ||
        (!native_ready && !b->compat))
        goto fail;
    /* Larger requests can enter cuFile compatibility mode. */
    b->native_limit = (uint64_t)props.value.buffer_cache * 1024 / ALIGNMENT * ALIGNMENT;
    if (!b->compat && !b->native_limit)
        goto fail;
    b->depth = depth;
    error = -EIO;
    if (b->setup(&b->queue, (unsigned int)depth).err)
        goto fail;
    *out_compat = b->compat;
    *out = b;
    return 0;
fail:
    mirai_gds_batch_close(b);
    return error;
}

int mirai_gds_batch_max_op_bytes(void *handle, uint64_t *out)
{
    struct batch *b = handle;
    if (!b || !out)
        return -EINVAL;
    *out = b->compat ? 0 : b->native_limit;
    return 0;
}

int mirai_gds_batch_register_fd(void *handle, int fd, int *out_file_slot)
{
    struct batch *b = handle;
    if (!b || fd < 0 || !out_file_slot)
        return -EINVAL;
    *out_file_slot = -1;
    if (b->poisoned)
        return -EBUSY;
    if (b->file_count == MAX_FILES)
        return -ENOSPC;
    struct cu_descr descr = {.type = CU_FD, .handle.fd = fd};
    void *file = NULL;
    if (b->register_file(&file, &descr).err)
        return -EIO;
    b->files[b->file_count] = file;
    *out_file_slot = b->file_count++;
    return 0;
}

int mirai_gds_batch_submit(void *handle, const struct mirai_gds_batch_op *ops,
                          int count, int *out_submitted)
{
    struct batch *b = handle;
    if (!out_submitted)
        return -EINVAL;
    *out_submitted = 0;
    if (!b || !ops || count < 1 || count > b->depth)
        return -EINVAL;
    if (b->pending || b->poisoned)
        return -EBUSY;
    for (int i = 0; i < count; ++i) {
        const struct mirai_gds_batch_op *op = &ops[i];
        if (op->file_slot < 0 || op->file_slot >= b->file_count || op->flags ||
            !op->devptr_base || !op->size ||
            op->size > INT64_MAX || op->file_offset > INT64_MAX - op->size ||
            op->devptr_offset > INT64_MAX - op->size ||
            op->devptr_base > UINTPTR_MAX - op->devptr_offset ||
            op->devptr_base + op->devptr_offset > UINTPTR_MAX - op->size)
            return -EINVAL;
        if (!b->compat && (op->devptr_base % ALIGNMENT || op->devptr_offset % ALIGNMENT ||
                           op->file_offset % ALIGNMENT || op->size % ALIGNMENT))
            return -EINVAL;
        if (!b->compat && b->native_limit && op->size > b->native_limit)
            return -EOPNOTSUPP;
        b->params[i] = (struct cu_params){
            .mode = CU_BATCH,
            .u.batch = {(void *)(uintptr_t)op->devptr_base, (off_t)op->file_offset,
                        (off_t)op->devptr_offset, (size_t)op->size},
            .file = b->files[op->file_slot],
            .opcode = CU_READ,
            .cookie = (void *)(uintptr_t)(i + 1),
        };
        b->completed[i] = 0;
    }
    if (!b->queue && b->setup(&b->queue, (unsigned int)b->depth).err) {
        b->queue = NULL;
        return -EIO;
    }
    /* A submit error does not prove that no requests reached the driver. */
    b->count = b->pending = count;
    if (b->submit(b->queue, (unsigned)count, b->params, 0).err)
        return -EIO;
    *out_submitted = count;
    return 0;
}

int mirai_gds_batch_get_status(void *handle, int min_nr, int max_nr,
                              struct mirai_gds_batch_event *events, int *out_nr, int timeout_ms)
{
    struct batch *b = handle;
    if (!out_nr)
        return -EINVAL;
    *out_nr = 0;
    if (!b || !events || min_nr < 0 || min_nr > max_nr ||
        max_nr < 1 || max_nr > b->depth || timeout_ms < 0)
        return -EINVAL;
    if (!b->pending)
        return 0;
    if (min_nr > b->pending)
        return -EINVAL;
    struct cu_event result[MAX_OPS];
    unsigned nr = (unsigned)max_nr;
    struct timespec timeout = {.tv_sec = timeout_ms / 1000,
                               .tv_nsec = (timeout_ms % 1000) * 1000000L};
    if (b->status(b->queue, (unsigned)min_nr, &nr, result, &timeout).err)
        return -EIO;
    if (nr > (unsigned)max_nr)
        return -EIO;
    for (unsigned i = 0; i < nr; ++i) {
        uintptr_t cookie = (uintptr_t)result[i].cookie;
        if (cookie < 1 || cookie > (uintptr_t)b->count || b->completed[cookie - 1])
            return -EIO;
        int status = result[i].status;
        int mapped = 0;
        while (mapped < 6 && (1 << mapped) != status)
            ++mapped;
        if (status != (1 << mapped))
            return -EIO;
        if (mapped >= 2) {
            b->completed[cookie - 1] = 1;
            --b->pending;
        }
        events[i] = (struct mirai_gds_batch_event){
            (int32_t)(cookie - 1), mapped, (int64_t)result[i].ret,
        };
    }
    *out_nr = (int)nr;
    return 0;
}

int mirai_gds_batch_cancel(void *handle)
{
    struct batch *b = handle;
    if (!b)
        return -EINVAL;
    if (b->poisoned)
        return -EBUSY;
    if (!b->queue)
        return 0;
    if (b->pending && b->cancel(b->queue).err) {
        b->poisoned = 1;
        return -EIO;
    }
    int error = 0;
    /* Cancellation can leave in-flight operations running. Drain their events
       before the caller reuses the destination buffers. */
    struct timespec start, now;
    if (b->pending && clock_gettime(CLOCK_MONOTONIC, &start))
        error = -errno;
    while (b->pending && !error) {
        struct mirai_gds_batch_event events[MAX_OPS];
        int nr;
        error = mirai_gds_batch_get_status(b, 1, b->pending, events, &nr, 100);
        if (error || !b->pending)
            break;
        if (clock_gettime(CLOCK_MONOTONIC, &now))
            error = -errno;
        else if (now.tv_sec - start.tv_sec >= 60)
            error = -ETIMEDOUT;
    }
    if (b->pending) {
        b->poisoned = 1;
        return error ? error : -EBUSY;
    }
    b->destroy(b->queue);
    b->queue = NULL;
    b->count = 0;
    return 0;
}

#else

int mirai_gds_batch_open(int depth, int allow_compat, void **out, int *out_compat)
{
    (void)depth; (void)allow_compat;
    if (out) *out = 0;
    if (out_compat) *out_compat = 0;
    return -EOPNOTSUPP;
}
int mirai_gds_batch_register_fd(void *handle, int fd, int *slot)
{
    (void)handle; (void)fd; (void)slot;
    return -EOPNOTSUPP;
}
int mirai_gds_batch_submit(void *handle, const struct mirai_gds_batch_op *ops,
                          int count, int *submitted)
{
    (void)handle; (void)ops; (void)count; (void)submitted;
    return -EOPNOTSUPP;
}
int mirai_gds_batch_get_status(void *handle, int min_nr, int max_nr,
                              struct mirai_gds_batch_event *events, int *nr, int timeout_ms)
{
    (void)handle; (void)min_nr; (void)max_nr; (void)events; (void)nr; (void)timeout_ms;
    return -EOPNOTSUPP;
}
int mirai_gds_batch_cancel(void *handle)
{
    (void)handle;
    return -EOPNOTSUPP;
}
int mirai_gds_batch_close(void *handle)
{
    (void)handle;
    return -EOPNOTSUPP;
}
int mirai_gds_batch_max_op_bytes(void *handle, uint64_t *out)
{
    (void)handle; (void)out;
    return -EOPNOTSUPP;
}

#endif
