/* Stable C boundary for liburing's opaque userspace structures. */
#define _GNU_SOURCE
#include <errno.h>
#include <liburing.h>
#include <limits.h>
#include <linux/mman.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

#define MIRAI_FIXED_BYTES (2U * 1024U * 1024U)
#define MIRAI_MAX_QUEUE_DEPTH 256U
#define MIRAI_PAGE_BYTES 4096U
#define MIRAI_HUGEPAGE_BYTES (2U * 1024U * 1024U)

#define MIRAI_URING_OPT_IOPOLL        (1U << 0)
#define MIRAI_URING_OPT_SINGLE_ISSUER (1U << 1)
#define MIRAI_URING_OPT_COOP_TASKRUN  (1U << 2)
#define MIRAI_URING_OPT_ALL_MASK \
    (MIRAI_URING_OPT_IOPOLL | MIRAI_URING_OPT_SINGLE_ISSUER | MIRAI_URING_OPT_COOP_TASKRUN)

#ifndef IOPRIO_CLASS_SHIFT
#define IOPRIO_CLASS_SHIFT 13
#endif
#ifndef IOPRIO_PRIO_MASK
#define IOPRIO_PRIO_MASK ((1U << IOPRIO_CLASS_SHIFT) - 1U)
#endif
#ifndef IOPRIO_PRIO_VALUE
#define IOPRIO_PRIO_VALUE(class, data) \
    ((((class) & 0x07U) << IOPRIO_CLASS_SHIFT) | ((data) & IOPRIO_PRIO_MASK))
#endif

struct mirai_ring {
    struct io_uring ring;
    int ready;
    void *fixed_buffer;
    size_t fixed_buffer_bytes;
    void *batch_slots;
    size_t batch_slot_bytes;
    size_t batch_map_bytes;
    uint32_t fixed_slots;
    uint32_t queue_depth;
    int external_slots;
    int buffers_registered;
    uint32_t registered_fd_count;
    uint32_t active_opt_flags;
    int deferred_enable;
    uint64_t inflight_ops;
    uint64_t readv_seq;
};

struct mirai_uring_read_op {
    int fd;
    uint32_t length;
    uint64_t offset;
    void *buffer;
    int32_t result;
    uint16_t ioprio;
    uint16_t slot_index;
};

struct mirai_uring_cqe_item {
    uint64_t user_data;
    int32_t result;
    uint32_t flags;
};

static uint16_t packed_ioprio(uint16_t packed)
{
    unsigned int priority_class = ((unsigned int)packed >> IOPRIO_CLASS_SHIFT) & 0x07U;
    unsigned int priority_data = (unsigned int)packed & IOPRIO_PRIO_MASK;
    return (uint16_t)IOPRIO_PRIO_VALUE(priority_class, priority_data);
}

static size_t align_up(size_t value, size_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

static uint32_t resolve_kernel_opt_flags(uint32_t opt_flags, int sqpoll, int enable_later)
{
    uint32_t supported = 0;
#ifdef IORING_SETUP_IOPOLL
    if (opt_flags & MIRAI_URING_OPT_IOPOLL)
        supported |= MIRAI_URING_OPT_IOPOLL;
#endif
#ifdef IORING_SETUP_SINGLE_ISSUER
    if (opt_flags & MIRAI_URING_OPT_SINGLE_ISSUER) {
#ifdef IORING_SETUP_R_DISABLED
        supported |= MIRAI_URING_OPT_SINGLE_ISSUER;
#else
        if (!enable_later)
            supported |= MIRAI_URING_OPT_SINGLE_ISSUER;
#endif
    }
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
    if ((opt_flags & MIRAI_URING_OPT_COOP_TASKRUN) && !sqpoll)
        supported |= MIRAI_URING_OPT_COOP_TASKRUN;
#endif
    (void)sqpoll;
    (void)enable_later;
    return supported;
}

static void apply_opt_flags(
    struct io_uring_params *params, int sqpoll, uint32_t mask, int enable_later)
{
    *params = (struct io_uring_params){0};
    if (sqpoll) {
        params->flags |= IORING_SETUP_SQPOLL;
        params->sq_thread_idle = 1000;
    }
#ifdef IORING_SETUP_IOPOLL
    if (mask & MIRAI_URING_OPT_IOPOLL)
        params->flags |= IORING_SETUP_IOPOLL;
#endif
#ifdef IORING_SETUP_SINGLE_ISSUER
    if (mask & MIRAI_URING_OPT_SINGLE_ISSUER) {
        params->flags |= IORING_SETUP_SINGLE_ISSUER;
#ifdef IORING_SETUP_R_DISABLED
        if (enable_later)
            params->flags |= IORING_SETUP_R_DISABLED;
#endif
    }
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
    if (mask & MIRAI_URING_OPT_COOP_TASKRUN)
        params->flags |= IORING_SETUP_COOP_TASKRUN;
#endif
    (void)enable_later;
}

static int is_flag_fallback_error(int rc)
{
    return rc == -EINVAL || rc == -EOPNOTSUPP || rc == -EPERM || rc == -ENOSYS;
}

static int init_ring_with_fallback(
    uint32_t depth, struct mirai_ring *state, int sqpoll, uint32_t opt_flags,
    int enable_later, struct io_uring_params *out_params)
{
    uint32_t requested = resolve_kernel_opt_flags(opt_flags & MIRAI_URING_OPT_ALL_MASK, sqpoll, enable_later);
    uint32_t candidates[4] = {
        requested,
        requested & ~MIRAI_URING_OPT_IOPOLL,
        requested & ~(MIRAI_URING_OPT_IOPOLL | MIRAI_URING_OPT_COOP_TASKRUN),
        0U,
    };
    int rc = -EINVAL;
    for (int idx = 0; idx < 4; ++idx) {
        uint32_t mask = candidates[idx];
        int duplicate = 0;
        for (int prev = 0; prev < idx; ++prev) {
            if (candidates[prev] == mask) {
                duplicate = 1;
                break;
            }
        }
        if (duplicate)
            continue;
        struct io_uring_params params;
        apply_opt_flags(&params, sqpoll, mask, enable_later);
        rc = io_uring_queue_init_params(depth, &state->ring, &params);
        if (rc == 0) {
            state->active_opt_flags = mask;
            state->deferred_enable = (enable_later && (mask & MIRAI_URING_OPT_SINGLE_ISSUER)) ? 1 : 0;
            if (out_params != NULL)
                *out_params = params;
            return 0;
        }
        if (mask == 0U || !is_flag_fallback_error(rc))
            return rc;
    }
    return rc;
}

static int open_ring(void **result, int fixed, int sqpoll, int hugepages)
{
    struct mirai_ring *state = calloc(1, sizeof(*state));
    if (state == NULL)
        return -ENOMEM;
    struct io_uring_params params = {0};
    if (sqpoll) {
        params.flags = IORING_SETUP_SQPOLL;
        params.sq_thread_idle = 1000;
    }
    int rc = io_uring_queue_init_params(2, &state->ring, &params);
    if (rc < 0) {
        free(state);
        return rc;
    }
    state->ready = 1;
    state->queue_depth = 2;
    if (sqpoll && !(params.features & IORING_FEAT_SQPOLL_NONFIXED)) {
        io_uring_queue_exit(&state->ring);
        free(state);
        return -EOPNOTSUPP;
    }
    if (fixed) {
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
        if (hugepages)
            flags |= MAP_HUGETLB | MAP_HUGE_2MB;
        void *buffer = mmap(NULL, MIRAI_FIXED_BYTES, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (buffer == MAP_FAILED) {
            rc = -errno;
        } else {
            struct iovec iov = {.iov_base = buffer, .iov_len = MIRAI_FIXED_BYTES};
            rc = io_uring_register_buffers(&state->ring, &iov, 1);
            if (rc < 0)
                munmap(buffer, MIRAI_FIXED_BYTES);
            else {
                state->fixed_buffer = buffer;
                state->fixed_buffer_bytes = MIRAI_FIXED_BYTES;
                state->buffers_registered = 1;
            }
        }
        if (rc < 0) {
            io_uring_queue_exit(&state->ring);
            free(state);
            return rc;
        }
    }
    *result = state;
    return 0;
}

int mirai_uring_open(void **result)
{
    return open_ring(result, 0, 0, 0);
}

int mirai_uring_open_fixed(void **result, int sqpoll, int hugepages)
{
    return open_ring(result, 1, sqpoll, hugepages);
}

/* The split submit/finish wave shape and I/O-priority separation are derived
   from MiniMax-AI/MFlashKV; this bridge keeps the storage-specific transport
   behind liburing rather than taking ownership of an NVMe device. */
int mirai_uring_open_batched_ex(
    void **result,
    uint32_t queue_depth,
    int sqpoll,
    int hugepages,
    uint32_t fixed_slots,
    uint32_t slot_bytes,
    uint32_t opt_flags)
{
    if (result == NULL)
        return -EINVAL;
    if (opt_flags & ~MIRAI_URING_OPT_ALL_MASK)
        return -EINVAL;
    uint32_t depth = queue_depth;
    if (depth < 2)
        depth = 2;
    if (depth > MIRAI_MAX_QUEUE_DEPTH)
        depth = MIRAI_MAX_QUEUE_DEPTH;
    if (fixed_slots > MIRAI_MAX_QUEUE_DEPTH || (fixed_slots && slot_bytes == 0))
        return -EINVAL;

    struct mirai_ring *state = calloc(1, sizeof(*state));
    if (state == NULL)
        return -ENOMEM;
    struct io_uring_params params = {0};
    /* Batched rings can be submitted from worker/prefetch threads and shared
     * readers; never bind SINGLE_ISSUER to the creator thread here. */
    uint32_t batched_opt_flags = opt_flags & ~MIRAI_URING_OPT_SINGLE_ISSUER;
    int rc = init_ring_with_fallback(depth, state, sqpoll, batched_opt_flags, 0, &params);
    if (rc < 0) {
        free(state);
        return rc;
    }
    state->ready = 1;
    state->queue_depth = depth;
    if (sqpoll && !(params.features & IORING_FEAT_SQPOLL_NONFIXED)) {
        io_uring_queue_exit(&state->ring);
        free(state);
        return -EOPNOTSUPP;
    }
    if (fixed_slots) {
        size_t alignment = hugepages ? MIRAI_HUGEPAGE_BYTES : MIRAI_PAGE_BYTES;
        size_t stride = align_up((size_t)slot_bytes, alignment);
        size_t bytes = align_up(stride * fixed_slots, alignment);
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
        if (hugepages)
            flags |= MAP_HUGETLB | MAP_HUGE_2MB;
        void *slots = mmap(NULL, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (slots == MAP_FAILED) {
            rc = -errno;
        } else {
            struct iovec *iov = calloc(fixed_slots, sizeof(*iov));
            if (iov == NULL) {
                rc = -ENOMEM;
            } else {
                for (uint32_t index = 0; index < fixed_slots; index++) {
                    iov[index].iov_base = (char *)slots + (size_t)index * stride;
                    iov[index].iov_len = stride;
                }
                rc = io_uring_register_buffers(&state->ring, iov, fixed_slots);
                free(iov);
            }
            if (rc < 0)
                munmap(slots, bytes);
            else {
                state->batch_slots = slots;
                state->batch_slot_bytes = stride;
                state->batch_map_bytes = bytes;
                state->fixed_slots = fixed_slots;
                state->buffers_registered = 1;
            }
        }
        if (rc < 0) {
            io_uring_queue_exit(&state->ring);
            free(state);
            return rc;
        }
    }
    *result = state;
    return 0;
}

int mirai_uring_open_batched(
    void **result,
    uint32_t queue_depth,
    int sqpoll,
    int hugepages,
    uint32_t fixed_slots,
    uint32_t slot_bytes)
{
    return mirai_uring_open_batched_ex(
        result, queue_depth, sqpoll, hugepages, fixed_slots, slot_bytes, 0U
    );
}

void *mirai_uring_fixed_buffer(void *handle)
{
    return ((struct mirai_ring *)handle)->fixed_buffer;
}

void *mirai_uring_fixed_slot(void *handle, uint32_t slot_index)
{
    struct mirai_ring *state = handle;
    if (state->batch_slots == NULL || slot_index >= state->fixed_slots)
        return NULL;
    return (char *)state->batch_slots + (size_t)slot_index * state->batch_slot_bytes;
}

uint32_t mirai_uring_queue_depth(void *handle)
{
    return ((struct mirai_ring *)handle)->queue_depth;
}

static int submit_and_wait(struct mirai_ring *state)
{
    int rc = io_uring_submit(&state->ring);
    if (rc == 1) {
        struct io_uring_cqe *completion;
        do {
            rc = io_uring_wait_cqe(&state->ring, &completion);
        } while (rc == -EINTR);
        if (rc == 0) {
            rc = completion->res;
            io_uring_cqe_seen(&state->ring, completion);
            return rc;
        }
    }
    io_uring_queue_exit(&state->ring);
    state->ready = 0;
    return rc < 0 ? rc : -EIO;
}

int mirai_uring_read(void *handle, int fd, void *buffer, unsigned length,
                    uint64_t offset)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    struct io_uring_sqe *sqe = io_uring_get_sqe(&state->ring);
    if (sqe == NULL)
        return -EBUSY;
    io_uring_prep_read(sqe, fd, buffer, length, offset);
    return submit_and_wait(state);
}

int mirai_uring_read_fixed(void *handle, int fd, unsigned length, uint64_t offset)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    if (state->fixed_buffer == NULL || length > MIRAI_FIXED_BYTES)
        return -EINVAL;
    struct io_uring_sqe *sqe = io_uring_get_sqe(&state->ring);
    if (sqe == NULL)
        return -EBUSY;
    io_uring_prep_read_fixed(sqe, fd, state->fixed_buffer, length, offset, 0);
    return submit_and_wait(state);
}

/* A flushed SQE may still be visible to SQPOLL after a zero return.
   Retry the published tail only, never prepare the same operation twice. */
static int flush_prepared(struct mirai_ring *state, uint32_t count)
{
    const struct timespec pause = {.tv_nsec = 1000000L};
    uint32_t submitted = 0;
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        int rc = io_uring_submit(&state->ring);
        if (rc < 0 && rc != -EINTR && rc != -EAGAIN)
            return rc;
        if (rc > 0)
            submitted += (uint32_t)rc;
        if (submitted >= count ||
            ((state->ring.flags & IORING_SETUP_SQPOLL) && io_uring_sq_ready(&state->ring) == 0))
            return (int)count;
        if (rc <= 0)
            nanosleep(&pause, NULL);
    }
    return -ETIMEDOUT;
}

int mirai_uring_submit_batch(
    void *handle,
    const struct mirai_uring_read_op *ops,
    uint32_t count,
    int use_fixed)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    if (count == 0)
        return 0;
    if (ops == NULL || count > state->queue_depth)
        return -EINVAL;
    if (use_fixed && state->batch_slots == NULL)
        return -EINVAL;
    if (io_uring_sq_space_left(&state->ring) < count)
        return -EBUSY;
    /* Validate all ops before claiming any SQEs so invalid inputs never leave
       partial entries stranded in the submission queue. */
    for (uint32_t index = 0; index < count; index++) {
        const struct mirai_uring_read_op *op = ops + index;
        if (op->fd < 0 || op->length == 0 || op->buffer == NULL)
            return -EINVAL;
        if (use_fixed) {
            if (op->slot_index >= state->fixed_slots)
                return -EINVAL;
            uintptr_t base = (uintptr_t)mirai_uring_fixed_slot(handle, op->slot_index);
            uintptr_t address = (uintptr_t)op->buffer;
            if (address < base || address - base > state->batch_slot_bytes
                    || (size_t)op->length > state->batch_slot_bytes - (address - base))
                return -EINVAL;
        }
    }
    for (uint32_t index = 0; index < count; index++) {
        const struct mirai_uring_read_op *op = ops + index;
        struct io_uring_sqe *sqe = io_uring_get_sqe(&state->ring);
        if (sqe == NULL)
            return -EBUSY;
        if (use_fixed)
            io_uring_prep_read_fixed(sqe, op->fd, op->buffer, op->length, op->offset, op->slot_index);
        else
            io_uring_prep_read(sqe, op->fd, op->buffer, op->length, op->offset);
        sqe->user_data = index;
        if (op->ioprio != 0)
            sqe->ioprio = packed_ioprio(op->ioprio);
    }
    int rc = flush_prepared(state, count);
    if (rc < 0) {
        io_uring_queue_exit(&state->ring);
        state->ready = 0;
    } else {
        state->inflight_ops += count;
    }
    return rc;
}

int mirai_uring_finish_batch(void *handle, struct mirai_uring_read_op *ops, uint32_t count)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    if (count == 0)
        return 0;
    if (ops == NULL)
        return -EINVAL;
    for (uint32_t completed = 0; completed < count; completed++) {
        struct io_uring_cqe *completion;
        int rc;
        do {
            rc = io_uring_wait_cqe(&state->ring, &completion);
        } while (rc == -EINTR);
        if (rc < 0)
            return rc;
        uint64_t index = completion->user_data;
        if (index >= count) {
            int result = completion->res;
            io_uring_cqe_seen(&state->ring, completion);
            if (state->inflight_ops > 0)
                state->inflight_ops--;
            return result < 0 ? result : -EIO;
        }
        ops[index].result = completion->res;
        io_uring_cqe_seen(&state->ring, completion);
        if (state->inflight_ops > 0)
            state->inflight_ops--;
    }
    return (int)count;
}

int mirai_uring_read_batch(void *handle, struct mirai_uring_read_op *ops, uint32_t count, int use_fixed)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    if (count == 0)
        return 0;
    if (ops == NULL)
        return -EINVAL;
    for (uint32_t start = 0; start < count; start += state->queue_depth) {
        uint32_t wave = count - start;
        if (wave > state->queue_depth)
            wave = state->queue_depth;
        int submitted = mirai_uring_submit_batch(handle, ops + start, wave, use_fixed);
        if (submitted < 0)
            return submitted;
        if (submitted != (int)wave) {
            if (submitted > 0)
                mirai_uring_finish_batch(handle, ops + start, (uint32_t)submitted);
            io_uring_queue_exit(&state->ring);
            state->ready = 0;
            return -EIO;
        }
        int finished = mirai_uring_finish_batch(handle, ops + start, wave);
        if (finished < 0) {
            io_uring_queue_exit(&state->ring);
            state->ready = 0;
            return finished;
        }
    }
    return 0;
}

int mirai_uring_open_rolling_ex(
    void **result,
    uint32_t queue_depth,
    int sqpoll,
    void *external_base,
    uint32_t slot_count,
    size_t slot_stride,
    uint32_t opt_flags)
{
    if (result == NULL)
        return -EINVAL;
    if (opt_flags & ~MIRAI_URING_OPT_ALL_MASK)
        return -EINVAL;
    uint32_t depth = queue_depth;
    if (depth < 2)
        depth = 2;
    if (depth > MIRAI_MAX_QUEUE_DEPTH)
        depth = MIRAI_MAX_QUEUE_DEPTH;
    if (slot_count > MIRAI_MAX_QUEUE_DEPTH)
        return -EINVAL;
    if (slot_count > 0 && (external_base == NULL || slot_stride == 0))
        return -EINVAL;
    if (slot_count > 0 && slot_stride > SIZE_MAX / (size_t)slot_count)
        return -EINVAL;

    struct mirai_ring *state = calloc(1, sizeof(*state));
    if (state == NULL)
        return -ENOMEM;
    struct io_uring_params params = {0};
    int rc = init_ring_with_fallback(depth, state, sqpoll, opt_flags, 1, &params);
    if (rc < 0) {
        free(state);
        return rc;
    }
    state->ready = 1;
    state->queue_depth = depth;
    if (sqpoll && !(params.features & IORING_FEAT_SQPOLL_NONFIXED)) {
        io_uring_queue_exit(&state->ring);
        free(state);
        return -EOPNOTSUPP;
    }
    if (slot_count > 0) {
        struct iovec *iov = calloc(slot_count, sizeof(*iov));
        if (iov == NULL) {
            io_uring_queue_exit(&state->ring);
            free(state);
            return -ENOMEM;
        }
        for (uint32_t index = 0; index < slot_count; index++) {
            iov[index].iov_base = (char *)external_base + (size_t)index * slot_stride;
            iov[index].iov_len = slot_stride;
        }
        rc = io_uring_register_buffers(&state->ring, iov, slot_count);
        free(iov);
        if (rc < 0) {
            io_uring_queue_exit(&state->ring);
            free(state);
            return rc;
        }
        state->batch_slots = external_base;
        state->batch_slot_bytes = slot_stride;
        state->batch_map_bytes = slot_stride * (size_t)slot_count;
        state->fixed_slots = slot_count;
        state->external_slots = 1;
        state->buffers_registered = 1;
    }
    *result = state;
    return 0;
}

int mirai_uring_open_rolling(
    void **result,
    uint32_t queue_depth,
    int sqpoll,
    void *external_base,
    uint32_t slot_count,
    size_t slot_stride)
{
    return mirai_uring_open_rolling_ex(
        result, queue_depth, sqpoll, external_base, slot_count, slot_stride, 0U
    );
}

int mirai_uring_enable_rings(void *handle)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    if (!state->deferred_enable)
        return 0;
    int rc = io_uring_enable_rings(&state->ring);
    if (rc == 0)
        state->deferred_enable = 0;
    return rc;
}

uint32_t mirai_uring_active_opt_flags(void *handle)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return 0U;
    return state->active_opt_flags;
}

int mirai_uring_register_files(void *handle, const int *fds, uint32_t count)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    if (count > 0 && fds == NULL)
        return -EINVAL;
    if (state->registered_fd_count > 0) {
        int urc = io_uring_unregister_files(&state->ring);
        if (urc < 0)
            return urc;
        state->registered_fd_count = 0;
    }
    if (count == 0)
        return 0;
    int rc = io_uring_register_files(&state->ring, fds, count);
    if (rc == 0)
        state->registered_fd_count = count;
    return rc;
}

struct mirai_uring_rolling_op {
    struct mirai_uring_read_op read;
    uint64_t user_data;
    int32_t fixed_file;
    int32_t fixed_buf;
};

static int validate_rolling_op(struct mirai_ring *state, const struct mirai_uring_rolling_op *op)
{
    int fd_or_index = op->read.fd;
    void *buffer = op->read.buffer;
    uint32_t length = op->read.length;
    uint16_t slot_index = op->read.slot_index;
    if (fd_or_index < 0 || buffer == NULL || length == 0)
        return -EINVAL;
    if (op->fixed_file && (uint32_t)fd_or_index >= state->registered_fd_count)
        return -EINVAL;
    if (op->fixed_buf) {
        if (state->batch_slots == NULL || slot_index >= state->fixed_slots)
            return -EINVAL;
        uintptr_t base = (uintptr_t)mirai_uring_fixed_slot(state, slot_index);
        uintptr_t address = (uintptr_t)buffer;
        if (address < base || address - base > state->batch_slot_bytes
                || (size_t)length > state->batch_slot_bytes - (address - base))
            return -EINVAL;
    }
    return 0;
}

int mirai_uring_submit_rolling(void *handle, const struct mirai_uring_rolling_op *ops,
                               uint32_t count)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    if (!ops || !count || count > state->queue_depth)
        return -EINVAL;
    if (io_uring_sq_space_left(&state->ring) < count)
        return -EBUSY;
    for (uint32_t i = 0; i < count; ++i) {
        int rc = validate_rolling_op(state, &ops[i]);
        if (rc < 0)
            return rc;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const struct mirai_uring_read_op *op = &ops[i].read;
        struct io_uring_sqe *sqe = io_uring_get_sqe(&state->ring);
        if (!sqe)
            return -EBUSY;
        if (ops[i].fixed_buf)
            io_uring_prep_read_fixed(sqe, op->fd, op->buffer, op->length, op->offset, op->slot_index);
        else
            io_uring_prep_read(sqe, op->fd, op->buffer, op->length, op->offset);
        if (ops[i].fixed_file)
            sqe->flags |= IOSQE_FIXED_FILE;
        sqe->user_data = ops[i].user_data;
        if (op->ioprio)
            sqe->ioprio = packed_ioprio(op->ioprio);
    }
    int rc = flush_prepared(state, count);
    if (rc >= 0)
        state->inflight_ops += count;
    return rc;
}

int mirai_uring_submit_one(
    void *handle, int fd_or_index, int use_fixed_file, void *buffer,
    uint32_t length, uint64_t offset, uint16_t slot_index, int use_fixed_buf,
    uint16_t ioprio, uint64_t user_data)
{
    struct mirai_uring_rolling_op op = {
        .read = {fd_or_index, length, offset, buffer, 0, ioprio, slot_index},
        .user_data = user_data, .fixed_file = use_fixed_file, .fixed_buf = use_fixed_buf,
    };
    return mirai_uring_submit_rolling(handle, &op, 1);
}

int mirai_uring_quiesce(void *handle)
{
    struct mirai_ring *state = handle;
    if (!state || !state->ready || !state->buffers_registered)
        return -EIO;
    /* Unregistration waits for every reference to the external slab. */
    int rc = io_uring_unregister_buffers(&state->ring);
    if (rc == 0)
        state->buffers_registered = 0;
    return rc;
}

int mirai_uring_reap_cqes(
    void *handle,
    struct mirai_uring_cqe_item *out,
    uint32_t max_count,
    int wait_min)
{
    struct mirai_ring *state = handle;
    if (state == NULL || !state->ready)
        return -EIO;
    if (max_count == 0)
        return 0;
    if (out == NULL)
        return -EINVAL;
    uint32_t reaped = 0;
    if (wait_min > 0) {
        struct io_uring_cqe *cqe = NULL;
        struct __kernel_timespec ts = {
            .tv_sec = 0,
            .tv_nsec = 50L * 1000L * 1000L,
        };
        int rc = io_uring_wait_cqe_timeout(&state->ring, &cqe, &ts);
        if (rc == -ETIME || rc == -EINTR)
            return 0;
        if (rc < 0)
            return rc;
        out[reaped].user_data = cqe->user_data;
        out[reaped].result = cqe->res;
        out[reaped].flags = cqe->flags;
        io_uring_cqe_seen(&state->ring, cqe);
        if (state->inflight_ops > 0)
            state->inflight_ops--;
        reaped++;
    }
    while (reaped < max_count) {
        struct io_uring_cqe *cqe = NULL;
        int rc = io_uring_peek_cqe(&state->ring, &cqe);
        if (rc == -EAGAIN)
            break;
        if (rc < 0)
            return rc;
        if (cqe == NULL)
            break;
        out[reaped].user_data = cqe->user_data;
        out[reaped].result = cqe->res;
        out[reaped].flags = cqe->flags;
        io_uring_cqe_seen(&state->ring, cqe);
        if (state->inflight_ops > 0)
            state->inflight_ops--;
        reaped++;
    }
    return (int)reaped;
}

/* Only the ring worker publishes tags or drains completions. A zero tag
 * denotes a vacant slot. Preserve CQ order, including failed reads, and
 * consume a tag once so duplicate CQEs cannot settle a reused ticket. */
struct mirai_uring_ready {
    uint32_t slot;
    int32_t result;
};

int mirai_uring_route_batch(
    const struct mirai_uring_cqe_item *items, uint32_t count,
    uint64_t *tags, uint32_t slots, struct mirai_uring_ready *ready)
{
    if (!items || !tags || !ready || !slots || slots > MIRAI_MAX_QUEUE_DEPTH || count > slots)
        return -EINVAL;
    uint32_t accepted = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t tag = items[i].user_data;
        uint32_t slot = (uint16_t)tag;
        if (!(tag >> 16) || slot >= slots || tags[slot] != tag)
            continue;
        tags[slot] = 0;
        ready[accepted++] = (struct mirai_uring_ready){slot, items[i].result};
    }
    return (int)accepted;
}

int mirai_uring_dispatch(
    void *handle, uint64_t *tags, uint32_t slots, struct mirai_uring_ready *ready,
    uint32_t *stale, int wait_min)
{
    struct mirai_uring_cqe_item items[MIRAI_MAX_QUEUE_DEPTH];
    if (!tags || !ready || !stale || !slots || slots > MIRAI_MAX_QUEUE_DEPTH)
        return -EINVAL;
    *stale = 0;
    int count = mirai_uring_reap_cqes(handle, items, slots, wait_min);
    if (count <= 0)
        return count;
    int accepted = mirai_uring_route_batch(items, (uint32_t)count, tags, slots, ready);
    if (accepted >= 0)
        *stale = (uint32_t)(count - accepted);
    return accepted;
}

int mirai_uring_readv_contiguous(
    void *handle, int fd, const struct iovec *iov, int iovcnt, uint64_t offset)
{
    if (fd < 0 || !iov || iovcnt <= 0)
        return -EINVAL;
    size_t expected = 0;
    for (int i = 0; i < iovcnt; ++i) {
        if (!iov[i].iov_base && iov[i].iov_len > 0)
            return -EINVAL;
        if (iov[i].iov_len > SIZE_MAX - expected)
            return -EOVERFLOW;
        expected += iov[i].iov_len;
    }
    if (expected > (size_t)INT_MAX)
        return -EOVERFLOW;
    if (expected == 0)
        return 0;

    /* Issue IORING_OP_READV only when the ring is quiescent so CQEs cannot collide with batch ops. */
    struct mirai_ring *state = handle;
    if (state != NULL && state->ready && state->inflight_ops == 0
            && io_uring_cq_ready(&state->ring) == 0 && io_uring_sq_ready(&state->ring) == 0
            && io_uring_sq_space_left(&state->ring) > 0) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&state->ring);
        if (sqe != NULL) {
            const uint64_t readv_tag = UINT64_C(0x5245414456000000) | ((++state->readv_seq) & 0xFFFFFFU);
            io_uring_prep_readv(sqe, fd, iov, (unsigned)iovcnt, offset);
            sqe->user_data = readv_tag;
            int sub = flush_prepared(state, 1);
            if (sub < 0) {
                /* Tear down ring synchronously so no stranded SQE can touch caller buffers after return. */
                if (state->registered_fd_count > 0) {
                    io_uring_unregister_files(&state->ring);
                    state->registered_fd_count = 0;
                }
                if (state->buffers_registered) {
                    io_uring_unregister_buffers(&state->ring);
                    state->buffers_registered = 0;
                }
                io_uring_queue_exit(&state->ring);
                state->ready = 0;
                state->inflight_ops = 0;
                return sub;
            }
            for (;;) {
                struct io_uring_cqe *cqe = NULL;
                int ret = io_uring_wait_cqe(&state->ring, &cqe);
                if (ret == -EINTR)
                    continue;
                if (ret < 0 || cqe == NULL || cqe->user_data != readv_tag) {
                    int err = (ret < 0) ? ret : ((cqe == NULL) ? -EIO : -EPROTO);
                    /* Attempt async cancel + drain for readv_tag; if anything fails, teardown ring
                       synchronously (close(ring_fd) waits for all kernel buffer refs to complete). */
                    int drained = 0;
                    struct io_uring_sqe *cancel_sqe = io_uring_get_sqe(&state->ring);
                    if (cancel_sqe != NULL) {
                        const uint64_t cancel_tag = readv_tag ^ UINT64_C(0x00FF000000000000);
                        io_uring_prep_cancel(cancel_sqe, (void *)(uintptr_t)readv_tag, 0);
                        cancel_sqe->user_data = cancel_tag;
                        if (flush_prepared(state, 1) >= 0) {
                            for (int drain_iter = 0; drain_iter < 64; ++drain_iter) {
                                struct io_uring_cqe *dcqe = NULL;
                                int dret = io_uring_wait_cqe(&state->ring, &dcqe);
                                if (dret == -EINTR)
                                    continue;
                                if (dret < 0 || dcqe == NULL)
                                    break;
                                uint64_t dtag = dcqe->user_data;
                                if (dtag == readv_tag) {
                                    io_uring_cqe_seen(&state->ring, dcqe);
                                    drained = 1;
                                    break;
                                }
                                if (dtag == cancel_tag) {
                                    io_uring_cqe_seen(&state->ring, dcqe);
                                    continue;
                                }
                                /* Foreign CQE remains unconsumed; abort drain and tear down ring safely. */
                                break;
                            }
                        }
                    }
                    if (!drained) {
                        if (state->registered_fd_count > 0) {
                            io_uring_unregister_files(&state->ring);
                            state->registered_fd_count = 0;
                        }
                        if (state->buffers_registered) {
                            io_uring_unregister_buffers(&state->ring);
                            state->buffers_registered = 0;
                        }
                        io_uring_queue_exit(&state->ring);
                        state->ready = 0;
                        state->inflight_ops = 0;
                    }
                    return err;
                }
                int res = cqe->res;
                io_uring_cqe_seen(&state->ring, cqe);
                if (res == (int)expected)
                    return res;
                if (res < 0 && res != -EINTR && res != -EOPNOTSUPP && res != -EINVAL)
                    return res;
                break;
            }
        }
    }

    /* Fallback to bounded preadv loop advancing iovec cursor on partial reads or EINTR. */
    struct iovec stack_iov[64];
    struct iovec *work = (iovcnt <= 64) ? stack_iov : malloc((size_t)iovcnt * sizeof(*work));
    if (!work)
        return -ENOMEM;
    for (int i = 0; i < iovcnt; ++i)
        work[i] = iov[i];

    int cur_idx = 0;
    size_t done = 0;
    int retries = 0;
    int status = 0;
    while (done < expected && retries < 8) {
        ssize_t n = preadv(fd, work + cur_idx, iovcnt - cur_idx, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                retries++;
                continue;
            }
            status = -errno;
            break;
        }
        if (n == 0) {
            status = -EIO;
            break;
        }
        size_t adv = (size_t)n;
        done += adv;
        while (adv > 0 && cur_idx < iovcnt) {
            if (adv >= work[cur_idx].iov_len) {
                adv -= work[cur_idx].iov_len;
                cur_idx++;
            } else {
                work[cur_idx].iov_base = (char *)work[cur_idx].iov_base + adv;
                work[cur_idx].iov_len -= adv;
                adv = 0;
            }
        }
    }
    if (work != stack_iov)
        free(work);
    if (status < 0)
        return status;
    return (done == expected) ? (int)done : -EIO;
}

int mirai_select_victim(
    const uint32_t *ring_order,
    const uint8_t *pinned,
    uint8_t *freq,
    uint32_t slot_count,
    int is_s3_fifo)
{
    if (!ring_order || !pinned || slot_count == 0 || slot_count > (uint32_t)INT_MAX)
        return -EINVAL;
    uint32_t passes = (is_s3_fifo && freq != NULL) ? 4U : 1U;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        for (uint32_t i = 0; i < slot_count; ++i) {
            uint32_t slot = ring_order[i];
            if (slot >= slot_count || pinned[slot])
                continue;
            if (is_s3_fifo && freq != NULL && freq[slot] > 0) {
                uint8_t clamped = freq[slot] > 3U ? 3U : freq[slot];
                freq[slot] = (uint8_t)(clamped - 1U);
                continue;
            }
            return (int)slot;
        }
    }
    return -1;
}

void mirai_uring_close(void *handle)
{
    struct mirai_ring *state = handle;
    if (state == NULL)
        return;
    if (state->ready) {
        if (state->registered_fd_count > 0)
            io_uring_unregister_files(&state->ring);
        if (state->buffers_registered)
            io_uring_unregister_buffers(&state->ring);
        io_uring_queue_exit(&state->ring);
    }
    if (state->fixed_buffer != NULL)
        munmap(state->fixed_buffer, state->fixed_buffer_bytes);
    if (state->batch_slots != NULL && !state->external_slots)
        munmap(state->batch_slots, state->batch_map_bytes);
    free(state);
}
