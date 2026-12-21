#ifndef BF_RDMA_BRIDGE_H
#define BF_RDMA_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bf_rdma_conn bf_rdma_conn_t;
typedef struct bf_rdma_mr bf_rdma_mr_t;

/* Default pipelined multi-slot window depth per rail (4 in-flight frames). */
#define BF_RDMA_PIPELINE_DEPTH 4

/* Maximum inline payload size requested on RC QP creation for IBV_SEND_INLINE fast path. */
#define BF_RDMA_DEFAULT_MAX_INLINE_DATA 256u

typedef struct bf_rdma_device_info {
    char name[64];
    uint32_t active_mtu;
    int32_t link_active;
    int32_t gid_index;
    uint8_t gid[16];
} bf_rdma_device_info_t;

typedef struct bf_rdma_dest {
    uint16_t lid;
    uint16_t _pad;
    uint32_t qpn;
    uint32_t psn;
    uint8_t gid[16];
} bf_rdma_dest_t;

/* Returns 1 if /usr/lib/librdma.dylib is available and at least one RDMA port is active, else 0. */
int bf_rdma_available(void);

/* Populates up to `max_devs` entries in `out_devs`. Returns number of devices written (>= 0), or -1 on error. */
int bf_rdma_list_devices(
    bf_rdma_device_info_t* out_devs,
    int max_devs,
    char* err_buf,
    size_t err_cap
);

/* Opens device `dev_name`, allocates PD/CQ/RC-QP, queries port/GID, and transitions QP RESET -> INIT. */
bf_rdma_conn_t* bf_rdma_conn_open(
    const char* dev_name,
    int cq_depth,
    int max_wr,
    char* err_buf,
    size_t err_cap
);

/* Destroys QP, CQ, PD, and closes the device context. Safe to pass NULL. */
void bf_rdma_conn_close(bf_rdma_conn_t* conn);

/* Copies the local QP/LID/PSN/GID addressing descriptor into `out_dest`. Returns 0 on success, -1 on error. */
int bf_rdma_conn_local_dest(
    const bf_rdma_conn_t* conn,
    bf_rdma_dest_t* out_dest
);

/* Returns the driver-granted max_inline_data threshold (bytes) enabled on this QP, or 0 if disabled. */
uint32_t bf_rdma_conn_max_inline_data(const bf_rdma_conn_t* conn);

/* Transitions QP INIT -> RTR -> RTS targeting `remote`. Returns 0 on success, -1 on error. */
int bf_rdma_conn_connect(
    bf_rdma_conn_t* conn,
    const bf_rdma_dest_t* remote,
    char* err_buf,
    size_t err_cap
);

/* Registers host memory `[addr, addr + len)` with the connection's PD. */
bf_rdma_mr_t* bf_rdma_reg_mr(
    bf_rdma_conn_t* conn,
    void* addr,
    size_t len,
    uint32_t* out_lkey,
    uint32_t* out_rkey,
    char* err_buf,
    size_t err_cap
);

/* Deregisters and frees an MR handle. Returns 0 on success, -1 on error. */
int bf_rdma_dereg_mr(
    bf_rdma_mr_t* mr,
    char* err_buf,
    size_t err_cap
);

/* Posts a single-SGE receive work request at `offset` within `mr`. Returns 0 on success, -1 on error. */
int bf_rdma_post_recv(
    bf_rdma_conn_t* conn,
    bf_rdma_mr_t* mr,
    size_t offset,
    uint32_t len,
    uint64_t wr_id,
    char* err_buf,
    size_t err_cap
);

/* Posts a signaled single-SGE IBV_WR_SEND work request at `offset` within `mr`.
 * Automatically sets IBV_SEND_INLINE when `0 < len <= conn->max_inline_data`.
 * Returns 0 on success, -1 on error. */
int bf_rdma_post_send(
    bf_rdma_conn_t* conn,
    bf_rdma_mr_t* mr,
    size_t offset,
    uint32_t len,
    uint64_t wr_id,
    char* err_buf,
    size_t err_cap
);

/* Posts a single-SGE receive WR into pipelined ring slot `slot_idx` (`slot_idx * slot_stride + offset_in_slot`).
 * Returns 0 on success, -1 on error. */
int bf_rdma_post_recv_slot(
    bf_rdma_conn_t* conn,
    bf_rdma_mr_t* mr,
    size_t slot_idx,
    size_t slot_stride,
    size_t offset_in_slot,
    uint32_t len,
    uint64_t wr_id,
    char* err_buf,
    size_t err_cap
);

/* Posts a signaled single-SGE IBV_WR_SEND WR from pipelined ring slot `slot_idx`
 * (`slot_idx * slot_stride + offset_in_slot`), using IBV_SEND_INLINE for small payloads.
 * Returns 0 on success, -1 on error. */
int bf_rdma_post_send_slot(
    bf_rdma_conn_t* conn,
    bf_rdma_mr_t* mr,
    size_t slot_idx,
    size_t slot_stride,
    size_t offset_in_slot,
    uint32_t len,
    uint64_t wr_id,
    char* err_buf,
    size_t err_cap
);

/* Polls up to `max_entries` completions from the CQ. Returns count (>= 0) or -1 on error. */
int bf_rdma_poll_cq(
    bf_rdma_conn_t* conn,
    uint64_t* out_wr_ids,
    int* out_statuses,
    int max_entries,
    char* err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* BF_RDMA_BRIDGE_H */
