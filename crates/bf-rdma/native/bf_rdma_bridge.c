#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif

#include "bf_rdma_bridge.h"

#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Function pointer types for symbols dynamically resolved from /usr/lib/librdma.dylib. */
typedef struct ibv_device** (*bf_ibv_get_device_list_fn)(int* num_devices);
typedef void (*bf_ibv_free_device_list_fn)(struct ibv_device** list);
typedef const char* (*bf_ibv_get_device_name_fn)(struct ibv_device* device);
typedef struct ibv_context* (*bf_ibv_open_device_fn)(struct ibv_device* device);
typedef int (*bf_ibv_close_device_fn)(struct ibv_context* context);
typedef struct ibv_pd* (*bf_ibv_alloc_pd_fn)(struct ibv_context* context);
typedef int (*bf_ibv_dealloc_pd_fn)(struct ibv_pd* pd);
typedef struct ibv_cq* (*bf_ibv_create_cq_fn)(
    struct ibv_context* context,
    int cqe,
    void* cq_context,
    struct ibv_comp_channel* channel,
    int comp_vector
);
typedef int (*bf_ibv_destroy_cq_fn)(struct ibv_cq* cq);
typedef struct ibv_qp* (*bf_ibv_create_qp_fn)(
    struct ibv_pd* pd,
    struct ibv_qp_init_attr* qp_init_attr
);
typedef int (*bf_ibv_destroy_qp_fn)(struct ibv_qp* qp);
typedef int (*bf_ibv_modify_qp_fn)(
    struct ibv_qp* qp,
    struct ibv_qp_attr* attr,
    int attr_mask
);
typedef int (*bf_ibv_query_port_fn)(
    struct ibv_context* context,
    uint8_t port_num,
    struct ibv_port_attr* port_attr
);
typedef int (*bf_ibv_query_gid_fn)(
    struct ibv_context* context,
    uint8_t port_num,
    int index,
    union ibv_gid* gid
);
typedef struct ibv_mr* (*bf_ibv_reg_mr_fn)(
    struct ibv_pd* pd,
    void* addr,
    size_t length,
    int access
);
typedef int (*bf_ibv_dereg_mr_fn)(struct ibv_mr* mr);

typedef struct bf_verbs_table {
    void* dl_handle;
    int loaded;
    char load_err[256];

    bf_ibv_get_device_list_fn fn_get_device_list;
    bf_ibv_free_device_list_fn fn_free_device_list;
    bf_ibv_get_device_name_fn fn_get_device_name;
    bf_ibv_open_device_fn fn_open_device;
    bf_ibv_close_device_fn fn_close_device;
    bf_ibv_alloc_pd_fn fn_alloc_pd;
    bf_ibv_dealloc_pd_fn fn_dealloc_pd;
    bf_ibv_create_cq_fn fn_create_cq;
    bf_ibv_destroy_cq_fn fn_destroy_cq;
    bf_ibv_create_qp_fn fn_create_qp;
    bf_ibv_destroy_qp_fn fn_destroy_qp;
    bf_ibv_modify_qp_fn fn_modify_qp;
    bf_ibv_query_port_fn fn_query_port;
    bf_ibv_query_gid_fn fn_query_gid;
    bf_ibv_reg_mr_fn fn_reg_mr;
    bf_ibv_dereg_mr_fn fn_dereg_mr;
} bf_verbs_table_t;

static pthread_once_t g_verbs_once = PTHREAD_ONCE_INIT;
static bf_verbs_table_t g_verbs;

struct bf_rdma_conn {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    enum ibv_mtu active_mtu;
    uint16_t local_lid;
    uint32_t local_psn;
    uint32_t max_inline_data;
    int sgid_index;
    union ibv_gid local_gid;
};

struct bf_rdma_mr {
    struct ibv_mr* mr;
    void* base_addr;
    size_t len;
};

static void set_err(char* err_buf, size_t err_cap, const char* fmt, ...) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    vsnprintf(err_buf, err_cap, fmt, args);
    va_end(args);
}

static void* resolve_sym(void* handle, const char* name, char* err_buf, size_t err_cap) {
    void* sym = dlsym(handle, name);
    if (!sym) {
        const char* dl_err = dlerror();
        set_err(
            err_buf,
            err_cap,
            "dlsym(%s) failed: %s",
            name,
            dl_err ? dl_err : "unknown error"
        );
    }
    return sym;
}

static void init_verbs_once(void) {
    memset(&g_verbs, 0, sizeof(g_verbs));

    void* handle = dlopen("/usr/lib/librdma.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* dl_err = dlerror();
        set_err(
            g_verbs.load_err,
            sizeof(g_verbs.load_err),
            "dlopen(/usr/lib/librdma.dylib) failed: %s",
            dl_err ? dl_err : "not found"
        );
        return;
    }

    g_verbs.dl_handle = handle;

#define LOAD_SYM(field, type, sym_name)                                                     \
    do {                                                                                    \
        void* _p = resolve_sym(handle, sym_name, g_verbs.load_err, sizeof(g_verbs.load_err)); \
        if (!_p) {                                                                          \
            dlclose(handle);                                                                \
            g_verbs.dl_handle = NULL;                                                       \
            return;                                                                         \
        }                                                                                   \
        g_verbs.field = (type)_p;                                                           \
    } while (0)

    LOAD_SYM(fn_get_device_list, bf_ibv_get_device_list_fn, "ibv_get_device_list");
    LOAD_SYM(fn_free_device_list, bf_ibv_free_device_list_fn, "ibv_free_device_list");
    LOAD_SYM(fn_get_device_name, bf_ibv_get_device_name_fn, "ibv_get_device_name");
    LOAD_SYM(fn_open_device, bf_ibv_open_device_fn, "ibv_open_device");
    LOAD_SYM(fn_close_device, bf_ibv_close_device_fn, "ibv_close_device");
    LOAD_SYM(fn_alloc_pd, bf_ibv_alloc_pd_fn, "ibv_alloc_pd");
    LOAD_SYM(fn_dealloc_pd, bf_ibv_dealloc_pd_fn, "ibv_dealloc_pd");
    LOAD_SYM(fn_create_cq, bf_ibv_create_cq_fn, "ibv_create_cq");
    LOAD_SYM(fn_destroy_cq, bf_ibv_destroy_cq_fn, "ibv_destroy_cq");
    LOAD_SYM(fn_create_qp, bf_ibv_create_qp_fn, "ibv_create_qp");
    LOAD_SYM(fn_destroy_qp, bf_ibv_destroy_qp_fn, "ibv_destroy_qp");
    LOAD_SYM(fn_modify_qp, bf_ibv_modify_qp_fn, "ibv_modify_qp");
    LOAD_SYM(fn_query_gid, bf_ibv_query_gid_fn, "ibv_query_gid");
    LOAD_SYM(fn_reg_mr, bf_ibv_reg_mr_fn, "ibv_reg_mr");
    LOAD_SYM(fn_dereg_mr, bf_ibv_dereg_mr_fn, "ibv_dereg_mr");

#undef LOAD_SYM

    /* Handle both direct `ibv_query_port` and rdma-core compat `___ibv_query_port`. */
    void* qp_sym = dlsym(handle, "ibv_query_port");
    if (!qp_sym) {
        qp_sym = dlsym(handle, "___ibv_query_port");
    }
    if (!qp_sym) {
        set_err(
            g_verbs.load_err,
            sizeof(g_verbs.load_err),
            "dlsym(ibv_query_port / ___ibv_query_port) failed"
        );
        dlclose(handle);
        g_verbs.dl_handle = NULL;
        return;
    }
    g_verbs.fn_query_port = (bf_ibv_query_port_fn)qp_sym;
    g_verbs.loaded = 1;
}

static int ensure_verbs_loaded(char* err_buf, size_t err_cap) {
    pthread_once(&g_verbs_once, init_verbs_once);
    if (!g_verbs.loaded) {
        set_err(err_buf, err_cap, "%s", g_verbs.load_err);
        return -1;
    }
    return 0;
}

static uint32_t mtu_enum_to_bytes(enum ibv_mtu mtu) {
    switch (mtu) {
        case IBV_MTU_256:
            return 256;
        case IBV_MTU_512:
            return 512;
        case IBV_MTU_1024:
            return 1024;
        case IBV_MTU_2048:
            return 2048;
        case IBV_MTU_4096:
            return 4096;
        default:
            return 1024;
    }
}

static enum ibv_mtu clamp_path_mtu(enum ibv_mtu mtu) {
    if (mtu < IBV_MTU_1024) {
        return IBV_MTU_1024;
    }
    if (mtu > IBV_MTU_4096) {
        return IBV_MTU_4096;
    }
    return mtu;
}

static int gid_is_zero(const union ibv_gid* gid) {
    for (int i = 0; i < 16; ++i) {
        if (gid->raw[i] != 0) {
            return 0;
        }
    }
    return 1;
}

/* Apple Thunderbolt 5 RoCEv2 uses GID index 1; fall back to 0, 2, 3 if needed. */
static int query_best_gid(
    struct ibv_context* ctx,
    uint8_t port_num,
    int* out_gid_index,
    union ibv_gid* out_gid
) {
    static const int candidates[] = {1, 0, 2, 3};
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        int idx = candidates[i];
        union ibv_gid gid;
        memset(&gid, 0, sizeof(gid));
        if (g_verbs.fn_query_gid(ctx, port_num, idx, &gid) == 0 && !gid_is_zero(&gid)) {
            *out_gid_index = idx;
            *out_gid = gid;
            return 0;
        }
    }
    return -1;
}

int bf_rdma_available(void) {
    if (ensure_verbs_loaded(NULL, 0) != 0) {
        return 0;
    }
    int num_devices = 0;
    struct ibv_device** list = g_verbs.fn_get_device_list(&num_devices);
    if (!list || num_devices <= 0) {
        if (list) {
            g_verbs.fn_free_device_list(list);
        }
        return 0;
    }

    int any_active = 0;
    for (int i = 0; i < num_devices; ++i) {
        struct ibv_context* ctx = g_verbs.fn_open_device(list[i]);
        if (!ctx) {
            continue;
        }
        struct ibv_port_attr port_attr;
        memset(&port_attr, 0, sizeof(port_attr));
        if (g_verbs.fn_query_port(ctx, 1, &port_attr) == 0 &&
            port_attr.state == IBV_PORT_ACTIVE) {
            any_active = 1;
        }
        g_verbs.fn_close_device(ctx);
        if (any_active) {
            break;
        }
    }

    g_verbs.fn_free_device_list(list);
    return any_active;
}

int bf_rdma_list_devices(
    bf_rdma_device_info_t* out_devs,
    int max_devs,
    char* err_buf,
    size_t err_cap
) {
    if (max_devs < 0 || (max_devs > 0 && !out_devs)) {
        set_err(err_buf, err_cap, "invalid out_devs/max_devs");
        return -1;
    }
    if (ensure_verbs_loaded(err_buf, err_cap) != 0) {
        return 0;
    }

    int num_devices = 0;
    struct ibv_device** list = g_verbs.fn_get_device_list(&num_devices);
    if (!list || num_devices <= 0) {
        if (list) {
            g_verbs.fn_free_device_list(list);
        }
        return 0;
    }

    int written = 0;
    for (int i = 0; i < num_devices && written < max_devs; ++i) {
        bf_rdma_device_info_t info;
        memset(&info, 0, sizeof(info));
        info.gid_index = -1;

        const char* name = g_verbs.fn_get_device_name(list[i]);
        if (name) {
            snprintf(info.name, sizeof(info.name), "%s", name);
        }

        struct ibv_context* ctx = g_verbs.fn_open_device(list[i]);
        if (ctx) {
            struct ibv_port_attr port_attr;
            memset(&port_attr, 0, sizeof(port_attr));
            if (g_verbs.fn_query_port(ctx, 1, &port_attr) == 0) {
                info.active_mtu = mtu_enum_to_bytes(port_attr.active_mtu);
                info.link_active = (port_attr.state == IBV_PORT_ACTIVE) ? 1 : 0;
            }
            int gid_index = -1;
            union ibv_gid gid;
            memset(&gid, 0, sizeof(gid));
            if (query_best_gid(ctx, 1, &gid_index, &gid) == 0) {
                info.gid_index = gid_index;
                memcpy(info.gid, gid.raw, 16);
            }
            g_verbs.fn_close_device(ctx);
        }

        out_devs[written++] = info;
    }

    g_verbs.fn_free_device_list(list);
    return written;
}

bf_rdma_conn_t* bf_rdma_conn_open(
    const char* dev_name,
    int cq_depth,
    int max_wr,
    char* err_buf,
    size_t err_cap
) {
    if (!dev_name || dev_name[0] == '\0' || cq_depth <= 0 || max_wr <= 0) {
        set_err(err_buf, err_cap, "invalid arguments to bf_rdma_conn_open");
        return NULL;
    }
    if (ensure_verbs_loaded(err_buf, err_cap) != 0) {
        return NULL;
    }

    int num_devices = 0;
    struct ibv_device** list = g_verbs.fn_get_device_list(&num_devices);
    if (!list || num_devices <= 0) {
        if (list) {
            g_verbs.fn_free_device_list(list);
        }
        set_err(err_buf, err_cap, "no RDMA devices available");
        return NULL;
    }

    struct ibv_device* found = NULL;
    for (int i = 0; i < num_devices; ++i) {
        const char* name = g_verbs.fn_get_device_name(list[i]);
        if (name && strcmp(name, dev_name) == 0) {
            found = list[i];
            break;
        }
    }

    if (!found) {
        g_verbs.fn_free_device_list(list);
        set_err(err_buf, err_cap, "RDMA device '%s' not found", dev_name);
        return NULL;
    }

    struct ibv_context* ctx = g_verbs.fn_open_device(found);
    g_verbs.fn_free_device_list(list);
    if (!ctx) {
        set_err(err_buf, err_cap, "ibv_open_device('%s') failed (errno=%d)", dev_name, errno);
        return NULL;
    }

    bf_rdma_conn_t* conn = (bf_rdma_conn_t*)calloc(1, sizeof(bf_rdma_conn_t));
    if (!conn) {
        g_verbs.fn_close_device(ctx);
        set_err(err_buf, err_cap, "out of memory allocating bf_rdma_conn_t");
        return NULL;
    }
    conn->ctx = ctx;

    struct ibv_port_attr port_attr;
    memset(&port_attr, 0, sizeof(port_attr));
    if (g_verbs.fn_query_port(ctx, 1, &port_attr) != 0) {
        set_err(err_buf, err_cap, "ibv_query_port('%s', 1) failed (errno=%d)", dev_name, errno);
        bf_rdma_conn_close(conn);
        return NULL;
    }
    if (port_attr.state != IBV_PORT_ACTIVE) {
        set_err(
            err_buf,
            err_cap,
            "RDMA device '%s' port 1 is not active (state=%d)",
            dev_name,
            (int)port_attr.state
        );
        bf_rdma_conn_close(conn);
        return NULL;
    }
    conn->active_mtu = clamp_path_mtu(port_attr.active_mtu);
    conn->local_lid = port_attr.lid;

    if (query_best_gid(ctx, 1, &conn->sgid_index, &conn->local_gid) != 0) {
        set_err(err_buf, err_cap, "ibv_query_gid('%s', port 1) found no valid GID", dev_name);
        bf_rdma_conn_close(conn);
        return NULL;
    }

    conn->pd = g_verbs.fn_alloc_pd(ctx);
    if (!conn->pd) {
        set_err(err_buf, err_cap, "ibv_alloc_pd('%s') failed (errno=%d)", dev_name, errno);
        bf_rdma_conn_close(conn);
        return NULL;
    }

    int min_wr = 2 * BF_RDMA_PIPELINE_DEPTH + 16;
    int eff_max_wr = (max_wr < min_wr) ? min_wr : max_wr;
    int min_cq = 2 * eff_max_wr;
    int eff_cq_depth = (cq_depth < min_cq) ? min_cq : cq_depth;

    conn->cq = g_verbs.fn_create_cq(ctx, eff_cq_depth, NULL, NULL, 0);
    if (!conn->cq) {
        set_err(
            err_buf,
            err_cap,
            "ibv_create_cq('%s', %d) failed (errno=%d)",
            dev_name,
            eff_cq_depth,
            errno
        );
        bf_rdma_conn_close(conn);
        return NULL;
    }

    struct ibv_qp_init_attr qp_init;
    memset(&qp_init, 0, sizeof(qp_init));
    qp_init.send_cq = conn->cq;
    qp_init.recv_cq = conn->cq;
    qp_init.qp_type = IBV_QPT_RC;
    qp_init.sq_sig_all = 0;
    qp_init.cap.max_send_wr = (uint32_t)eff_max_wr;
    qp_init.cap.max_recv_wr = (uint32_t)eff_max_wr;
    qp_init.cap.max_send_sge = 1;
    qp_init.cap.max_recv_sge = 1;
    qp_init.cap.max_inline_data = BF_RDMA_DEFAULT_MAX_INLINE_DATA;

    conn->qp = g_verbs.fn_create_qp(conn->pd, &qp_init);
    if (!conn->qp) {
        /* Some HCAs reject non-zero max_inline_data; retry cleanly with 0 so QP creation never fails. */
        memset(&qp_init, 0, sizeof(qp_init));
        qp_init.send_cq = conn->cq;
        qp_init.recv_cq = conn->cq;
        qp_init.qp_type = IBV_QPT_RC;
        qp_init.sq_sig_all = 0;
        qp_init.cap.max_send_wr = (uint32_t)eff_max_wr;
        qp_init.cap.max_recv_wr = (uint32_t)eff_max_wr;
        qp_init.cap.max_send_sge = 1;
        qp_init.cap.max_recv_sge = 1;
        qp_init.cap.max_inline_data = 0;

        conn->qp = g_verbs.fn_create_qp(conn->pd, &qp_init);
        if (!conn->qp) {
            set_err(err_buf, err_cap, "ibv_create_qp('%s') failed (errno=%d)", dev_name, errno);
            bf_rdma_conn_close(conn);
            return NULL;
        }
        conn->max_inline_data = 0;
    } else {
        uint32_t granted = qp_init.cap.max_inline_data;
        conn->max_inline_data =
            (granted > BF_RDMA_DEFAULT_MAX_INLINE_DATA) ? BF_RDMA_DEFAULT_MAX_INLINE_DATA : granted;
    }

    struct ibv_qp_attr init_attr;
    memset(&init_attr, 0, sizeof(init_attr));
    init_attr.qp_state = IBV_QPS_INIT;
    init_attr.pkey_index = 0;
    init_attr.port_num = 1;
    init_attr.qp_access_flags =
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;

    int rc = g_verbs.fn_modify_qp(
        conn->qp,
        &init_attr,
        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS
    );
    if (rc != 0) {
        set_err(err_buf, err_cap, "ibv_modify_qp('%s', RESET->INIT) failed (rc=%d, errno=%d)", dev_name, rc, errno);
        bf_rdma_conn_close(conn);
        return NULL;
    }

    conn->local_psn = arc4random() & 0x00ffffffu;
    return conn;
}

void bf_rdma_conn_close(bf_rdma_conn_t* conn) {
    if (!conn) {
        return;
    }
    if (conn->qp) {
        g_verbs.fn_destroy_qp(conn->qp);
        conn->qp = NULL;
    }
    if (conn->cq) {
        g_verbs.fn_destroy_cq(conn->cq);
        conn->cq = NULL;
    }
    if (conn->pd) {
        g_verbs.fn_dealloc_pd(conn->pd);
        conn->pd = NULL;
    }
    if (conn->ctx) {
        g_verbs.fn_close_device(conn->ctx);
        conn->ctx = NULL;
    }
    free(conn);
}

int bf_rdma_conn_local_dest(
    const bf_rdma_conn_t* conn,
    bf_rdma_dest_t* out_dest
) {
    if (!conn || !conn->qp || !out_dest) {
        return -1;
    }
    memset(out_dest, 0, sizeof(*out_dest));
    out_dest->lid = conn->local_lid;
    out_dest->qpn = conn->qp->qp_num;
    out_dest->psn = conn->local_psn;
    memcpy(out_dest->gid, conn->local_gid.raw, 16);
    return 0;
}

uint32_t bf_rdma_conn_max_inline_data(const bf_rdma_conn_t* conn) {
    if (!conn) {
        return 0;
    }
    return conn->max_inline_data;
}

int bf_rdma_conn_connect(
    bf_rdma_conn_t* conn,
    const bf_rdma_dest_t* remote,
    char* err_buf,
    size_t err_cap
) {
    if (!conn || !conn->qp || !remote) {
        set_err(err_buf, err_cap, "invalid arguments to bf_rdma_conn_connect");
        return -1;
    }

    struct ibv_qp_attr rtr_attr;
    memset(&rtr_attr, 0, sizeof(rtr_attr));
    rtr_attr.qp_state = IBV_QPS_RTR;
    rtr_attr.path_mtu = clamp_path_mtu(conn->active_mtu);
    rtr_attr.dest_qp_num = remote->qpn;
    rtr_attr.rq_psn = remote->psn;
    rtr_attr.max_dest_rd_atomic = 1;
    rtr_attr.min_rnr_timer = 12;
    rtr_attr.ah_attr.is_global = 1;
    rtr_attr.ah_attr.dlid = remote->lid;
    rtr_attr.ah_attr.sl = 0;
    rtr_attr.ah_attr.src_path_bits = 0;
    rtr_attr.ah_attr.port_num = 1;
    memcpy(rtr_attr.ah_attr.grh.dgid.raw, remote->gid, 16);
    rtr_attr.ah_attr.grh.flow_label = 0;
    rtr_attr.ah_attr.grh.sgid_index = (uint8_t)conn->sgid_index;
    rtr_attr.ah_attr.grh.hop_limit = 1;
    rtr_attr.ah_attr.grh.traffic_class = 0;

    int rc = g_verbs.fn_modify_qp(
        conn->qp,
        &rtr_attr,
        IBV_QP_STATE |
            IBV_QP_AV |
            IBV_QP_PATH_MTU |
            IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN |
            IBV_QP_MAX_DEST_RD_ATOMIC |
            IBV_QP_MIN_RNR_TIMER
    );
    if (rc != 0) {
        set_err(err_buf, err_cap, "ibv_modify_qp(INIT->RTR) failed (rc=%d, errno=%d)", rc, errno);
        return -1;
    }

    struct ibv_qp_attr rts_attr;
    memset(&rts_attr, 0, sizeof(rts_attr));
    rts_attr.qp_state = IBV_QPS_RTS;
    rts_attr.timeout = 14;
    rts_attr.retry_cnt = 7;
    rts_attr.rnr_retry = 7;
    rts_attr.sq_psn = conn->local_psn;
    rts_attr.max_rd_atomic = 1;

    rc = g_verbs.fn_modify_qp(
        conn->qp,
        &rts_attr,
        IBV_QP_STATE |
            IBV_QP_TIMEOUT |
            IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY |
            IBV_QP_SQ_PSN |
            IBV_QP_MAX_QP_RD_ATOMIC
    );
    if (rc != 0) {
        set_err(err_buf, err_cap, "ibv_modify_qp(RTR->RTS) failed (rc=%d, errno=%d)", rc, errno);
        return -1;
    }

    return 0;
}

bf_rdma_mr_t* bf_rdma_reg_mr(
    bf_rdma_conn_t* conn,
    void* addr,
    size_t len,
    uint32_t* out_lkey,
    uint32_t* out_rkey,
    char* err_buf,
    size_t err_cap
) {
    if (!conn || !conn->pd || !addr || len == 0) {
        set_err(err_buf, err_cap, "invalid arguments to bf_rdma_reg_mr");
        return NULL;
    }

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    struct ibv_mr* raw_mr = g_verbs.fn_reg_mr(conn->pd, addr, len, access);
    if (!raw_mr) {
        set_err(err_buf, err_cap, "ibv_reg_mr(len=%zu) failed (errno=%d)", len, errno);
        return NULL;
    }

    bf_rdma_mr_t* handle = (bf_rdma_mr_t*)calloc(1, sizeof(bf_rdma_mr_t));
    if (!handle) {
        g_verbs.fn_dereg_mr(raw_mr);
        set_err(err_buf, err_cap, "out of memory allocating bf_rdma_mr_t");
        return NULL;
    }
    handle->mr = raw_mr;
    handle->base_addr = addr;
    handle->len = len;

    if (out_lkey) {
        *out_lkey = raw_mr->lkey;
    }
    if (out_rkey) {
        *out_rkey = raw_mr->rkey;
    }
    return handle;
}

int bf_rdma_dereg_mr(
    bf_rdma_mr_t* mr,
    char* err_buf,
    size_t err_cap
) {
    if (!mr) {
        return 0;
    }
    int rc = 0;
    if (mr->mr) {
        rc = g_verbs.fn_dereg_mr(mr->mr);
        if (rc != 0) {
            set_err(err_buf, err_cap, "ibv_dereg_mr failed (rc=%d, errno=%d)", rc, errno);
        }
        mr->mr = NULL;
    }
    free(mr);
    return (rc == 0) ? 0 : -1;
}

int bf_rdma_post_recv(
    bf_rdma_conn_t* conn,
    bf_rdma_mr_t* mr,
    size_t offset,
    uint32_t len,
    uint64_t wr_id,
    char* err_buf,
    size_t err_cap
) {
    if (!conn || !conn->qp || !mr || !mr->mr) {
        set_err(err_buf, err_cap, "invalid arguments to bf_rdma_post_recv");
        return -1;
    }
    if (offset > mr->len || (size_t)len > mr->len - offset) {
        set_err(
            err_buf,
            err_cap,
            "bf_rdma_post_recv out of bounds (offset=%zu, len=%u, mr_len=%zu)",
            offset,
            len,
            mr->len
        );
        return -1;
    }

    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = (uint64_t)(uintptr_t)((uint8_t*)mr->base_addr + offset);
    sge.length = len;
    sge.lkey = mr->mr->lkey;

    struct ibv_recv_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.next = NULL;
    wr.sg_list = (len > 0) ? &sge : NULL;
    wr.num_sge = (len > 0) ? 1 : 0;

    struct ibv_recv_wr* bad_wr = NULL;
    int rc = ibv_post_recv(conn->qp, &wr, &bad_wr);
    if (rc != 0) {
        set_err(err_buf, err_cap, "ibv_post_recv failed (rc=%d, errno=%d)", rc, errno);
        return -1;
    }
    return 0;
}

int bf_rdma_post_send(
    bf_rdma_conn_t* conn,
    bf_rdma_mr_t* mr,
    size_t offset,
    uint32_t len,
    uint64_t wr_id,
    char* err_buf,
    size_t err_cap
) {
    if (!conn || !conn->qp || !mr || !mr->mr) {
        set_err(err_buf, err_cap, "invalid arguments to bf_rdma_post_send");
        return -1;
    }
    if (offset > mr->len || (size_t)len > mr->len - offset) {
        set_err(
            err_buf,
            err_cap,
            "bf_rdma_post_send out of bounds (offset=%zu, len=%u, mr_len=%zu)",
            offset,
            len,
            mr->len
        );
        return -1;
    }

    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = (uint64_t)(uintptr_t)((uint8_t*)mr->base_addr + offset);
    sge.length = len;
    sge.lkey = mr->mr->lkey;

    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.next = NULL;
    wr.sg_list = (len > 0) ? &sge : NULL;
    wr.num_sge = (len > 0) ? 1 : 0;
    wr.opcode = IBV_WR_SEND;
    int use_inline = (len > 0 && len <= conn->max_inline_data) ? 1 : 0;
    wr.send_flags = IBV_SEND_SIGNALED | (use_inline ? IBV_SEND_INLINE : 0);

    struct ibv_send_wr* bad_wr = NULL;
    int rc = ibv_post_send(conn->qp, &wr, &bad_wr);
    if (rc != 0 && use_inline) {
        /* Driver accepted max_inline_data at create time but rejected IBV_SEND_INLINE at post time;
         * disable inline sends for this QP and retry cleanly with normal DMA. */
        conn->max_inline_data = 0;
        wr.send_flags = IBV_SEND_SIGNALED;
        bad_wr = NULL;
        rc = ibv_post_send(conn->qp, &wr, &bad_wr);
    }
    if (rc != 0) {
        set_err(err_buf, err_cap, "ibv_post_send failed (rc=%d, errno=%d)", rc, errno);
        return -1;
    }
    return 0;
}

static int compute_slot_offset(
    size_t slot_idx,
    size_t slot_stride,
    size_t offset_in_slot,
    size_t mr_len,
    uint32_t len,
    size_t* out_offset,
    char* err_buf,
    size_t err_cap,
    const char* fn_name
) {
    if (slot_stride == 0) {
        set_err(err_buf, err_cap, "%s: slot_stride must be > 0", fn_name);
        return -1;
    }
    if (slot_idx > SIZE_MAX / slot_stride) {
        set_err(err_buf, err_cap, "%s: slot offset overflow", fn_name);
        return -1;
    }
    size_t slot_base = slot_idx * slot_stride;
    if (offset_in_slot > slot_stride || (size_t)len > slot_stride - offset_in_slot) {
        set_err(
            err_buf,
            err_cap,
            "%s: slice exceeds slot bounds (offset_in_slot=%zu, len=%u, slot_stride=%zu)",
            fn_name,
            offset_in_slot,
            len,
            slot_stride
        );
        return -1;
    }
    if (slot_base > mr_len || offset_in_slot > mr_len - slot_base) {
        set_err(
            err_buf,
            err_cap,
            "%s: slot exceeds MR bounds (slot_idx=%zu, slot_stride=%zu, mr_len=%zu)",
            fn_name,
            slot_idx,
            slot_stride,
            mr_len
        );
        return -1;
    }
    size_t total_offset = slot_base + offset_in_slot;
    if ((size_t)len > mr_len - total_offset) {
        set_err(
            err_buf,
            err_cap,
            "%s: transfer exceeds MR bounds (offset=%zu, len=%u, mr_len=%zu)",
            fn_name,
            total_offset,
            len,
            mr_len
        );
        return -1;
    }
    *out_offset = total_offset;
    return 0;
}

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
) {
    if (!conn || !conn->qp || !mr || !mr->mr) {
        set_err(err_buf, err_cap, "invalid arguments to bf_rdma_post_recv_slot");
        return -1;
    }
    size_t total_offset = 0;
    if (compute_slot_offset(
            slot_idx,
            slot_stride,
            offset_in_slot,
            mr->len,
            len,
            &total_offset,
            err_buf,
            err_cap,
            "bf_rdma_post_recv_slot"
        ) != 0) {
        return -1;
    }
    return bf_rdma_post_recv(conn, mr, total_offset, len, wr_id, err_buf, err_cap);
}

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
) {
    if (!conn || !conn->qp || !mr || !mr->mr) {
        set_err(err_buf, err_cap, "invalid arguments to bf_rdma_post_send_slot");
        return -1;
    }
    size_t total_offset = 0;
    if (compute_slot_offset(
            slot_idx,
            slot_stride,
            offset_in_slot,
            mr->len,
            len,
            &total_offset,
            err_buf,
            err_cap,
            "bf_rdma_post_send_slot"
        ) != 0) {
        return -1;
    }
    return bf_rdma_post_send(conn, mr, total_offset, len, wr_id, err_buf, err_cap);
}

int bf_rdma_poll_cq(
    bf_rdma_conn_t* conn,
    uint64_t* out_wr_ids,
    int* out_statuses,
    int max_entries,
    char* err_buf,
    size_t err_cap
) {
    if (!conn || !conn->cq || !out_wr_ids || !out_statuses || max_entries <= 0) {
        set_err(err_buf, err_cap, "invalid arguments to bf_rdma_poll_cq");
        return -1;
    }

    enum { MAX_BATCH = 64 };
    struct ibv_wc wcs[MAX_BATCH];
    int to_poll = (max_entries > MAX_BATCH) ? MAX_BATCH : max_entries;

    int n = ibv_poll_cq(conn->cq, to_poll, wcs);
    if (n < 0) {
        set_err(err_buf, err_cap, "ibv_poll_cq failed (rc=%d, errno=%d)", n, errno);
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        out_wr_ids[i] = wcs[i].wr_id;
        out_statuses[i] = (int)wcs[i].status;
    }
    return n;
}
