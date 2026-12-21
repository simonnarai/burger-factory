//! Low-level FFI bindings to `native/bf_rdma_bridge.c` on macOS,
//! with safe no-op / `Err(RdmaError::Unavailable)` stubs on non-macOS platforms.

use serde::{Deserialize, Serialize};

/// Wire-serializable RDMA Queue Pair addressing descriptor exchanged during TCP rendezvous.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaDest {
    pub lid: u16,
    pub _pad: u16,
    pub qpn: u32,
    pub psn: u32,
    pub gid: [u8; 16],
}

/// Human-readable IB verbs `ibv_wc_status` description.
pub fn wc_status_name(status: i32) -> &'static str {
    match status {
        0 => "IBV_WC_SUCCESS",
        1 => "IBV_WC_LOC_LEN_ERR",
        2 => "IBV_WC_LOC_QP_OP_ERR",
        3 => "IBV_WC_LOC_EEC_OP_ERR",
        4 => "IBV_WC_LOC_PROT_ERR",
        5 => "IBV_WC_WR_FLUSH_ERR",
        6 => "IBV_WC_MW_BIND_ERR",
        7 => "IBV_WC_BAD_RESP_ERR",
        8 => "IBV_WC_LOC_ACCESS_ERR",
        9 => "IBV_WC_REM_INV_REQ_ERR",
        10 => "IBV_WC_REM_ACCESS_ERR",
        11 => "IBV_WC_REM_OP_ERR",
        12 => "IBV_WC_RETRY_EXC_ERR",
        13 => "IBV_WC_RNR_RETRY_EXC_ERR",
        14 => "IBV_WC_LOC_RDD_VIOL_ERR",
        15 => "IBV_WC_REM_INV_RD_REQ_ERR",
        16 => "IBV_WC_REM_ABORT_ERR",
        17 => "IBV_WC_INV_EECN_ERR",
        18 => "IBV_WC_INV_EEC_STATE_ERR",
        19 => "IBV_WC_FATAL_ERR",
        20 => "IBV_WC_RESP_TIMEOUT_ERR",
        21 => "IBV_WC_GENERAL_ERR",
        _ => "IBV_WC_UNKNOWN_ERR",
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    use super::RdmaDest;
    use crate::{RdmaDeviceInfo, RdmaError, Result};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BfRdmaDeviceInfo {
        name: [c_char; 64],
        active_mtu: u32,
        link_active: i32,
        gid_index: i32,
        gid: [u8; 16],
    }

    impl Default for BfRdmaDeviceInfo {
        fn default() -> Self {
            Self {
                name: [0; 64],
                active_mtu: 0,
                link_active: 0,
                gid_index: -1,
                gid: [0; 16],
            }
        }
    }

    unsafe extern "C" {
        fn bf_rdma_available() -> c_int;
        fn bf_rdma_list_devices(
            out_devs: *mut BfRdmaDeviceInfo,
            max_devs: c_int,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        fn bf_rdma_conn_open(
            dev_name: *const c_char,
            cq_depth: c_int,
            max_wr: c_int,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        fn bf_rdma_conn_close(conn: *mut c_void);
        fn bf_rdma_conn_local_dest(conn: *const c_void, out_dest: *mut RdmaDest) -> c_int;
        fn bf_rdma_conn_max_inline_data(conn: *const c_void) -> u32;
        fn bf_rdma_conn_connect(
            conn: *mut c_void,
            remote: *const RdmaDest,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        fn bf_rdma_reg_mr(
            conn: *mut c_void,
            addr: *mut c_void,
            len: usize,
            out_lkey: *mut u32,
            out_rkey: *mut u32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        fn bf_rdma_dereg_mr(mr: *mut c_void, err_buf: *mut c_char, err_cap: usize) -> c_int;
        fn bf_rdma_post_recv(
            conn: *mut c_void,
            mr: *mut c_void,
            offset: usize,
            len: u32,
            wr_id: u64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        fn bf_rdma_post_send(
            conn: *mut c_void,
            mr: *mut c_void,
            offset: usize,
            len: u32,
            wr_id: u64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        fn bf_rdma_post_recv_slot(
            conn: *mut c_void,
            mr: *mut c_void,
            slot_idx: usize,
            slot_stride: usize,
            offset_in_slot: usize,
            len: u32,
            wr_id: u64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        fn bf_rdma_post_send_slot(
            conn: *mut c_void,
            mr: *mut c_void,
            slot_idx: usize,
            slot_stride: usize,
            offset_in_slot: usize,
            len: u32,
            wr_id: u64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        fn bf_rdma_poll_cq(
            conn: *mut c_void,
            out_wr_ids: *mut u64,
            out_statuses: *mut c_int,
            max_entries: c_int,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
    }

    fn err_buf_to_string(buf: &[c_char]) -> String {
        // SAFETY: `buf` is always NUL-terminated by `vsnprintf` or initialized to 0.
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
        let s = cstr.to_string_lossy().into_owned();
        if s.is_empty() {
            "unknown RDMA verbs error".to_string()
        } else {
            s
        }
    }

    pub fn rdma_available() -> bool {
        // SAFETY: `bf_rdma_available` is thread-safe (`pthread_once`) and never unwinds.
        unsafe { bf_rdma_available() != 0 }
    }

    pub fn list_rdma_devices() -> Vec<RdmaDeviceInfo> {
        let mut raw = [BfRdmaDeviceInfo::default(); 32];
        let mut err_buf = [0 as c_char; 256];
        // SAFETY: valid stack buffer with matching capacity.
        let count = unsafe {
            bf_rdma_list_devices(
                raw.as_mut_ptr(),
                raw.len() as c_int,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if count <= 0 {
            return Vec::new();
        }
        raw[..count as usize]
            .iter()
            .map(|d| {
                // SAFETY: `name` is NUL-terminated by `snprintf`.
                let name = unsafe { CStr::from_ptr(d.name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                let mut gid_hex = String::with_capacity(32);
                for b in d.gid {
                    use std::fmt::Write as _;
                    let _ = write!(&mut gid_hex, "{b:02x}");
                }
                RdmaDeviceInfo {
                    name,
                    active_mtu: d.active_mtu,
                    link_active: d.link_active != 0,
                    gid_index: d.gid_index,
                    gid_hex,
                }
            })
            .collect()
    }

    /// RAII wrapper around an opaque `bf_rdma_mr_t*`.
    /// Must be dropped BEFORE the `RdmaConn` that created it and the backing memory.
    pub struct RdmaMr {
        ptr: *mut c_void,
        #[allow(dead_code)]
        lkey: u32,
        #[allow(dead_code)]
        rkey: u32,
    }

    // SAFETY: RDMA MR handles are owned exclusively and only accessed under `RdmaPeer` Mutex.
    unsafe impl Send for RdmaMr {}

    impl Drop for RdmaMr {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                let mut err_buf = [0 as c_char; 256];
                // SAFETY: `self.ptr` was returned by `bf_rdma_reg_mr` and is dropped once.
                unsafe {
                    let _ = bf_rdma_dereg_mr(self.ptr, err_buf.as_mut_ptr(), err_buf.len());
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// RAII wrapper around an opaque `bf_rdma_conn_t*` (device ctx + PD + CQ + RC QP).
    pub struct RdmaConn {
        ptr: *mut c_void,
    }

    // SAFETY: RDMA connection handles are owned exclusively and guarded by `RdmaPeer` Mutex.
    unsafe impl Send for RdmaConn {}

    impl Drop for RdmaConn {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was returned by `bf_rdma_conn_open` and is closed once.
                unsafe {
                    bf_rdma_conn_close(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    impl RdmaConn {
        pub fn open(dev_name: &str, cq_depth: i32, max_wr: i32) -> Result<Self> {
            let c_name = CString::new(dev_name)
                .map_err(|_| RdmaError::Verbs(format!("invalid device name '{dev_name}'")))?;
            let mut err_buf = [0 as c_char; 256];
            // SAFETY: valid C string and error buffer.
            let ptr = unsafe {
                bf_rdma_conn_open(
                    c_name.as_ptr(),
                    cq_depth as c_int,
                    max_wr as c_int,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if ptr.is_null() {
                return Err(RdmaError::Verbs(err_buf_to_string(&err_buf)));
            }
            Ok(Self { ptr })
        }

        pub fn local_dest(&self) -> Result<RdmaDest> {
            let mut dest = RdmaDest::default();
            // SAFETY: `self.ptr` is valid and `dest` is writable.
            let rc = unsafe { bf_rdma_conn_local_dest(self.ptr, &mut dest) };
            if rc != 0 {
                return Err(RdmaError::Verbs(
                    "bf_rdma_conn_local_dest failed".to_string(),
                ));
            }
            Ok(dest)
        }

        pub fn max_inline_data(&self) -> u32 {
            // SAFETY: `self.ptr` is a valid `bf_rdma_conn_t*`.
            unsafe { bf_rdma_conn_max_inline_data(self.ptr) }
        }

        pub fn connect(&mut self, remote: &RdmaDest) -> Result<()> {
            let mut err_buf = [0 as c_char; 256];
            // SAFETY: `self.ptr` and `remote` are valid.
            let rc = unsafe {
                bf_rdma_conn_connect(self.ptr, remote, err_buf.as_mut_ptr(), err_buf.len())
            };
            if rc != 0 {
                return Err(RdmaError::Verbs(err_buf_to_string(&err_buf)));
            }
            Ok(())
        }

        /// Registers `[addr, addr + len)` with this connection's PD.
        ///
        /// # Safety
        /// Caller must ensure `[addr, addr + len)` remains valid and pinned until the
        /// returned `RdmaMr` is dropped, and that the `RdmaMr` is dropped before `self`.
        pub unsafe fn reg_mr(&self, addr: *mut u8, len: usize) -> Result<RdmaMr> {
            let mut lkey = 0u32;
            let mut rkey = 0u32;
            let mut err_buf = [0 as c_char; 256];
            // SAFETY: guaranteed by caller contract.
            let ptr = unsafe {
                bf_rdma_reg_mr(
                    self.ptr,
                    addr.cast::<c_void>(),
                    len,
                    &mut lkey,
                    &mut rkey,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if ptr.is_null() {
                return Err(RdmaError::Verbs(err_buf_to_string(&err_buf)));
            }
            Ok(RdmaMr { ptr, lkey, rkey })
        }

        pub fn post_recv(&self, mr: &RdmaMr, offset: usize, len: u32, wr_id: u64) -> Result<()> {
            let mut err_buf = [0 as c_char; 256];
            // SAFETY: `self.ptr` and `mr.ptr` are valid handles; bounds are checked in C.
            let rc = unsafe {
                bf_rdma_post_recv(
                    self.ptr,
                    mr.ptr,
                    offset,
                    len,
                    wr_id,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(RdmaError::Verbs(err_buf_to_string(&err_buf)));
            }
            Ok(())
        }

        pub fn post_send(&self, mr: &RdmaMr, offset: usize, len: u32, wr_id: u64) -> Result<()> {
            let mut err_buf = [0 as c_char; 256];
            // SAFETY: `self.ptr` and `mr.ptr` are valid handles; bounds are checked in C.
            let rc = unsafe {
                bf_rdma_post_send(
                    self.ptr,
                    mr.ptr,
                    offset,
                    len,
                    wr_id,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(RdmaError::Verbs(err_buf_to_string(&err_buf)));
            }
            Ok(())
        }

        pub fn post_recv_slot(
            &self,
            mr: &RdmaMr,
            slot_idx: usize,
            slot_stride: usize,
            offset_in_slot: usize,
            len: u32,
            wr_id: u64,
        ) -> Result<()> {
            let mut err_buf = [0 as c_char; 256];
            // SAFETY: `self.ptr` and `mr.ptr` are valid handles; slot/MR bounds are checked in C.
            let rc = unsafe {
                bf_rdma_post_recv_slot(
                    self.ptr,
                    mr.ptr,
                    slot_idx,
                    slot_stride,
                    offset_in_slot,
                    len,
                    wr_id,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(RdmaError::Verbs(err_buf_to_string(&err_buf)));
            }
            Ok(())
        }

        pub fn post_send_slot(
            &self,
            mr: &RdmaMr,
            slot_idx: usize,
            slot_stride: usize,
            offset_in_slot: usize,
            len: u32,
            wr_id: u64,
        ) -> Result<()> {
            let mut err_buf = [0 as c_char; 256];
            // SAFETY: `self.ptr` and `mr.ptr` are valid handles; slot/MR bounds are checked in C.
            let rc = unsafe {
                bf_rdma_post_send_slot(
                    self.ptr,
                    mr.ptr,
                    slot_idx,
                    slot_stride,
                    offset_in_slot,
                    len,
                    wr_id,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(RdmaError::Verbs(err_buf_to_string(&err_buf)));
            }
            Ok(())
        }

        pub fn poll_cq(&self, wr_ids: &mut [u64], statuses: &mut [i32]) -> Result<usize> {
            let max_entries = wr_ids.len().min(statuses.len());
            if max_entries == 0 {
                return Ok(0);
            }
            let mut err_buf = [0 as c_char; 256];
            // SAFETY: `wr_ids` and `statuses` both have at least `max_entries` slots.
            let n = unsafe {
                bf_rdma_poll_cq(
                    self.ptr,
                    wr_ids.as_mut_ptr(),
                    statuses.as_mut_ptr().cast::<c_int>(),
                    max_entries as c_int,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if n < 0 {
                return Err(RdmaError::Verbs(err_buf_to_string(&err_buf)));
            }
            Ok(n as usize)
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::RdmaDest;
    use crate::{RdmaDeviceInfo, RdmaError, Result};

    pub fn rdma_available() -> bool {
        false
    }

    pub fn list_rdma_devices() -> Vec<RdmaDeviceInfo> {
        Vec::new()
    }

    pub struct RdmaMr;
    pub struct RdmaConn;

    impl RdmaConn {
        pub fn open(_dev_name: &str, _cq_depth: i32, _max_wr: i32) -> Result<Self> {
            Err(RdmaError::Unavailable)
        }

        pub fn local_dest(&self) -> Result<RdmaDest> {
            Err(RdmaError::Unavailable)
        }

        pub fn max_inline_data(&self) -> u32 {
            0
        }

        pub fn connect(&mut self, _remote: &RdmaDest) -> Result<()> {
            Err(RdmaError::Unavailable)
        }

        /// # Safety
        /// Stub on non-macOS targets; always returns `Err(RdmaError::Unavailable)`.
        pub unsafe fn reg_mr(&self, _addr: *mut u8, _len: usize) -> Result<RdmaMr> {
            Err(RdmaError::Unavailable)
        }

        #[allow(dead_code)]
        pub fn post_recv(
            &self,
            _mr: &RdmaMr,
            _offset: usize,
            _len: u32,
            _wr_id: u64,
        ) -> Result<()> {
            Err(RdmaError::Unavailable)
        }

        #[allow(dead_code)]
        pub fn post_send(
            &self,
            _mr: &RdmaMr,
            _offset: usize,
            _len: u32,
            _wr_id: u64,
        ) -> Result<()> {
            Err(RdmaError::Unavailable)
        }

        pub fn post_recv_slot(
            &self,
            _mr: &RdmaMr,
            _slot_idx: usize,
            _slot_stride: usize,
            _offset_in_slot: usize,
            _len: u32,
            _wr_id: u64,
        ) -> Result<()> {
            Err(RdmaError::Unavailable)
        }

        pub fn post_send_slot(
            &self,
            _mr: &RdmaMr,
            _slot_idx: usize,
            _slot_stride: usize,
            _offset_in_slot: usize,
            _len: u32,
            _wr_id: u64,
        ) -> Result<()> {
            Err(RdmaError::Unavailable)
        }

        pub fn poll_cq(&self, _wr_ids: &mut [u64], _statuses: &mut [i32]) -> Result<usize> {
            Err(RdmaError::Unavailable)
        }
    }
}

pub use imp::{RdmaConn, RdmaMr, list_rdma_devices, rdma_available};
