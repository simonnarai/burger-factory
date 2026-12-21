#![allow(dead_code)]

use std::ffi::{c_char, c_int, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BfIoLoadOp {
    pub file: *mut c_void,
    pub file_offset: usize,
    pub dst_buffer: *mut c_void,
    pub dst_offset: usize,
    pub len: usize,
}

unsafe extern "C" {
    pub fn bf_mtl_release(ptr: *mut c_void);
    pub fn bf_mtl_retain(ptr: *mut c_void) -> *mut c_void;

    // Device
    pub fn bf_mtl_create_system_default_device(err_buf: *mut c_char, err_cap: usize) -> *mut c_void;
    pub fn bf_mtl_device_name(device: *mut c_void, buf: *mut c_char, cap: usize) -> usize;
    pub fn bf_mtl_device_recommended_max_working_set_bytes(device: *mut c_void) -> u64;
    pub fn bf_mtl_device_max_buffer_length(device: *mut c_void) -> u64;
    pub fn bf_mtl_device_has_unified_memory(device: *mut c_void) -> c_int;
    pub fn bf_mtl_device_registry_id(device: *mut c_void) -> u64;
    pub fn bf_mtl_device_supports_nax(device: *mut c_void) -> c_int;

    // Buffers
    pub fn bf_mtl_device_new_buffer(
        device: *mut c_void,
        len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_device_new_buffer_with_bytes(
        device: *mut c_void,
        bytes: *const c_void,
        len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_device_new_buffer_no_copy(
        device: *mut c_void,
        ptr: *mut c_void,
        len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_buffer_length(buffer: *mut c_void) -> usize;
    pub fn bf_mtl_buffer_contents(buffer: *mut c_void) -> *mut c_void;
    pub fn bf_mtl_buffer_gpu_address(buffer: *mut c_void) -> u64;
    pub fn bf_mtl_buffer_set_purgeable_empty(buffer: *mut c_void);

    // Heap
    pub fn bf_mtl_device_new_heap(
        device: *mut c_void,
        size: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_heap_size(heap: *mut c_void) -> usize;
    pub fn bf_mtl_heap_new_buffer(
        heap: *mut c_void,
        len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;

    // Command queue / command buffer
    pub fn bf_mtl_device_new_command_queue(
        device: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_command_queue_new_command_buffer(
        queue: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_command_buffer_new_compute_encoder(
        cb: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_command_buffer_encode_signal_event(
        cb: *mut c_void,
        event: *mut c_void,
        value: u64,
    );
    pub fn bf_mtl_command_buffer_encode_wait_event(
        cb: *mut c_void,
        event: *mut c_void,
        value: u64,
    );
    pub fn bf_mtl_command_buffer_commit(cb: *mut c_void);
    pub fn bf_mtl_command_buffer_wait_until_completed(
        cb: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    pub fn bf_mtl_command_buffer_gpu_duration_secs(cb: *mut c_void) -> f64;

    // Compute encoder
    pub fn bf_mtl_compute_encoder_set_pipeline(enc: *mut c_void, pipeline: *mut c_void);
    pub fn bf_mtl_compute_encoder_set_buffer(
        enc: *mut c_void,
        index: u32,
        buffer: *mut c_void,
        offset: usize,
    );
    pub fn bf_mtl_compute_encoder_set_bytes(
        enc: *mut c_void,
        index: u32,
        bytes: *const c_void,
        len: usize,
    );
    pub fn bf_mtl_compute_encoder_set_threadgroup_memory_length(
        enc: *mut c_void,
        index: u32,
        len: usize,
    );
    pub fn bf_mtl_compute_encoder_dispatch_threadgroups(
        enc: *mut c_void,
        gx: usize,
        gy: usize,
        gz: usize,
        tx: usize,
        ty: usize,
        tz: usize,
    );
    pub fn bf_mtl_compute_encoder_dispatch_threadgroups_indirect(
        enc: *mut c_void,
        indirect_buf: *mut c_void,
        indirect_offset: usize,
        threads_per_tg_x: usize,
        threads_per_tg_y: usize,
        threads_per_tg_z: usize,
    );
    pub fn bf_mtl_compute_encoder_dispatch_threads(
        enc: *mut c_void,
        nx: usize,
        ny: usize,
        nz: usize,
        tx: usize,
        ty: usize,
        tz: usize,
    );
    pub fn bf_mtl_compute_encoder_memory_barrier_buffers(enc: *mut c_void);
    pub fn bf_mtl_compute_encoder_end(enc: *mut c_void);

    // Library / compute pipeline
    pub fn bf_mtl_device_compile_library(
        device: *mut c_void,
        source: *const c_char,
        fast_math: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_device_compile_library_metal4(
        device: *mut c_void,
        source: *const c_char,
        fast_math: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_library_get_pipeline(
        device: *mut c_void,
        library: *mut c_void,
        fn_name: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_pipeline_max_total_threads_per_threadgroup(pipeline: *mut c_void) -> usize;
    pub fn bf_mtl_pipeline_thread_execution_width(pipeline: *mut c_void) -> usize;

    // Shared event
    pub fn bf_mtl_device_new_shared_event(
        device: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_shared_event_signaled_value(event: *mut c_void) -> u64;
    pub fn bf_mtl_shared_event_set_signaled_value(event: *mut c_void, value: u64);

    // Residency set (macOS 15.0+)
    pub fn bf_mtl_device_new_residency_set(
        device: *mut c_void,
        initial_capacity: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_residency_set_add_buffer(set: *mut c_void, buffer: *mut c_void);
    pub fn bf_mtl_residency_set_remove_buffer(set: *mut c_void, buffer: *mut c_void);
    pub fn bf_mtl_residency_set_commit(set: *mut c_void);
    pub fn bf_mtl_residency_set_request_residency(set: *mut c_void);
    pub fn bf_mtl_residency_set_end_residency(set: *mut c_void);
    pub fn bf_mtl_command_queue_add_residency_set(queue: *mut c_void, set: *mut c_void);

    // Metal I/O
    pub fn bf_mtl_device_new_io_command_queue(
        device: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_device_open_io_file(
        device: *mut c_void,
        path: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub fn bf_mtl_io_command_queue_load_buffer_sync(
        queue: *mut c_void,
        file: *mut c_void,
        file_offset: usize,
        dst: *mut c_void,
        dst_offset: usize,
        len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    pub fn bf_mtl_io_command_queue_load_buffer_async(
        queue: *mut c_void,
        file: *mut c_void,
        file_offset: usize,
        dst: *mut c_void,
        dst_offset: usize,
        len: usize,
        signal_event: *mut c_void,
        signal_value: u64,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    pub fn bf_mtl_io_queue_load_batch(
        queue: *mut c_void,
        ops: *const BfIoLoadOp,
        count: usize,
        event: *mut c_void,
        signal_value: u64,
        wait_sync: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
}
