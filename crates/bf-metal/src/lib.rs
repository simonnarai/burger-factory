//! Safe Rust wrapper around Apple's Metal framework for Burger Factory.
//!
//! On macOS the implementation talks to a small Objective-C++ C-ABI bridge
//! (`native/bf_metal_bridge.mm`). On other platforms all device operations
//! return [`MetalError::UnsupportedPlatform`] while the host-side [`Arena`]
//! allocator and its tests remain usable.

#[cfg(target_os = "macos")]
mod ffi;

use thiserror::Error;

/// Errors produced by the `bf-metal` wrapper.
#[derive(Debug, Error)]
pub enum MetalError {
    /// Metal is unavailable on this platform (for example, Linux).
    #[error("Metal is not supported on this platform")]
    UnsupportedPlatform,

    /// No usable Metal device could be obtained.
    #[error("Metal device unavailable: {0}")]
    DeviceUnavailable(String),

    /// A general Metal operation failed.
    #[error("Metal operation failed: {0}")]
    OperationFailed(String),

    /// Shader compilation failed; the payload contains the full compiler output.
    #[error("Metal shader compilation failed: {0}")]
    CompilationFailed(String),

    /// A Metal buffer allocation failed.
    #[error("Metal buffer allocation failed: {0}")]
    BufferAllocationFailed(String),

    /// A command buffer failed while executing on the GPU.
    #[error("Metal command buffer failed: {0}")]
    CommandBufferFailed(String),

    /// An argument passed to a Metal API was invalid.
    #[error("invalid Metal argument: {0}")]
    InvalidArgument(String),

    /// The static bump allocator did not have enough remaining capacity.
    #[error(
        "arena out of memory: requested {requested} bytes with alignment {align}, {available} bytes available"
    )]
    OutOfMemory {
        requested: usize,
        align: usize,
        available: usize,
    },
}

/// Convenience result alias for `bf-metal` operations.
pub type Result<T> = std::result::Result<T, MetalError>;

/// Information describing the selected Metal device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub recommended_max_working_set_bytes: u64,
    pub max_buffer_length: u64,
    pub has_unified_memory: bool,
    pub registry_id: u64,
}

/// Default alignment used by [`Arena`] allocations.
pub const DEFAULT_ALIGNMENT: usize = 256;

/// A borrowed slice of a [`Buffer`] produced by [`Arena::alloc`].
pub struct BufferSlice<'a> {
    pub buffer: &'a Buffer,
    pub offset: usize,
    pub len: usize,
}

/// A single file-to-buffer load descriptor for batched Metal I/O.
#[derive(Clone, Copy)]
pub struct IoLoadOp<'a> {
    pub file: &'a IoFileHandle,
    pub file_offset: usize,
    pub dst: &'a Buffer,
    pub dst_offset: usize,
    pub len: usize,
}

impl std::fmt::Debug for IoLoadOp<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IoLoadOp")
            .field("file_offset", &self.file_offset)
            .field("dst_offset", &self.dst_offset)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for BufferSlice<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferSlice")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl BufferSlice<'_> {
    /// View the slice contents as a byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buffer.as_bytes()[self.offset..self.offset + self.len]
    }
}

/// Static bump allocator over a single pre-allocated [`Buffer`].
///
/// Allocations are aligned to the requested power-of-two alignment (or
/// [`DEFAULT_ALIGNMENT`] when `align == 0`). Reset the allocator to reuse the
/// buffer without freeing or reallocating GPU memory.
pub struct Arena {
    buffer: Buffer,
    offset: usize,
}

impl Arena {
    pub fn new(buffer: Buffer) -> Self {
        Self { buffer, offset: 0 }
    }

    pub fn capacity(&self) -> usize {
        self.buffer.len()
    }

    pub fn used(&self) -> usize {
        self.offset
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Allocate `len` bytes aligned up to `align` bytes.
    ///
    /// A zero alignment selects [`DEFAULT_ALIGNMENT`]. On failure the
    /// allocator's bump offset is left unchanged.
    pub fn alloc(&mut self, len: usize, align: usize) -> Result<BufferSlice<'_>> {
        let align = if align == 0 {
            DEFAULT_ALIGNMENT
        } else {
            align
        };
        if !align.is_power_of_two() {
            return Err(MetalError::InvalidArgument(format!(
                "alignment {align} is not a power of two"
            )));
        }

        let capacity = self.capacity();
        let available = capacity.saturating_sub(self.offset);

        let aligned = match self.offset.checked_add(align - 1) {
            Some(value) => value & !(align - 1),
            None => {
                return Err(MetalError::OutOfMemory {
                    requested: len,
                    align,
                    available,
                });
            }
        };
        let end = match aligned.checked_add(len) {
            Some(value) if value <= capacity => value,
            _ => {
                return Err(MetalError::OutOfMemory {
                    requested: len,
                    align,
                    available,
                });
            }
        };

        self.offset = end;
        Ok(BufferSlice {
            buffer: &self.buffer,
            offset: aligned,
            len,
        })
    }

    /// Allocate `len` bytes using [`DEFAULT_ALIGNMENT`].
    pub fn alloc_default(&mut self, len: usize) -> Result<BufferSlice<'_>> {
        self.alloc(len, DEFAULT_ALIGNMENT)
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{DeviceInfo, MetalError, Result};
    use crate::ffi;
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::marker::PhantomData;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr::NonNull;
    use std::slice;
    use std::sync::Arc;

    const ERROR_BUF_LEN: usize = 4096;

    fn error_string(buf: &[u8]) -> String {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let text = String::from_utf8_lossy(&buf[..len]).into_owned();
        if text.is_empty() {
            "unknown Metal error".to_string()
        } else {
            text
        }
    }

    fn cstring_arg(value: &str, what: &str) -> Result<CString> {
        CString::new(value).map_err(|_| {
            MetalError::InvalidArgument(format!("{what} contains an interior NUL byte"))
        })
    }

    fn path_cstring(path: &Path) -> Result<CString> {
        CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            MetalError::InvalidArgument("path contains an interior NUL byte".to_string())
        })
    }

    fn device_name(raw: *mut c_void) -> String {
        let mut buf = vec![0u8; 256];
        loop {
            let required = unsafe {
                ffi::bf_mtl_device_name(raw, buf.as_mut_ptr() as *mut c_char, buf.len())
            };
            if required <= buf.len() {
                let len = required.saturating_sub(1).min(buf.len());
                return String::from_utf8_lossy(&buf[..len]).into_owned();
            }
            buf.resize(required, 0);
        }
    }

    struct DeviceInner {
        raw: NonNull<c_void>,
    }

    // SAFETY: MTLDevice is documented as thread-safe.
    unsafe impl Send for DeviceInner {}
    unsafe impl Sync for DeviceInner {}

    impl Drop for DeviceInner {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    /// Handle to a Metal device (`id<MTLDevice>`).
    #[derive(Clone)]
    pub struct Device {
        inner: Arc<DeviceInner>,
    }

    impl Device {
        pub fn system_default() -> Result<Self> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_create_system_default_device(
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::DeviceUnavailable(error_string(&err)));
            };
            Ok(Self {
                inner: Arc::new(DeviceInner { raw }),
            })
        }

        pub fn info(&self) -> DeviceInfo {
            let raw = self.inner.raw.as_ptr();
            DeviceInfo {
                name: device_name(raw),
                recommended_max_working_set_bytes: unsafe {
                    ffi::bf_mtl_device_recommended_max_working_set_bytes(raw)
                },
                max_buffer_length: unsafe { ffi::bf_mtl_device_max_buffer_length(raw) },
                has_unified_memory: unsafe { ffi::bf_mtl_device_has_unified_memory(raw) != 0 },
                registry_id: unsafe { ffi::bf_mtl_device_registry_id(raw) },
            }
        }

        /// Whether the device exposes Apple M5+ NAX tensor-unit support
        /// (Metal 4 / `MetalPerformancePrimitives` `matmul2d`).
        pub fn supports_nax(&self) -> bool {
            unsafe { ffi::bf_mtl_device_supports_nax(self.inner.raw.as_ptr()) != 0 }
        }

        pub fn new_command_queue(&self) -> Result<CommandQueue> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_new_command_queue(
                    self.inner.raw.as_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(CommandQueue {
                inner: Arc::new(CommandQueueInner {
                    raw,
                    _device: self.inner.clone(),
                }),
            })
        }

        pub fn new_io_command_queue(&self) -> Result<IoCommandQueue> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_new_io_command_queue(
                    self.inner.raw.as_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(IoCommandQueue {
                raw,
                _device: self.inner.clone(),
            })
        }

        pub fn open_io_file(&self, path: &Path) -> Result<IoFileHandle> {
            let path = path_cstring(path)?;
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_open_io_file(
                    self.inner.raw.as_ptr(),
                    path.as_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(IoFileHandle {
                raw,
                _device: self.inner.clone(),
            })
        }

        pub fn new_shared_event(&self) -> Result<SharedEvent> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_new_shared_event(
                    self.inner.raw.as_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(SharedEvent {
                raw,
                _device: self.inner.clone(),
            })
        }

        pub fn new_residency_set(&self, initial_capacity: usize) -> Result<ResidencySet> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_new_residency_set(
                    self.inner.raw.as_ptr(),
                    initial_capacity,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(ResidencySet {
                raw,
                _device: self.inner.clone(),
            })
        }

        pub fn new_buffer(&self, len: usize) -> Result<Buffer> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_new_buffer(
                    self.inner.raw.as_ptr(),
                    len,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::BufferAllocationFailed(error_string(&err)));
            };
            Ok(Buffer {
                raw,
                len,
                _device: self.inner.clone(),
                _heap: None,
            })
        }

        pub fn new_buffer_with_bytes(&self, bytes: &[u8]) -> Result<Buffer> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_new_buffer_with_bytes(
                    self.inner.raw.as_ptr(),
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::BufferAllocationFailed(error_string(&err)));
            };
            Ok(Buffer {
                raw,
                len: bytes.len(),
                _device: self.inner.clone(),
                _heap: None,
            })
        }

        /// Create a zero-copy shared buffer wrapping `ptr`.
        ///
        /// # Safety
        ///
        /// `ptr` must be valid for reads and writes of `len` bytes for the
        /// lifetime of the returned [`Buffer`] and must satisfy Metal's
        /// page-alignment requirements for `newBufferWithBytesNoCopy:length:options:deallocator:`.
        pub unsafe fn new_buffer_no_copy(&self, ptr: *mut c_void, len: usize) -> Result<Buffer> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_new_buffer_no_copy(
                    self.inner.raw.as_ptr(),
                    ptr,
                    len,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::BufferAllocationFailed(error_string(&err)));
            };
            Ok(Buffer {
                raw,
                len,
                _device: self.inner.clone(),
                _heap: None,
            })
        }

        pub fn new_heap(&self, size: usize) -> Result<Heap> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_new_heap(
                    self.inner.raw.as_ptr(),
                    size,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(Heap {
                inner: Arc::new(HeapInner {
                    raw,
                    device: self.inner.clone(),
                }),
            })
        }

        pub fn compile_library(&self, source: &str, fast_math: bool) -> Result<Library> {
            let source = cstring_arg(source, "shader source")?;
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_compile_library(
                    self.inner.raw.as_ptr(),
                    source.as_ptr(),
                    if fast_math { 1 as c_int } else { 0 as c_int },
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::CompilationFailed(error_string(&err)));
            };
            Ok(Library {
                inner: Arc::new(LibraryInner {
                    raw,
                    device: self.inner.clone(),
                }),
            })
        }

        /// Compile MSL using `MTLLanguageVersion4_0` (macOS 26+) so shaders
        /// that include `MetalPerformancePrimitives` can use NAX tensor ops.
        pub fn compile_library_metal4(&self, source: &str, fast_math: bool) -> Result<Library> {
            let source = cstring_arg(source, "shader source")?;
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_device_compile_library_metal4(
                    self.inner.raw.as_ptr(),
                    source.as_ptr(),
                    if fast_math { 1 as c_int } else { 0 as c_int },
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::CompilationFailed(error_string(&err)));
            };
            Ok(Library {
                inner: Arc::new(LibraryInner {
                    raw,
                    device: self.inner.clone(),
                }),
            })
        }
    }

    /// Handle to a shared-memory `MTLBuffer`.
    pub struct Buffer {
        raw: NonNull<c_void>,
        len: usize,
        _device: Arc<DeviceInner>,
        _heap: Option<Arc<HeapInner>>,
    }

    // SAFETY: MTLBuffer access is synchronized by Metal; Rust aliasing rules
    // are enforced by the &self / &mut self methods on Buffer.
    unsafe impl Send for Buffer {}
    unsafe impl Sync for Buffer {}

    impl Drop for Buffer {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    impl Buffer {
        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn as_ptr(&self) -> *const u8 {
            unsafe { ffi::bf_mtl_buffer_contents(self.raw.as_ptr()) as *const u8 }
        }

        pub fn as_mut_ptr(&self) -> *mut u8 {
            unsafe { ffi::bf_mtl_buffer_contents(self.raw.as_ptr()) as *mut u8 }
        }

        pub fn as_bytes(&self) -> &[u8] {
            if self.len == 0 {
                return &[];
            }
            unsafe { slice::from_raw_parts(self.as_ptr(), self.len) }
        }

        pub fn as_bytes_mut(&mut self) -> &mut [u8] {
            if self.len == 0 {
                return &mut [];
            }
            unsafe { slice::from_raw_parts_mut(self.as_mut_ptr(), self.len) }
        }

        pub fn gpu_address(&self) -> u64 {
            unsafe { ffi::bf_mtl_buffer_gpu_address(self.raw.as_ptr()) }
        }

        /// Hint XNU/IOGPU to discard this buffer's physical backing pages immediately
        /// instead of pushing them into the VM compressor on deallocation.
        ///
        /// Caller MUST guarantee no GPU command buffer or `MTLResidencySet` still
        /// references this buffer.
        pub fn mark_purgeable_empty(&self) {
            unsafe { ffi::bf_mtl_buffer_set_purgeable_empty(self.raw.as_ptr()) }
        }
    }

    impl Clone for Buffer {
        fn clone(&self) -> Self {
            let raw = unsafe { ffi::bf_mtl_retain(self.raw.as_ptr()) };
            let raw: NonNull<c_void> =
                NonNull::new(raw).expect("bf_mtl_retain returned null");
            Self {
                raw,
                len: self.len,
                _device: self._device.clone(),
                _heap: self._heap.clone(),
            }
        }
    }

    struct HeapInner {
        raw: NonNull<c_void>,
        device: Arc<DeviceInner>,
    }

    unsafe impl Send for HeapInner {}
    unsafe impl Sync for HeapInner {}

    impl Drop for HeapInner {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    /// Handle to an `MTLHeap`.
    pub struct Heap {
        inner: Arc<HeapInner>,
    }

    unsafe impl Send for Heap {}
    unsafe impl Sync for Heap {}

    impl Heap {
        pub fn size(&self) -> usize {
            unsafe { ffi::bf_mtl_heap_size(self.inner.raw.as_ptr()) }
        }

        pub fn new_buffer(&self, len: usize) -> Result<Buffer> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_heap_new_buffer(
                    self.inner.raw.as_ptr(),
                    len,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::BufferAllocationFailed(error_string(&err)));
            };
            Ok(Buffer {
                raw,
                len,
                _device: self.inner.device.clone(),
                _heap: Some(self.inner.clone()),
            })
        }
    }

    struct LibraryInner {
        raw: NonNull<c_void>,
        device: Arc<DeviceInner>,
    }

    unsafe impl Send for LibraryInner {}
    unsafe impl Sync for LibraryInner {}

    impl Drop for LibraryInner {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    /// Handle to a compiled `MTLLibrary`.
    pub struct Library {
        inner: Arc<LibraryInner>,
    }

    impl Library {
        pub fn get_pipeline(&self, fn_name: &str) -> Result<ComputePipeline> {
            let name = cstring_arg(fn_name, "function name")?;
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_library_get_pipeline(
                    self.inner.device.raw.as_ptr(),
                    self.inner.raw.as_ptr(),
                    name.as_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(ComputePipeline {
                raw,
                _library: self.inner.clone(),
            })
        }
    }

    /// Handle to a compiled `MTLComputePipelineState`.
    pub struct ComputePipeline {
        raw: NonNull<c_void>,
        _library: Arc<LibraryInner>,
    }

    unsafe impl Send for ComputePipeline {}
    unsafe impl Sync for ComputePipeline {}

    impl Drop for ComputePipeline {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    impl ComputePipeline {
        pub fn max_total_threads_per_threadgroup(&self) -> usize {
            unsafe { ffi::bf_mtl_pipeline_max_total_threads_per_threadgroup(self.raw.as_ptr()) }
        }

        pub fn thread_execution_width(&self) -> usize {
            unsafe { ffi::bf_mtl_pipeline_thread_execution_width(self.raw.as_ptr()) }
        }
    }

    struct CommandQueueInner {
        raw: NonNull<c_void>,
        _device: Arc<DeviceInner>,
    }

    unsafe impl Send for CommandQueueInner {}
    unsafe impl Sync for CommandQueueInner {}

    impl Drop for CommandQueueInner {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    /// Handle to an `MTLCommandQueue`.
    pub struct CommandQueue {
        inner: Arc<CommandQueueInner>,
    }

    unsafe impl Send for CommandQueue {}
    unsafe impl Sync for CommandQueue {}

    impl CommandQueue {
        pub fn new_command_buffer(&self) -> Result<CommandBuffer> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_command_queue_new_command_buffer(
                    self.inner.raw.as_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(CommandBuffer {
                raw,
                _queue: self.inner.clone(),
            })
        }

        pub fn add_residency_set(&self, set: &ResidencySet) {
            unsafe {
                ffi::bf_mtl_command_queue_add_residency_set(
                    self.inner.raw.as_ptr(),
                    set.raw.as_ptr(),
                );
            }
        }
    }

    /// Handle to an `MTLCommandBuffer`.
    pub struct CommandBuffer {
        raw: NonNull<c_void>,
        _queue: Arc<CommandQueueInner>,
    }

    unsafe impl Send for CommandBuffer {}
    unsafe impl Sync for CommandBuffer {}

    impl Drop for CommandBuffer {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    impl CommandBuffer {
        pub fn new_compute_encoder(&self) -> Result<ComputeEncoder<'_>> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let raw = unsafe {
                ffi::bf_mtl_command_buffer_new_compute_encoder(
                    self.raw.as_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            let Some(raw) = NonNull::new(raw) else {
                return Err(MetalError::OperationFailed(error_string(&err)));
            };
            Ok(ComputeEncoder {
                raw,
                ended: false,
                indirect_recording: None,
                _marker: PhantomData,
            })
        }

        pub fn encode_signal_event(&self, event: &SharedEvent, value: u64) {
            unsafe {
                ffi::bf_mtl_command_buffer_encode_signal_event(
                    self.raw.as_ptr(),
                    event.raw.as_ptr(),
                    value,
                );
            }
        }

        pub fn encode_wait_event(&self, event: &SharedEvent, value: u64) {
            unsafe {
                ffi::bf_mtl_command_buffer_encode_wait_event(
                    self.raw.as_ptr(),
                    event.raw.as_ptr(),
                    value,
                );
            }
        }

        pub fn commit(&self) {
            unsafe {
                ffi::bf_mtl_command_buffer_commit(self.raw.as_ptr());
            }
        }

        pub fn wait_until_completed(&self) -> Result<()> {
            let mut err = [0u8; ERROR_BUF_LEN];
            let status = unsafe {
                ffi::bf_mtl_command_buffer_wait_until_completed(
                    self.raw.as_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(MetalError::CommandBufferFailed(error_string(&err)))
            }
        }

        pub fn gpu_duration_secs(&self) -> f64 {
            unsafe { ffi::bf_mtl_command_buffer_gpu_duration_secs(self.raw.as_ptr()) }
        }
    }

    struct IndirectRecording {
        buf: Buffer,
        max_slots: usize,
        slots: Vec<[u32; 3]>,
        paused: bool,
    }

    /// Handle to an active `MTLComputeCommandEncoder`.
    ///
    /// The encoder is ended automatically on drop if [`ComputeEncoder::end`]
    /// was not called explicitly.
    pub struct ComputeEncoder<'a> {
        raw: NonNull<c_void>,
        ended: bool,
        indirect_recording: Option<IndirectRecording>,
        _marker: PhantomData<&'a CommandBuffer>,
    }

    impl Drop for ComputeEncoder<'_> {
        fn drop(&mut self) {
            if !self.ended {
                unsafe {
                    ffi::bf_mtl_compute_encoder_end(self.raw.as_ptr());
                }
                self.ended = true;
            }
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    impl ComputeEncoder<'_> {
        pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
            unsafe {
                ffi::bf_mtl_compute_encoder_set_pipeline(
                    self.raw.as_ptr(),
                    pipeline.raw.as_ptr(),
                );
            }
        }

        pub fn set_buffer(&mut self, index: u32, buffer: &Buffer, offset: usize) {
            unsafe {
                ffi::bf_mtl_compute_encoder_set_buffer(
                    self.raw.as_ptr(),
                    index,
                    buffer.raw.as_ptr(),
                    offset,
                );
            }
        }

        pub fn set_bytes(&mut self, index: u32, bytes: &[u8]) {
            unsafe {
                ffi::bf_mtl_compute_encoder_set_bytes(
                    self.raw.as_ptr(),
                    index,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                );
            }
        }

        pub fn set_threadgroup_memory_length(&mut self, index: u32, len: usize) {
            unsafe {
                ffi::bf_mtl_compute_encoder_set_threadgroup_memory_length(
                    self.raw.as_ptr(),
                    index,
                    len,
                );
            }
        }

        pub fn dispatch_threadgroups(
            &mut self,
            grid: (usize, usize, usize),
            threadgroup: (usize, usize, usize),
        ) {
            if let Some(rec) = self.indirect_recording.as_mut() {
                if !rec.paused && rec.slots.len() < rec.max_slots {
                    let slot = rec.slots.len();
                    rec.slots.push([
                        grid.0 as u32,
                        grid.1 as u32,
                        grid.2 as u32,
                    ]);
                    let enc_raw = self.raw.as_ptr();
                    let buf_raw = rec.buf.raw.as_ptr();
                    unsafe {
                        ffi::bf_mtl_compute_encoder_dispatch_threadgroups_indirect(
                            enc_raw,
                            buf_raw,
                            slot * 12,
                            threadgroup.0,
                            threadgroup.1,
                            threadgroup.2,
                        );
                    }
                    return;
                }
            }
            unsafe {
                ffi::bf_mtl_compute_encoder_dispatch_threadgroups(
                    self.raw.as_ptr(),
                    grid.0,
                    grid.1,
                    grid.2,
                    threadgroup.0,
                    threadgroup.1,
                    threadgroup.2,
                );
            }
        }

        pub fn dispatch_threadgroups_indirect(
            &mut self,
            indirect_buf: &Buffer,
            byte_offset: usize,
            threads_per_threadgroup: (usize, usize, usize),
        ) {
            unsafe {
                ffi::bf_mtl_compute_encoder_dispatch_threadgroups_indirect(
                    self.raw.as_ptr(),
                    indirect_buf.raw.as_ptr(),
                    byte_offset,
                    threads_per_threadgroup.0,
                    threads_per_threadgroup.1,
                    threads_per_threadgroup.2,
                );
            }
        }

        pub fn begin_indirect_recording(&mut self, buf: Buffer, max_slots: usize) {
            self.indirect_recording = Some(IndirectRecording {
                buf,
                max_slots,
                slots: Vec::new(),
                paused: false,
            });
        }

        pub fn pause_indirect_recording(&mut self) {
            if let Some(rec) = self.indirect_recording.as_mut() {
                rec.paused = true;
            }
        }

        pub fn resume_indirect_recording(&mut self) {
            if let Some(rec) = self.indirect_recording.as_mut() {
                rec.paused = false;
            }
        }

        pub fn indirect_slot_count(&self) -> usize {
            self.indirect_recording
                .as_ref()
                .map_or(0, |rec| rec.slots.len())
        }

        pub fn flush_indirect_recording(&mut self) -> usize {
            let Some(mut rec) = self.indirect_recording.take() else {
                return 0;
            };
            let count = rec.slots.len();
            let bytes = rec.buf.as_bytes_mut();
            for (slot_idx, slot) in rec.slots.iter().enumerate() {
                let off = slot_idx * 12;
                for (j, value) in slot.iter().enumerate() {
                    let b = value.to_le_bytes();
                    let dst = off + j * 4;
                    if dst + 4 <= bytes.len() {
                        bytes[dst..dst + 4].copy_from_slice(&b);
                    }
                }
            }
            count
        }

        pub fn dispatch_threads(
            &mut self,
            threads: (usize, usize, usize),
            threadgroup: (usize, usize, usize),
        ) {
            unsafe {
                ffi::bf_mtl_compute_encoder_dispatch_threads(
                    self.raw.as_ptr(),
                    threads.0,
                    threads.1,
                    threads.2,
                    threadgroup.0,
                    threadgroup.1,
                    threadgroup.2,
                );
            }
        }

        pub fn memory_barrier_buffers(&mut self) {
            unsafe {
                ffi::bf_mtl_compute_encoder_memory_barrier_buffers(self.raw.as_ptr());
            }
        }

        pub fn end(mut self) {
            if !self.ended {
                unsafe {
                    ffi::bf_mtl_compute_encoder_end(self.raw.as_ptr());
                }
                self.ended = true;
            }
        }
    }

    /// Handle to an `MTLSharedEvent`.
    pub struct SharedEvent {
        raw: NonNull<c_void>,
        _device: Arc<DeviceInner>,
    }

    unsafe impl Send for SharedEvent {}
    unsafe impl Sync for SharedEvent {}

    impl Drop for SharedEvent {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    impl SharedEvent {
        pub fn signaled_value(&self) -> u64 {
            unsafe { ffi::bf_mtl_shared_event_signaled_value(self.raw.as_ptr()) }
        }

        pub fn set_signaled_value(&self, value: u64) {
            unsafe {
                ffi::bf_mtl_shared_event_set_signaled_value(self.raw.as_ptr(), value);
            }
        }
    }

    /// Handle to an `MTLResidencySet` (macOS 15.0+).
    pub struct ResidencySet {
        raw: NonNull<c_void>,
        _device: Arc<DeviceInner>,
    }

    unsafe impl Send for ResidencySet {}
    unsafe impl Sync for ResidencySet {}

    impl Drop for ResidencySet {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_residency_set_end_residency(self.raw.as_ptr());
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    impl ResidencySet {
        pub fn add_buffer(&self, buf: &Buffer) {
            unsafe {
                ffi::bf_mtl_residency_set_add_buffer(self.raw.as_ptr(), buf.raw.as_ptr());
            }
        }

        pub fn remove_buffer(&self, buf: &Buffer) {
            unsafe {
                ffi::bf_mtl_residency_set_remove_buffer(self.raw.as_ptr(), buf.raw.as_ptr());
            }
        }

        pub fn commit(&self) {
            unsafe {
                ffi::bf_mtl_residency_set_commit(self.raw.as_ptr());
            }
        }

        pub fn request_residency(&self) {
            unsafe {
                ffi::bf_mtl_residency_set_request_residency(self.raw.as_ptr());
            }
        }

        pub fn end_residency(&self) {
            unsafe {
                ffi::bf_mtl_residency_set_end_residency(self.raw.as_ptr());
            }
        }
    }

    /// Handle to an `MTLIOFileHandle`.
    pub struct IoFileHandle {
        raw: NonNull<c_void>,
        _device: Arc<DeviceInner>,
    }

    unsafe impl Send for IoFileHandle {}
    unsafe impl Sync for IoFileHandle {}

    impl Drop for IoFileHandle {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    /// Handle to an `MTLIOCommandQueue`.
    pub struct IoCommandQueue {
        raw: NonNull<c_void>,
        _device: Arc<DeviceInner>,
    }

    unsafe impl Send for IoCommandQueue {}
    unsafe impl Sync for IoCommandQueue {}

    impl Drop for IoCommandQueue {
        fn drop(&mut self) {
            unsafe {
                ffi::bf_mtl_release(self.raw.as_ptr());
            }
        }
    }

    impl IoCommandQueue {
        pub fn load_buffer_sync(
            &self,
            file: &IoFileHandle,
            file_offset: usize,
            dst: &Buffer,
            dst_offset: usize,
            len: usize,
        ) -> Result<()> {
            if dst_offset.checked_add(len).is_none_or(|end| end > dst.len()) {
                return Err(MetalError::InvalidArgument(format!(
                    "I/O load range {dst_offset}..+{len} exceeds destination buffer length {}",
                    dst.len()
                )));
            }
            let mut err = [0u8; ERROR_BUF_LEN];
            let status = unsafe {
                ffi::bf_mtl_io_command_queue_load_buffer_sync(
                    self.raw.as_ptr(),
                    file.raw.as_ptr(),
                    file_offset,
                    dst.raw.as_ptr(),
                    dst_offset,
                    len,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(MetalError::OperationFailed(error_string(&err)))
            }
        }

        pub fn load_buffer_async(
            &self,
            file: &IoFileHandle,
            file_offset: usize,
            dst: &Buffer,
            dst_offset: usize,
            len: usize,
            signal: Option<(&SharedEvent, u64)>,
        ) -> Result<()> {
            if dst_offset.checked_add(len).is_none_or(|end| end > dst.len()) {
                return Err(MetalError::InvalidArgument(format!(
                    "I/O load range {dst_offset}..+{len} exceeds destination buffer length {}",
                    dst.len()
                )));
            }
            let mut err = [0u8; ERROR_BUF_LEN];
            let (event_ptr, event_value) = match signal {
                Some((event, value)) => (event.raw.as_ptr(), value),
                None => (std::ptr::null_mut(), 0),
            };
            let status = unsafe {
                ffi::bf_mtl_io_command_queue_load_buffer_async(
                    self.raw.as_ptr(),
                    file.raw.as_ptr(),
                    file_offset,
                    dst.raw.as_ptr(),
                    dst_offset,
                    len,
                    event_ptr,
                    event_value,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(MetalError::OperationFailed(error_string(&err)))
            }
        }

        fn load_buffers_batch_inner(
            &self,
            ops: &[super::IoLoadOp<'_>],
            signal: Option<(&SharedEvent, u64)>,
            wait_sync: bool,
        ) -> Result<()> {
            if ops.is_empty() {
                return Ok(());
            }
            let mut raw_ops = Vec::with_capacity(ops.len());
            for (idx, op) in ops.iter().enumerate() {
                if op
                    .dst_offset
                    .checked_add(op.len)
                    .is_none_or(|end| end > op.dst.len())
                {
                    return Err(MetalError::InvalidArgument(format!(
                        "I/O batch op {idx} range {}..+{} exceeds destination buffer length {}",
                        op.dst_offset,
                        op.len,
                        op.dst.len()
                    )));
                }
                raw_ops.push(ffi::BfIoLoadOp {
                    file: op.file.raw.as_ptr(),
                    file_offset: op.file_offset,
                    dst_buffer: op.dst.raw.as_ptr(),
                    dst_offset: op.dst_offset,
                    len: op.len,
                });
            }
            let mut err = [0u8; ERROR_BUF_LEN];
            let (event_ptr, event_value) = match signal {
                Some((event, value)) => (event.raw.as_ptr(), value),
                None => (std::ptr::null_mut(), 0),
            };
            let status = unsafe {
                ffi::bf_mtl_io_queue_load_batch(
                    self.raw.as_ptr(),
                    raw_ops.as_ptr(),
                    raw_ops.len(),
                    event_ptr,
                    event_value,
                    if wait_sync { 1 as c_int } else { 0 as c_int },
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(MetalError::OperationFailed(error_string(&err)))
            }
        }

        /// Submit all `ops` in a single `MTLIOCommandBuffer` with an internal
        /// barrier before signaling `signal` (if provided).
        pub fn load_buffers_batch_async(
            &self,
            ops: &[super::IoLoadOp<'_>],
            signal: Option<(&SharedEvent, u64)>,
        ) -> Result<()> {
            self.load_buffers_batch_inner(ops, signal, false)
        }

        /// Submit all `ops` in a single `MTLIOCommandBuffer` with an internal
        /// barrier and block until completion.
        pub fn load_buffers_batch_sync(&self, ops: &[super::IoLoadOp<'_>]) -> Result<()> {
            self.load_buffers_batch_inner(ops, None, true)
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::{DeviceInfo, MetalError, Result};
    use std::ffi::c_void;
    use std::marker::PhantomData;
    use std::path::Path;

    #[derive(Clone, Debug)]
    pub struct Device {
        _private: (),
    }

    impl Device {
        pub fn system_default() -> Result<Self> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn info(&self) -> DeviceInfo {
            DeviceInfo {
                name: String::new(),
                recommended_max_working_set_bytes: 0,
                max_buffer_length: 0,
                has_unified_memory: false,
                registry_id: 0,
            }
        }

        pub fn supports_nax(&self) -> bool {
            false
        }

        pub fn new_command_queue(&self) -> Result<CommandQueue> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn new_io_command_queue(&self) -> Result<IoCommandQueue> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn open_io_file(&self, _path: &Path) -> Result<IoFileHandle> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn new_shared_event(&self) -> Result<SharedEvent> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn new_residency_set(&self, _initial_capacity: usize) -> Result<ResidencySet> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn new_buffer(&self, _len: usize) -> Result<Buffer> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn new_buffer_with_bytes(&self, _bytes: &[u8]) -> Result<Buffer> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub unsafe fn new_buffer_no_copy(&self, _ptr: *mut c_void, _len: usize) -> Result<Buffer> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn new_heap(&self, _size: usize) -> Result<Heap> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn compile_library(&self, _source: &str, _fast_math: bool) -> Result<Library> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn compile_library_metal4(&self, _source: &str, _fast_math: bool) -> Result<Library> {
            Err(MetalError::UnsupportedPlatform)
        }
    }

    #[derive(Clone)]
    pub struct Buffer {
        data: Vec<u8>,
    }

    impl Buffer {
        #[cfg(test)]
        pub(crate) fn new_host(len: usize) -> Self {
            Self {
                data: vec![0u8; len],
            }
        }

        pub fn len(&self) -> usize {
            self.data.len()
        }

        pub fn is_empty(&self) -> bool {
            self.data.is_empty()
        }

        pub fn as_ptr(&self) -> *const u8 {
            self.data.as_ptr()
        }

        pub fn as_mut_ptr(&self) -> *mut u8 {
            self.data.as_ptr() as *mut u8
        }

        pub fn as_bytes(&self) -> &[u8] {
            &self.data
        }

        pub fn as_bytes_mut(&mut self) -> &mut [u8] {
            &mut self.data
        }

        pub fn gpu_address(&self) -> u64 {
            self.data.as_ptr() as u64
        }

        pub fn mark_purgeable_empty(&self) {}
    }

    pub struct Heap {
        _private: (),
    }

    impl Heap {
        pub fn size(&self) -> usize {
            0
        }

        pub fn new_buffer(&self, _len: usize) -> Result<Buffer> {
            Err(MetalError::UnsupportedPlatform)
        }
    }

    pub struct Library {
        _private: (),
    }

    impl Library {
        pub fn get_pipeline(&self, _fn_name: &str) -> Result<ComputePipeline> {
            Err(MetalError::UnsupportedPlatform)
        }
    }

    pub struct ComputePipeline {
        _private: (),
    }

    impl ComputePipeline {
        pub fn max_total_threads_per_threadgroup(&self) -> usize {
            0
        }

        pub fn thread_execution_width(&self) -> usize {
            0
        }
    }

    pub struct CommandQueue {
        _private: (),
    }

    impl CommandQueue {
        pub fn new_command_buffer(&self) -> Result<CommandBuffer> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn add_residency_set(&self, _set: &ResidencySet) {}
    }

    pub struct CommandBuffer {
        _private: (),
    }

    impl CommandBuffer {
        pub fn new_compute_encoder(&self) -> Result<ComputeEncoder<'_>> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn encode_signal_event(&self, _event: &SharedEvent, _value: u64) {}

        pub fn encode_wait_event(&self, _event: &SharedEvent, _value: u64) {}

        pub fn commit(&self) {}

        pub fn wait_until_completed(&self) -> Result<()> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn gpu_duration_secs(&self) -> f64 {
            0.0
        }
    }

    pub struct ComputeEncoder<'a> {
        _marker: PhantomData<&'a CommandBuffer>,
        indirect_recording: Option<IndirectRecording>,
    }

    struct IndirectRecording {
        buf: Buffer,
        max_slots: usize,
        slots: Vec<[u32; 3]>,
        paused: bool,
    }

    impl ComputeEncoder<'_> {
        pub fn set_pipeline(&mut self, _pipeline: &ComputePipeline) {}

        pub fn set_buffer(&mut self, _index: u32, _buffer: &Buffer, _offset: usize) {}

        pub fn set_bytes(&mut self, _index: u32, _bytes: &[u8]) {}

        pub fn set_threadgroup_memory_length(&mut self, _index: u32, _len: usize) {}

        pub fn dispatch_threadgroups(
            &mut self,
            grid: (usize, usize, usize),
            threadgroup: (usize, usize, usize),
        ) {
            if let Some(rec) = self.indirect_recording.as_mut() {
                if !rec.paused && rec.slots.len() < rec.max_slots {
                    let slot = rec.slots.len();
                    rec.slots.push([
                        grid.0 as u32,
                        grid.1 as u32,
                        grid.2 as u32,
                    ]);
                    let buf = rec.buf.clone();
                    self.dispatch_threadgroups_indirect(
                        &buf,
                        slot * 12,
                        threadgroup,
                    );
                    return;
                }
            }
        }

        pub fn dispatch_threadgroups_indirect(
            &mut self,
            _indirect_buf: &Buffer,
            _byte_offset: usize,
            _threads_per_threadgroup: (usize, usize, usize),
        ) {
        }

        pub fn begin_indirect_recording(&mut self, buf: Buffer, max_slots: usize) {
            self.indirect_recording = Some(IndirectRecording {
                buf,
                max_slots,
                slots: Vec::new(),
                paused: false,
            });
        }

        pub fn pause_indirect_recording(&mut self) {
            if let Some(rec) = self.indirect_recording.as_mut() {
                rec.paused = true;
            }
        }

        pub fn resume_indirect_recording(&mut self) {
            if let Some(rec) = self.indirect_recording.as_mut() {
                rec.paused = false;
            }
        }

        pub fn indirect_slot_count(&self) -> usize {
            self.indirect_recording
                .as_ref()
                .map_or(0, |rec| rec.slots.len())
        }

        pub fn flush_indirect_recording(&mut self) -> usize {
            let Some(mut rec) = self.indirect_recording.take() else {
                return 0;
            };
            let count = rec.slots.len();
            let bytes = rec.buf.as_bytes_mut();
            for (slot_idx, slot) in rec.slots.iter().enumerate() {
                let off = slot_idx * 12;
                for (j, value) in slot.iter().enumerate() {
                    let b = value.to_le_bytes();
                    let dst = off + j * 4;
                    if dst + 4 <= bytes.len() {
                        bytes[dst..dst + 4].copy_from_slice(&b);
                    }
                }
            }
            count
        }

        pub fn dispatch_threads(
            &mut self,
            _threads: (usize, usize, usize),
            _threadgroup: (usize, usize, usize),
        ) {
        }

        pub fn memory_barrier_buffers(&mut self) {}

        pub fn end(self) {}
    }

    pub struct SharedEvent {
        _private: (),
    }

    impl SharedEvent {
        pub fn signaled_value(&self) -> u64 {
            0
        }

        pub fn set_signaled_value(&self, _value: u64) {}
    }

    pub struct ResidencySet {
        _private: (),
    }

    impl ResidencySet {
        pub fn add_buffer(&self, _buf: &Buffer) {}

        pub fn remove_buffer(&self, _buf: &Buffer) {}

        pub fn commit(&self) {}

        pub fn request_residency(&self) {}

        pub fn end_residency(&self) {}
    }

    pub struct IoFileHandle {
        _private: (),
    }

    #[cfg(test)]
    impl IoFileHandle {
        pub(crate) fn new_stub() -> Self {
            Self { _private: () }
        }
    }

    pub struct IoCommandQueue {
        _private: (),
    }

    #[cfg(test)]
    impl IoCommandQueue {
        pub(crate) fn new_stub() -> Self {
            Self { _private: () }
        }
    }

    impl IoCommandQueue {
        pub fn load_buffer_sync(
            &self,
            _file: &IoFileHandle,
            _file_offset: usize,
            _dst: &Buffer,
            _dst_offset: usize,
            _len: usize,
        ) -> Result<()> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn load_buffer_async(
            &self,
            _file: &IoFileHandle,
            _file_offset: usize,
            _dst: &Buffer,
            _dst_offset: usize,
            _len: usize,
            _signal: Option<(&SharedEvent, u64)>,
        ) -> Result<()> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn load_buffers_batch_async(
            &self,
            ops: &[super::IoLoadOp<'_>],
            _signal: Option<(&SharedEvent, u64)>,
        ) -> Result<()> {
            if ops.is_empty() {
                return Ok(());
            }
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn load_buffers_batch_sync(&self, ops: &[super::IoLoadOp<'_>]) -> Result<()> {
            if ops.is_empty() {
                return Ok(());
            }
            Err(MetalError::UnsupportedPlatform)
        }
    }
}

pub use imp::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    fn test_buffer(len: usize) -> Buffer {
        Device::system_default()
            .expect("system default Metal device")
            .new_buffer(len)
            .expect("Metal buffer allocation")
    }

    #[cfg(not(target_os = "macos"))]
    fn test_buffer(len: usize) -> Buffer {
        Buffer::new_host(len)
    }

    #[test]
    fn arena_alignment_and_bump() {
        let mut arena = Arena::new(test_buffer(4096));
        assert_eq!(arena.capacity(), 4096);
        assert_eq!(arena.used(), 0);

        {
            let slice = arena.alloc(16, 256).unwrap();
            assert_eq!(slice.offset, 0);
            assert_eq!(slice.len, 16);
            assert_eq!(slice.buffer.len(), 4096);
            assert_eq!(slice.as_bytes().len(), 16);
        }
        assert_eq!(arena.used(), 16);

        {
            let slice = arena.alloc(8, 64).unwrap();
            assert_eq!(slice.offset, 64);
            assert_eq!(slice.len, 8);
            assert_eq!(slice.offset % 64, 0);
        }
        assert_eq!(arena.used(), 72);

        {
            let slice = arena.alloc(10, 256).unwrap();
            assert_eq!(slice.offset, 256);
            assert_eq!(slice.len, 10);
        }
        assert_eq!(arena.used(), 266);

        {
            let slice = arena.alloc(100, 16).unwrap();
            assert_eq!(slice.offset, 272);
            assert_eq!(slice.len, 100);
            assert_eq!(slice.offset % 16, 0);
        }
        assert_eq!(arena.used(), 372);

        {
            let slice = arena.alloc(32, 0).unwrap();
            assert_eq!(slice.offset, 512);
            assert_eq!(slice.offset % DEFAULT_ALIGNMENT, 0);
        }
        assert_eq!(arena.used(), 544);

        {
            let slice = arena.alloc_default(32).unwrap();
            assert_eq!(slice.offset, 768);
            assert_eq!(slice.offset % DEFAULT_ALIGNMENT, 0);
        }
        assert_eq!(arena.used(), 800);
    }

    #[test]
    fn arena_out_of_memory_does_not_bump() {
        let mut arena = Arena::new(test_buffer(1024));
        let used_after_first = {
            let slice = arena.alloc(100, 256).unwrap();
            assert_eq!(slice.offset, 0);
            slice.offset + slice.len
        };
        assert_eq!(arena.used(), used_after_first);

        let before = arena.used();
        let err = arena.alloc(1024, 256).unwrap_err();
        assert!(matches!(err, MetalError::OutOfMemory { .. }));
        assert_eq!(arena.used(), before);

        let err = arena.alloc(10, 3).unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument(_)));
        assert_eq!(arena.used(), before);

        // Allocate exactly the remaining aligned capacity.
        let remaining = arena.capacity() - arena.used();
        {
            let slice = arena.alloc(remaining, 1).unwrap();
            assert_eq!(slice.offset, before);
            assert_eq!(slice.len, remaining);
        }
        assert_eq!(arena.used(), arena.capacity());

        let err = arena.alloc(1, 1).unwrap_err();
        assert!(matches!(err, MetalError::OutOfMemory { .. }));
        assert_eq!(arena.used(), arena.capacity());
    }

    #[test]
    fn arena_reset_reuses_buffer() {
        let mut arena = Arena::new(test_buffer(2048));
        {
            let slice = arena.alloc(300, 256).unwrap();
            assert_eq!(slice.offset, 0);
        }
        {
            let slice = arena.alloc(300, 256).unwrap();
            assert_eq!(slice.offset, 512);
        }
        assert_eq!(arena.used(), 812);

        arena.reset();
        assert_eq!(arena.used(), 0);

        {
            let slice = arena.alloc(64, 256).unwrap();
            assert_eq!(slice.offset, 0);
            assert_eq!(slice.len, 64);
        }
        assert_eq!(arena.used(), 64);

        // After reset the whole capacity is available again.
        arena.reset();
        {
            let slice = arena.alloc(2048, 1).unwrap();
            assert_eq!(slice.offset, 0);
            assert_eq!(slice.len, 2048);
        }
        assert_eq!(arena.used(), 2048);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn unsupported_platform_stub() {
        let err = Device::system_default().unwrap_err();
        assert!(matches!(err, MetalError::UnsupportedPlatform));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn io_batch_stub_empty_and_non_empty() {
        let queue = IoCommandQueue::new_stub();
        let file = IoFileHandle::new_stub();
        let buf = Buffer::new_host(64);

        queue.load_buffers_batch_async(&[], None).unwrap();
        queue.load_buffers_batch_sync(&[]).unwrap();

        let op = IoLoadOp {
            file: &file,
            file_offset: 0,
            dst: &buf,
            dst_offset: 0,
            len: 32,
        };
        assert!(matches!(
            queue.load_buffers_batch_async(&[op], None),
            Err(MetalError::UnsupportedPlatform)
        ));
        assert!(matches!(
            queue.load_buffers_batch_sync(&[op]),
            Err(MetalError::UnsupportedPlatform)
        ));
    }
}
