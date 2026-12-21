#ifndef BF_METAL_BRIDGE_H
#define BF_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Every non-NULL handle returned by this bridge owns one retained ObjC object.
 * Release it with bf_mtl_release(). */

void bf_mtl_release(void* ptr);
void* bf_mtl_retain(void* ptr);

/* Device */
void* bf_mtl_create_system_default_device(char* err_buf, size_t err_cap);
size_t bf_mtl_device_name(void* device, char* buf, size_t cap);
uint64_t bf_mtl_device_recommended_max_working_set_bytes(void* device);
uint64_t bf_mtl_device_max_buffer_length(void* device);
int bf_mtl_device_has_unified_memory(void* device);
uint64_t bf_mtl_device_registry_id(void* device);
int bf_mtl_device_supports_nax(void* device);

/* Buffers */
void* bf_mtl_device_new_buffer(void* device, size_t len, char* err_buf, size_t err_cap);
void* bf_mtl_device_new_buffer_with_bytes(void* device, const void* bytes, size_t len,
                                          char* err_buf, size_t err_cap);
void* bf_mtl_device_new_buffer_no_copy(void* device, void* ptr, size_t len,
                                       char* err_buf, size_t err_cap);
size_t bf_mtl_buffer_length(void* buffer);
void* bf_mtl_buffer_contents(void* buffer);
uint64_t bf_mtl_buffer_gpu_address(void* buffer);
void bf_mtl_buffer_set_purgeable_empty(void* buffer);

/* Heap */
void* bf_mtl_device_new_heap(void* device, size_t size, char* err_buf, size_t err_cap);
size_t bf_mtl_heap_size(void* heap);
void* bf_mtl_heap_new_buffer(void* heap, size_t len, char* err_buf, size_t err_cap);

/* Command queue / command buffer */
void* bf_mtl_device_new_command_queue(void* device, char* err_buf, size_t err_cap);
void* bf_mtl_command_queue_new_command_buffer(void* queue, char* err_buf, size_t err_cap);
void* bf_mtl_command_buffer_new_compute_encoder(void* cb, char* err_buf, size_t err_cap);
void bf_mtl_command_buffer_encode_signal_event(void* cb, void* event, uint64_t value);
void bf_mtl_command_buffer_encode_wait_event(void* cb, void* event, uint64_t value);
void bf_mtl_command_buffer_commit(void* cb);
int bf_mtl_command_buffer_wait_until_completed(void* cb, char* err_buf, size_t err_cap);
double bf_mtl_command_buffer_gpu_duration_secs(void* cb);

/* Compute encoder */
void bf_mtl_compute_encoder_set_pipeline(void* enc, void* pipeline);
void bf_mtl_compute_encoder_set_buffer(void* enc, uint32_t index, void* buffer, size_t offset);
void bf_mtl_compute_encoder_set_bytes(void* enc, uint32_t index, const void* bytes, size_t len);
void bf_mtl_compute_encoder_set_threadgroup_memory_length(void* enc, uint32_t index, size_t len);
void bf_mtl_compute_encoder_dispatch_threadgroups(void* enc, size_t gx, size_t gy, size_t gz,
                                                  size_t tx, size_t ty, size_t tz);
void bf_mtl_compute_encoder_dispatch_threadgroups_indirect(
    void* enc, void* indirect_buf, size_t indirect_offset,
    size_t threads_per_tg_x, size_t threads_per_tg_y, size_t threads_per_tg_z);
void bf_mtl_compute_encoder_dispatch_threads(void* enc, size_t nx, size_t ny, size_t nz,
                                             size_t tx, size_t ty, size_t tz);
void bf_mtl_compute_encoder_memory_barrier_buffers(void* enc);
void bf_mtl_compute_encoder_end(void* enc);

/* Library / compute pipeline */
void* bf_mtl_device_compile_library(void* device, const char* source, int fast_math,
                                    char* err_buf, size_t err_cap);
void* bf_mtl_device_compile_library_metal4(void* device, const char* source, int fast_math,
                                           char* err_buf, size_t err_cap);
void* bf_mtl_library_get_pipeline(void* device, void* library, const char* fn_name,
                                  char* err_buf, size_t err_cap);
size_t bf_mtl_pipeline_max_total_threads_per_threadgroup(void* pipeline);
size_t bf_mtl_pipeline_thread_execution_width(void* pipeline);

/* Shared event */
void* bf_mtl_device_new_shared_event(void* device, char* err_buf, size_t err_cap);
uint64_t bf_mtl_shared_event_signaled_value(void* event);
void bf_mtl_shared_event_set_signaled_value(void* event, uint64_t value);

/* Residency set (macOS 15.0+) */
void* bf_mtl_device_new_residency_set(void* device_ptr, size_t initial_capacity,
                                      char* err_buf, size_t err_cap);
void bf_mtl_residency_set_add_buffer(void* set_ptr, void* buf_ptr);
void bf_mtl_residency_set_remove_buffer(void* set_ptr, void* buf_ptr);
void bf_mtl_residency_set_commit(void* set_ptr);
void bf_mtl_residency_set_request_residency(void* set_ptr);
void bf_mtl_residency_set_end_residency(void* set_ptr);
void bf_mtl_command_queue_add_residency_set(void* queue_ptr, void* set_ptr);

/* Metal I/O */
typedef struct BfIoLoadOp {
    void* file;
    size_t file_offset;
    void* dst_buffer;
    size_t dst_offset;
    size_t len;
} BfIoLoadOp;

void* bf_mtl_device_new_io_command_queue(void* device, char* err_buf, size_t err_cap);
void* bf_mtl_device_open_io_file(void* device, const char* path, char* err_buf, size_t err_cap);
int bf_mtl_io_command_queue_load_buffer_sync(void* queue, void* file, size_t file_offset,
                                             void* dst, size_t dst_offset, size_t len,
                                             char* err_buf, size_t err_cap);
int bf_mtl_io_command_queue_load_buffer_async(void* queue, void* file, size_t file_offset,
                                              void* dst, size_t dst_offset, size_t len,
                                              void* signal_event, uint64_t signal_value,
                                              char* err_buf, size_t err_cap);
int bf_mtl_io_queue_load_batch(void* queue_ptr, const BfIoLoadOp* ops, size_t count,
                               void* event_ptr, uint64_t signal_value, int wait_sync,
                               char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* BF_METAL_BRIDGE_H */
