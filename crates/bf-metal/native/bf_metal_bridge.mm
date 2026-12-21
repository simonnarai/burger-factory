#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "bf_metal_bridge.h"

#include <string.h>

#pragma mark - Helpers

static void bf_write_cstr(const char* msg, char* err_buf, size_t err_cap) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    if (!msg) {
        msg = "unknown Metal error";
    }
    size_t len = strlen(msg);
    if (len >= err_cap) {
        len = err_cap - 1;
    }
    memcpy(err_buf, msg, len);
    err_buf[len] = '\0';
}

static void bf_write_error(NSError* error, char* err_buf, size_t err_cap) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    if (!error) {
        bf_write_cstr("unknown Metal error", err_buf, err_cap);
        return;
    }

    NSString* desc = [error localizedDescription];
    NSString* reason = [error localizedFailureReason];
    NSString* recovery = [error localizedRecoverySuggestion];
    NSDictionary* user_info = [error userInfo];
    id compiler_msg = [user_info objectForKey:@"MTLCompilerErrorMessage"];

    NSMutableArray<NSString*>* parts = [NSMutableArray array];
    if (desc.length > 0) {
        [parts addObject:desc];
    }
    if (reason.length > 0 && (desc.length == 0 || ![desc containsString:reason])) {
        [parts addObject:reason];
    }
    if (recovery.length > 0 && (desc.length == 0 || ![desc containsString:recovery])) {
        [parts addObject:recovery];
    }
    if ([compiler_msg isKindOfClass:[NSString class]]) {
        NSString* compiler_string = (NSString*)compiler_msg;
        if (compiler_string.length > 0 &&
            (desc.length == 0 || ![desc containsString:compiler_string])) {
            [parts addObject:compiler_string];
        }
    }

    NSString* message = parts.count > 0 ? [parts componentsJoinedByString:@"\n"]
                                        : @"unknown Metal error";
    const char* utf8 = [message UTF8String];
    if (!utf8) {
        utf8 = "unknown Metal error";
    }
    bf_write_cstr(utf8, err_buf, err_cap);
}

static size_t bf_copy_nsstring(NSString* string, char* buf, size_t cap) {
    if (!string) {
        if (buf && cap > 0) {
            buf[0] = '\0';
        }
        return 1;
    }
    const char* utf8 = [string UTF8String];
    if (!utf8) {
        utf8 = "";
    }
    size_t len = strlen(utf8);
    if (buf && cap > 0) {
        size_t n = len < cap - 1 ? len : cap - 1;
        memcpy(buf, utf8, n);
        buf[n] = '\0';
    }
    return len + 1;
}

#pragma mark - Lifecycle

void bf_mtl_release(void* ptr) {
    if (!ptr) {
        return;
    }
    @autoreleasepool {
        id obj = CFBridgingRelease(ptr);
        (void)obj;
    }
}

void* bf_mtl_retain(void* ptr) {
    if (!ptr) {
        return NULL;
    }
    @autoreleasepool {
        id obj = (__bridge id)ptr;
        return (__bridge_retained void*)obj;
    }
}

#pragma mark - Device

void* bf_mtl_create_system_default_device(char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            bf_write_cstr("MTLCreateSystemDefaultDevice returned nil", err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)device;
    }
}

size_t bf_mtl_device_name(void* device_ptr, char* buf, size_t cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            if (buf && cap > 0) {
                buf[0] = '\0';
            }
            return 1;
        }
        return bf_copy_nsstring([device name], buf, cap);
    }
}

uint64_t bf_mtl_device_recommended_max_working_set_bytes(void* device_ptr) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            return 0;
        }
        return (uint64_t)[device recommendedMaxWorkingSetSize];
    }
}

uint64_t bf_mtl_device_max_buffer_length(void* device_ptr) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            return 0;
        }
        return (uint64_t)[device maxBufferLength];
    }
}

int bf_mtl_device_has_unified_memory(void* device_ptr) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            return 0;
        }
        if (@available(macOS 10.15, *)) {
            return [device hasUnifiedMemory] ? 1 : 0;
        }
        return 0;
    }
}

uint64_t bf_mtl_device_registry_id(void* device_ptr) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            return 0;
        }
        return (uint64_t)[device registryID];
    }
}

int bf_mtl_device_supports_nax(void* device_ptr) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            return 0;
        }
        if (@available(macOS 26.0, *)) {
            BOOL supported = NO;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if ([device supportsFamily:MTLGPUFamilyMetal4]) {
                supported = YES;
            }
#endif
            if (!supported) {
                NSString* name = [device name];
                if ([name containsString:@"M5"] || [name containsString:@"M6"]) {
                    supported = YES;
                }
            }
            return supported ? 1 : 0;
        }
        return 0;
    }
}

#pragma mark - Buffers

void* bf_mtl_device_new_buffer(void* device_ptr, size_t len, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        NSUInteger alloc_len = len == 0 ? 1 : (NSUInteger)len;
        id<MTLBuffer> buffer = [device newBufferWithLength:alloc_len
                                                  options:MTLResourceStorageModeShared];
        if (!buffer) {
            bf_write_cstr("newBufferWithLength:options: returned nil", err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)buffer;
    }
}

void* bf_mtl_device_new_buffer_with_bytes(void* device_ptr, const void* bytes, size_t len,
                                          char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        if (len > 0 && !bytes) {
            bf_write_cstr("null source bytes with non-zero length", err_buf, err_cap);
            return NULL;
        }
        id<MTLBuffer> buffer = nil;
        if (len == 0) {
            buffer = [device newBufferWithLength:1 options:MTLResourceStorageModeShared];
        } else {
            buffer = [device newBufferWithBytes:bytes
                                         length:(NSUInteger)len
                                        options:MTLResourceStorageModeShared];
        }
        if (!buffer) {
            bf_write_cstr("newBufferWithBytes:length:options: returned nil", err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)buffer;
    }
}

void* bf_mtl_device_new_buffer_no_copy(void* device_ptr, void* ptr, size_t len,
                                       char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        if (len > 0 && !ptr) {
            bf_write_cstr("null pointer with non-zero length", err_buf, err_cap);
            return NULL;
        }
        id<MTLBuffer> buffer = nil;
        if (len == 0) {
            buffer = [device newBufferWithLength:1 options:MTLResourceStorageModeShared];
        } else {
            buffer = [device newBufferWithBytesNoCopy:ptr
                                               length:(NSUInteger)len
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
        }
        if (!buffer) {
            bf_write_cstr("newBufferWithBytesNoCopy:length:options:deallocator: returned nil",
                          err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)buffer;
    }
}

size_t bf_mtl_buffer_length(void* buffer_ptr) {
    @autoreleasepool {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffer_ptr;
        if (!buffer) {
            return 0;
        }
        return (size_t)[buffer length];
    }
}

void* bf_mtl_buffer_contents(void* buffer_ptr) {
    @autoreleasepool {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffer_ptr;
        if (!buffer) {
            return NULL;
        }
        return [buffer contents];
    }
}

uint64_t bf_mtl_buffer_gpu_address(void* buffer_ptr) {
    @autoreleasepool {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffer_ptr;
        if (!buffer) {
            return 0;
        }
        if (@available(macOS 13.0, *)) {
            return (uint64_t)[buffer gpuAddress];
        }
        return (uint64_t)(uintptr_t)[buffer contents];
    }
}

void bf_mtl_buffer_set_purgeable_empty(void* buffer_ptr) {
    @autoreleasepool {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffer_ptr;
        if (!buffer) {
            return;
        }
        [buffer setPurgeableState:MTLPurgeableStateEmpty];
    }
}

#pragma mark - Heap

void* bf_mtl_device_new_heap(void* device_ptr, size_t size, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        MTLHeapDescriptor* descriptor = [[MTLHeapDescriptor alloc] init];
        descriptor.size = size == 0 ? 1 : (NSUInteger)size;
        descriptor.storageMode = MTLStorageModeShared;
        if (@available(macOS 10.15, *)) {
            descriptor.type = MTLHeapTypeAutomatic;
        }
        id<MTLHeap> heap = [device newHeapWithDescriptor:descriptor];
        if (!heap) {
            bf_write_cstr("newHeapWithDescriptor: returned nil", err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)heap;
    }
}

size_t bf_mtl_heap_size(void* heap_ptr) {
    @autoreleasepool {
        id<MTLHeap> heap = (__bridge id<MTLHeap>)heap_ptr;
        if (!heap) {
            return 0;
        }
        return (size_t)[heap size];
    }
}

void* bf_mtl_heap_new_buffer(void* heap_ptr, size_t len, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLHeap> heap = (__bridge id<MTLHeap>)heap_ptr;
        if (!heap) {
            bf_write_cstr("null Metal heap", err_buf, err_cap);
            return NULL;
        }
        NSUInteger alloc_len = len == 0 ? 1 : (NSUInteger)len;
        id<MTLBuffer> buffer = [heap newBufferWithLength:alloc_len
                                                options:MTLResourceStorageModeShared];
        if (!buffer) {
            bf_write_cstr("heap newBufferWithLength:options: returned nil", err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)buffer;
    }
}

#pragma mark - Command queue / command buffer

void* bf_mtl_device_new_command_queue(void* device_ptr, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            bf_write_cstr("newCommandQueue returned nil", err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)queue;
    }
}

void* bf_mtl_command_queue_new_command_buffer(void* queue_ptr, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_ptr;
        if (!queue) {
            bf_write_cstr("null Metal command queue", err_buf, err_cap);
            return NULL;
        }
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (!command_buffer) {
            bf_write_cstr("commandBuffer returned nil", err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)command_buffer;
    }
}

void* bf_mtl_command_buffer_new_compute_encoder(void* cb_ptr, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (!command_buffer) {
            bf_write_cstr("null Metal command buffer", err_buf, err_cap);
            return NULL;
        }
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (!encoder) {
            bf_write_cstr("computeCommandEncoder returned nil", err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)encoder;
    }
}

void bf_mtl_command_buffer_encode_signal_event(void* cb_ptr, void* event_ptr, uint64_t value) {
    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)event_ptr;
        if (!command_buffer || !event) {
            return;
        }
        [command_buffer encodeSignalEvent:event value:value];
    }
}

void bf_mtl_command_buffer_encode_wait_event(void* cb_ptr, void* event_ptr, uint64_t value) {
    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)event_ptr;
        if (!command_buffer || !event) {
            return;
        }
        [command_buffer encodeWaitForEvent:event value:value];
    }
}

void bf_mtl_command_buffer_commit(void* cb_ptr) {
    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (!command_buffer) {
            return;
        }
        [command_buffer commit];
    }
}

int bf_mtl_command_buffer_wait_until_completed(void* cb_ptr, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (!command_buffer) {
            bf_write_cstr("null Metal command buffer", err_buf, err_cap);
            return 1;
        }
        [command_buffer waitUntilCompleted];
        if ([command_buffer status] == MTLCommandBufferStatusError) {
            NSError* error = [command_buffer error];
            if (error) {
                bf_write_error(error, err_buf, err_cap);
            } else {
                bf_write_cstr("Metal command buffer completed with error status", err_buf, err_cap);
            }
            return 1;
        }
        return 0;
    }
}

double bf_mtl_command_buffer_gpu_duration_secs(void* cb_ptr) {
    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (!command_buffer) {
            return 0.0;
        }
        double start = [command_buffer GPUStartTime];
        double end = [command_buffer GPUEndTime];
        if (end < start) {
            return 0.0;
        }
        return end - start;
    }
}

#pragma mark - Compute encoder

void bf_mtl_compute_encoder_set_pipeline(void* enc_ptr, void* pipeline_ptr) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_ptr;
        if (!encoder || !pipeline) {
            return;
        }
        [encoder setComputePipelineState:pipeline];
    }
}

void bf_mtl_compute_encoder_set_buffer(void* enc_ptr, uint32_t index, void* buffer_ptr,
                                       size_t offset) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffer_ptr;
        if (!encoder || !buffer) {
            return;
        }
        [encoder setBuffer:buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index];
    }
}

void bf_mtl_compute_encoder_set_bytes(void* enc_ptr, uint32_t index, const void* bytes,
                                      size_t len) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        if (!encoder || len == 0 || !bytes) {
            return;
        }
        [encoder setBytes:bytes length:(NSUInteger)len atIndex:(NSUInteger)index];
    }
}

void bf_mtl_compute_encoder_set_threadgroup_memory_length(void* enc_ptr, uint32_t index,
                                                          size_t len) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        if (!encoder) {
            return;
        }
        [encoder setThreadgroupMemoryLength:(NSUInteger)len atIndex:(NSUInteger)index];
    }
}

void bf_mtl_compute_encoder_dispatch_threadgroups(void* enc_ptr, size_t gx, size_t gy, size_t gz,
                                                  size_t tx, size_t ty, size_t tz) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        if (!encoder) {
            return;
        }
        [encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz)];
    }
}

void bf_mtl_compute_encoder_dispatch_threadgroups_indirect(
    void* enc_ptr, void* indirect_buf_ptr, size_t indirect_offset,
    size_t threads_per_tg_x, size_t threads_per_tg_y, size_t threads_per_tg_z) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)indirect_buf_ptr;
        if (!encoder || !buf) {
            return;
        }
        [encoder
            dispatchThreadgroupsWithIndirectBuffer:buf
                             indirectBufferOffset:(NSUInteger)indirect_offset
                            threadsPerThreadgroup:MTLSizeMake((NSUInteger)threads_per_tg_x,
                                                              (NSUInteger)threads_per_tg_y,
                                                              (NSUInteger)threads_per_tg_z)];
    }
}

void bf_mtl_compute_encoder_dispatch_threads(void* enc_ptr, size_t nx, size_t ny, size_t nz,
                                             size_t tx, size_t ty, size_t tz) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        if (!encoder) {
            return;
        }
        [encoder dispatchThreads:MTLSizeMake((NSUInteger)nx, (NSUInteger)ny, (NSUInteger)nz)
           threadsPerThreadgroup:MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz)];
    }
}

void bf_mtl_compute_encoder_memory_barrier_buffers(void* enc_ptr) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        if (!encoder) {
            return;
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void bf_mtl_compute_encoder_end(void* enc_ptr) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        if (!encoder) {
            return;
        }
        [encoder endEncoding];
    }
}

#pragma mark - Library / pipeline

void* bf_mtl_device_compile_library(void* device_ptr, const char* source, int fast_math,
                                    char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        if (!source) {
            bf_write_cstr("null Metal shader source", err_buf, err_cap);
            return NULL;
        }
        NSString* source_string = [NSString stringWithUTF8String:source];
        if (!source_string) {
            bf_write_cstr("Metal shader source is not valid UTF-8", err_buf, err_cap);
            return NULL;
        }

        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            options.languageVersion = MTLLanguageVersion3_2;
            options.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = fast_math ? YES : NO;
#pragma clang diagnostic pop
        }

        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source_string
                                                      options:options
                                                        error:&error];
        if (!library) {
            bf_write_error(error, err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)library;
    }
}

void* bf_mtl_device_compile_library_metal4(void* device_ptr, const char* source, int fast_math,
                                           char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        if (!source) {
            bf_write_cstr("null Metal shader source", err_buf, err_cap);
            return NULL;
        }
        NSString* source_string = [NSString stringWithUTF8String:source];
        if (!source_string) {
            bf_write_cstr("Metal shader source is not valid UTF-8", err_buf, err_cap);
            return NULL;
        }

        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            options.languageVersion = MTLLanguageVersion4_0;
        }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            options.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = fast_math ? YES : NO;
#pragma clang diagnostic pop
        }

        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source_string
                                                      options:options
                                                        error:&error];
        if (!library) {
            bf_write_error(error, err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)library;
    }
}

void* bf_mtl_library_get_pipeline(void* device_ptr, void* library_ptr, const char* fn_name,
                                  char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        id<MTLLibrary> library = (__bridge id<MTLLibrary>)library_ptr;
        if (!device || !library) {
            bf_write_cstr("null Metal device or library", err_buf, err_cap);
            return NULL;
        }
        if (!fn_name) {
            bf_write_cstr("null Metal function name", err_buf, err_cap);
            return NULL;
        }
        NSString* name = [NSString stringWithUTF8String:fn_name];
        if (!name) {
            bf_write_cstr("Metal function name is not valid UTF-8", err_buf, err_cap);
            return NULL;
        }
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) {
            NSString* message = [NSString stringWithFormat:@"Metal function not found: %@", name];
            bf_write_cstr([message UTF8String], err_buf, err_cap);
            return NULL;
        }
        NSError* error = nil;
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) {
            bf_write_error(error, err_buf, err_cap);
            return NULL;
        }
        return (__bridge_retained void*)pipeline;
    }
}

size_t bf_mtl_pipeline_max_total_threads_per_threadgroup(void* pipeline_ptr) {
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_ptr;
        if (!pipeline) {
            return 0;
        }
        return (size_t)[pipeline maxTotalThreadsPerThreadgroup];
    }
}

size_t bf_mtl_pipeline_thread_execution_width(void* pipeline_ptr) {
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_ptr;
        if (!pipeline) {
            return 0;
        }
        return (size_t)[pipeline threadExecutionWidth];
    }
}

#pragma mark - Shared event

void* bf_mtl_device_new_shared_event(void* device_ptr, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        if (@available(macOS 10.14, *)) {
            id<MTLSharedEvent> event = [device newSharedEvent];
            if (!event) {
                bf_write_cstr("newSharedEvent returned nil", err_buf, err_cap);
                return NULL;
            }
            return (__bridge_retained void*)event;
        }
        bf_write_cstr("MTLSharedEvent requires macOS 10.14+", err_buf, err_cap);
        return NULL;
    }
}

uint64_t bf_mtl_shared_event_signaled_value(void* event_ptr) {
    @autoreleasepool {
        id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)event_ptr;
        if (!event) {
            return 0;
        }
        return (uint64_t)[event signaledValue];
    }
}

void bf_mtl_shared_event_set_signaled_value(void* event_ptr, uint64_t value) {
    @autoreleasepool {
        id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)event_ptr;
        if (!event) {
            return;
        }
        [event setSignaledValue:value];
    }
}

#pragma mark - Residency set (macOS 15.0+)

void* bf_mtl_device_new_residency_set(void* device_ptr, size_t initial_capacity,
                                      char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
            desc.initialCapacity = (NSUInteger)initial_capacity;
            NSError* err = nil;
            id<MTLResidencySet> set = [device newResidencySetWithDescriptor:desc error:&err];
            if (!set) {
                bf_write_error(err, err_buf, err_cap);
                return NULL;
            }
            return (__bridge_retained void*)set;
        }
#endif
        (void)initial_capacity;
        bf_write_cstr("MTLResidencySet requires macOS 15.0+", err_buf, err_cap);
        return NULL;
    }
}

void bf_mtl_residency_set_add_buffer(void* set_ptr, void* buf_ptr) {
    @autoreleasepool {
        if (!set_ptr || !buf_ptr) {
            return;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)set_ptr;
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
            [set addAllocation:buf];
        }
#endif
    }
}

void bf_mtl_residency_set_remove_buffer(void* set_ptr, void* buf_ptr) {
    @autoreleasepool {
        if (!set_ptr || !buf_ptr) {
            return;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)set_ptr;
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
            [set removeAllocation:buf];
        }
#endif
    }
}

void bf_mtl_residency_set_commit(void* set_ptr) {
    @autoreleasepool {
        if (!set_ptr) {
            return;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)set_ptr;
            [set commit];
        }
#endif
    }
}

void bf_mtl_residency_set_request_residency(void* set_ptr) {
    @autoreleasepool {
        if (!set_ptr) {
            return;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)set_ptr;
            [set requestResidency];
        }
#endif
    }
}

void bf_mtl_residency_set_end_residency(void* set_ptr) {
    @autoreleasepool {
        if (!set_ptr) {
            return;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)set_ptr;
            [set endResidency];
        }
#endif
    }
}

void bf_mtl_command_queue_add_residency_set(void* queue_ptr, void* set_ptr) {
    @autoreleasepool {
        if (!queue_ptr || !set_ptr) {
            return;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_ptr;
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)set_ptr;
            [queue addResidencySet:set];
        }
#endif
    }
}

#pragma mark - Metal I/O

void* bf_mtl_device_new_io_command_queue(void* device_ptr, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        if (@available(macOS 13.0, *)) {
            MTLIOCommandQueueDescriptor* descriptor = [[MTLIOCommandQueueDescriptor alloc] init];
            descriptor.type = MTLIOCommandQueueTypeConcurrent;
            descriptor.priority = MTLIOPriorityHigh;
            NSError* error = nil;
            id<MTLIOCommandQueue> queue =
                [device newIOCommandQueueWithDescriptor:descriptor error:&error];
            if (!queue) {
                bf_write_error(error, err_buf, err_cap);
                return NULL;
            }
            return (__bridge_retained void*)queue;
        }
        bf_write_cstr("MTLIOCommandQueue requires macOS 13.0+", err_buf, err_cap);
        return NULL;
    }
}

void* bf_mtl_device_open_io_file(void* device_ptr, const char* path, char* err_buf,
                                 size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_ptr;
        if (!device) {
            bf_write_cstr("null Metal device", err_buf, err_cap);
            return NULL;
        }
        if (!path) {
            bf_write_cstr("null file path", err_buf, err_cap);
            return NULL;
        }
        if (@available(macOS 13.0, *)) {
            NSString* path_string = [NSString stringWithUTF8String:path];
            if (!path_string) {
                bf_write_cstr("file path is not valid UTF-8", err_buf, err_cap);
                return NULL;
            }
            NSURL* url = [NSURL fileURLWithPath:path_string isDirectory:NO];
            NSError* error = nil;
            id<MTLIOFileHandle> file_handle = [device newIOFileHandleWithURL:url error:&error];
            if (!file_handle) {
                bf_write_error(error, err_buf, err_cap);
                return NULL;
            }
            return (__bridge_retained void*)file_handle;
        }
        bf_write_cstr("MTLIOFileHandle requires macOS 13.0+", err_buf, err_cap);
        return NULL;
    }
}

int bf_mtl_io_command_queue_load_buffer_sync(void* queue_ptr, void* file_ptr, size_t file_offset,
                                             void* dst_ptr, size_t dst_offset, size_t len,
                                             char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLIOCommandQueue> queue = (__bridge id<MTLIOCommandQueue>)queue_ptr;
        id<MTLIOFileHandle> file = (__bridge id<MTLIOFileHandle>)file_ptr;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_ptr;
        if (!queue || !file || !dst) {
            bf_write_cstr("null Metal I/O argument", err_buf, err_cap);
            return 1;
        }
        if (@available(macOS 13.0, *)) {
            id<MTLIOCommandBuffer> command_buffer = [queue commandBuffer];
            if (!command_buffer) {
                bf_write_cstr("I/O commandBuffer returned nil", err_buf, err_cap);
                return 1;
            }
            [command_buffer loadBuffer:dst
                                offset:(NSUInteger)dst_offset
                                  size:(NSUInteger)len
                          sourceHandle:file
                    sourceHandleOffset:(NSUInteger)file_offset];
            [command_buffer commit];
            [command_buffer waitUntilCompleted];
            if ([command_buffer status] == MTLIOStatusError ||
                [command_buffer error] != nil) {
                NSError* error = [command_buffer error];
                if (error) {
                    bf_write_error(error, err_buf, err_cap);
                } else {
                    bf_write_cstr("Metal I/O command buffer failed", err_buf, err_cap);
                }
                return 1;
            }
            return 0;
        }
        bf_write_cstr("MTLIOCommandQueue requires macOS 13.0+", err_buf, err_cap);
        return 1;
    }
}

int bf_mtl_io_command_queue_load_buffer_async(void* queue_ptr, void* file_ptr, size_t file_offset,
                                              void* dst_ptr, size_t dst_offset, size_t len,
                                              void* signal_event_ptr, uint64_t signal_value,
                                              char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLIOCommandQueue> queue = (__bridge id<MTLIOCommandQueue>)queue_ptr;
        id<MTLIOFileHandle> file = (__bridge id<MTLIOFileHandle>)file_ptr;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_ptr;
        if (!queue || !file || !dst) {
            bf_write_cstr("null Metal I/O argument", err_buf, err_cap);
            return 1;
        }
        if (@available(macOS 13.0, *)) {
            id<MTLIOCommandBuffer> command_buffer = [queue commandBuffer];
            if (!command_buffer) {
                bf_write_cstr("I/O commandBuffer returned nil", err_buf, err_cap);
                return 1;
            }
            [command_buffer loadBuffer:dst
                                offset:(NSUInteger)dst_offset
                                  size:(NSUInteger)len
                          sourceHandle:file
                    sourceHandleOffset:(NSUInteger)file_offset];
            if (signal_event_ptr) {
                id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)signal_event_ptr;
                [command_buffer signalEvent:event value:signal_value];
            }
            [command_buffer commit];
            return 0;
        }
        bf_write_cstr("MTLIOCommandQueue requires macOS 13.0+", err_buf, err_cap);
        return 1;
    }
}

int bf_mtl_io_queue_load_batch(void* queue_ptr, const BfIoLoadOp* ops, size_t count,
                               void* event_ptr, uint64_t signal_value, int wait_sync,
                               char* err_buf, size_t err_cap) {
    @autoreleasepool {
        if (count == 0) {
            return 0;
        }
        id<MTLIOCommandQueue> queue = (__bridge id<MTLIOCommandQueue>)queue_ptr;
        if (!queue || !ops) {
            bf_write_cstr("null Metal I/O batch argument", err_buf, err_cap);
            return 1;
        }
        if (@available(macOS 13.0, *)) {
            for (size_t i = 0; i < count; ++i) {
                if (!ops[i].file || !ops[i].dst_buffer) {
                    bf_write_cstr("null file or destination buffer in Metal I/O batch",
                                  err_buf, err_cap);
                    return 1;
                }
            }
            id<MTLIOCommandBuffer> command_buffer = [queue commandBuffer];
            if (!command_buffer) {
                bf_write_cstr("I/O commandBuffer returned nil", err_buf, err_cap);
                return 1;
            }
            for (size_t i = 0; i < count; ++i) {
                id<MTLIOFileHandle> file = (__bridge id<MTLIOFileHandle>)ops[i].file;
                id<MTLBuffer> dst = (__bridge id<MTLBuffer>)ops[i].dst_buffer;
                [command_buffer loadBuffer:dst
                                    offset:(NSUInteger)ops[i].dst_offset
                                      size:(NSUInteger)ops[i].len
                              sourceHandle:file
                        sourceHandleOffset:(NSUInteger)ops[i].file_offset];
            }
            [command_buffer addBarrier];
            if (event_ptr) {
                id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)event_ptr;
                [command_buffer signalEvent:event value:signal_value];
            }
            [command_buffer commit];
            if (wait_sync) {
                [command_buffer waitUntilCompleted];
                if ([command_buffer status] == MTLIOStatusError ||
                    [command_buffer error] != nil) {
                    NSError* error = [command_buffer error];
                    if (error) {
                        bf_write_error(error, err_buf, err_cap);
                    } else {
                        bf_write_cstr("Metal I/O batch command buffer failed", err_buf, err_cap);
                    }
                    return 1;
                }
            }
            return 0;
        }
        bf_write_cstr("MTLIOCommandQueue requires macOS 13.0+", err_buf, err_cap);
        return 1;
    }
}
