// Batched file reads through Metal fast resource loading (MTLIOCommandQueue) into CPU memory (the unified memory of an MLX array).
// C API for ctypes; built on first use by yunshu_engine.estream_io with the system clang:
//   clang++ -std=c++17 -O2 -fobjc-arc -shared -framework Foundation -framework Metal estream_io.mm -o libestream_io.dylib
// Settings measured on Apple silicon (estream-mtlio2): concurrent queue, HIGH priority (normal is ~30% slower), loads into a
// plain host pointer (loadBytes), a few command buffers each holding several loads.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {
id<MTLDevice> g_dev = nil;
id<MTLIOCommandQueue> g_queue = nil;
std::vector<id<MTLIOFileHandle>> g_files;
std::mutex g_mu;

bool init() {
  if (g_queue != nil) return true;
  g_dev = MTLCreateSystemDefaultDevice();
  if (g_dev == nil) return false;
  MTLIOCommandQueueDescriptor* d = [MTLIOCommandQueueDescriptor new];
  d.type = MTLIOCommandQueueTypeConcurrent;
  d.priority = MTLIOPriorityHigh;
  d.maxCommandsInFlight = 256;
  d.maxCommandBufferCount = 64;
  NSError* err = nil;
  g_queue = [g_dev newIOCommandQueueWithDescriptor:d error:&err];
  return g_queue != nil;
}
}  // namespace

extern "C" {

// 1 when the loader is usable on this machine, else 0
int eio_available(void) {
  std::lock_guard<std::mutex> lk(g_mu);
  return init() ? 1 : 0;
}

// file handle id (>= 0), or -1
int eio_open(const char* path) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (!init()) return -1;
  @autoreleasepool {
    NSError* err = nil;
    id<MTLIOFileHandle> fh = [g_dev newIOFileHandleWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] error:&err];
    if (fh == nil) return -1;
    g_files.push_back(fh);
    return (int)g_files.size() - 1;
  }
}

void eio_close(int h) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (h >= 0 && h < (int)g_files.size()) g_files[h] = nil;
}

// n loads: file handles[i], file offset offsets[i], size sizes[i], destination dests[i]. Blocks until all are complete.
// 0 on success, else the first failing status (>0) or -1 for a bad argument.
int eio_read(int n, const int* handles, const uint64_t* offsets, const uint64_t* sizes, void* const* dests) {
  if (n <= 0) return 0;
  std::vector<id<MTLIOFileHandle>> files(n);
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!init()) return -1;
    for (int i = 0; i < n; i++) {
      if (handles[i] < 0 || handles[i] >= (int)g_files.size() || g_files[handles[i]] == nil) return -1;
      files[i] = g_files[handles[i]];
    }
  }
  @autoreleasepool {
    const int per_cb = 16;
    std::vector<id<MTLIOCommandBuffer>> cbs;
    for (int i = 0; i < n; i += per_cb) {
      id<MTLIOCommandBuffer> cb = [g_queue commandBuffer];
      for (int k = i; k < n && k < i + per_cb; k++) {
        [cb loadBytes:dests[k] size:(NSUInteger)sizes[k] sourceHandle:files[k] sourceHandleOffset:(NSUInteger)offsets[k]];
      }
      [cb commit];
      cbs.push_back(cb);
    }
    int rc = 0;
    for (auto cb : cbs) {
      [cb waitUntilCompleted];
      if (cb.status != MTLIOStatusComplete && rc == 0) rc = (int)cb.status + 1;
    }
    return rc;
  }
}

}  // extern "C"
