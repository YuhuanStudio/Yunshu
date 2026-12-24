// Injected (DYLD_INSERT_LIBRARIES) into a CPU-only test run: the first Metal command buffer the process tries to commit
// kills it, before the commit reaches the GPU. Built and used by scripts/dev/cputest.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <stdlib.h>
#include <unistd.h>

static void refuse_commit(id self, SEL cmd) {
  static const char message[] = "\nNO-GPU: a Metal command buffer was committed in a CPU-only run (tests/support/no_gpu_commit.m)\n";
  (void)!write(STDERR_FILENO, message, sizeof(message) - 1);
  abort();
}

__attribute__((constructor)) static void install(void) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return;  // no device: nothing can be committed
    id<MTLCommandQueue> queue = [device newCommandQueue];
    // never committed: they only name the classes whose commit is replaced
    NSArray *buffers = @[ [queue commandBuffer], [queue commandBufferWithUnretainedReferences] ];
    for (id buffer in buffers) {
      Method commit = class_getInstanceMethod([buffer class], @selector(commit));
      if (commit) method_setImplementation(commit, (IMP)refuse_commit);
    }
  }
}
